// Autograd wrapper of the fused CUDA actor trunk (trunk_kernels.cu).
#include "trunk_fn.hpp"

#include <c10/cuda/CUDAStream.h>
#include <torch/torch.h>

#include <stdexcept>
#include <cuda_runtime.h>

#include "trunk_kernels.hpp"
#include "../../engine/src/obs.hpp"
static_assert(TRUNK_IN_CH == fe::ACTOR_CH, "trunk_kernels.hpp TRUNK_IN_CH must equal the encoder's ACTOR_CH");
static_assert(CRITIC_IN_CH == fe::CRITIC_CH, "trunk_kernels.hpp CRITIC_IN_CH must equal the encoder's CRITIC_CH");

namespace florent_rl {

static void check(const char* what) {
    if (const char* e = trunk_last_error()) throw std::runtime_error(std::string("fused trunk ") + what + ": " + e);
}

struct TrunkFn : torch::autograd::Function<TrunkFn> {
    static torch::Tensor forward(torch::autograd::AutogradContext* ctx, const torch::Tensor& x, const torch::Tensor& flat) {
        const long n = x.size(0);
        auto out = torch::empty({n, 32}, flat.options());
        trunk_forward(x.data_ptr<uint8_t>(), n, flat.data_ptr<float>(), out.data_ptr<float>(),
                      c10::cuda::getCurrentCUDAStream().stream());
        check("forward");
        ctx->save_for_backward({x, flat});
        return out;
    }
    static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx, torch::autograd::variable_list g) {
        auto saved = ctx->get_saved_variables();
        const torch::Tensor& x = saved[0];
        const torch::Tensor& flat = saved[1];
        const long n = x.size(0);
        auto gout = g[0].contiguous();
        const int grid = trunk_grid(n);
        auto scratch = torch::empty({std::max(1, grid), TRUNK_SCRATCH}, flat.options());
        auto gacc = torch::empty({std::max(1, grid), TRUNK_FLAT}, flat.options());
        auto gflat = torch::empty({TRUNK_FLAT}, flat.options());
        trunk_backward(x.data_ptr<uint8_t>(), n, flat.data_ptr<float>(), gout.data_ptr<float>(), scratch.data_ptr<float>(),
                       gacc.data_ptr<float>(), gflat.data_ptr<float>(), c10::cuda::getCurrentCUDAStream().stream());
        check("backward");
        return {torch::Tensor(), gflat};
    }
};

struct CriticFn : torch::autograd::Function<CriticFn> {
    static torch::Tensor forward(torch::autograd::AutogradContext* ctx, const torch::Tensor& x, const torch::Tensor& flat) {
        const long n = x.size(0);
        auto p1 = torch::empty({n, 32 * 24 * 24}, flat.options()), p2 = torch::empty({n, 32 * 12 * 12}, flat.options());
        auto out = torch::empty({n, CRITIC_OUT}, flat.options());
        critic_forward(x.data_ptr<uint8_t>(), n, flat.data_ptr<float>(), p1.data_ptr<float>(), p2.data_ptr<float>(),
                       out.data_ptr<float>(), c10::cuda::getCurrentCUDAStream().stream());
        check("critic forward");
        ctx->save_for_backward({x, flat, p1, p2});
        return out;
    }
    static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx, torch::autograd::variable_list g) {
        auto sv = ctx->get_saved_variables();
        const torch::Tensor &x = sv[0], &flat = sv[1], &p1 = sv[2], &p2 = sv[3];
        const long n = x.size(0);
        auto gout = g[0].contiguous();
        const int grid = std::max(1, critic_grid(n));
        auto scratch = torch::empty({grid, CRITIC_SCRATCH}, flat.options());
        auto gacc = torch::empty({grid, CRITIC_FLAT}, flat.options());
        auto gp1 = torch::empty_like(p1), gp2 = torch::empty_like(p2);
        auto gflat = torch::empty({CRITIC_FLAT}, flat.options());
        critic_backward(x.data_ptr<uint8_t>(), n, flat.data_ptr<float>(), p1.data_ptr<float>(), p2.data_ptr<float>(),
                        gout.data_ptr<float>(), gp1.data_ptr<float>(), gp2.data_ptr<float>(), scratch.data_ptr<float>(),
                        gacc.data_ptr<float>(), gflat.data_ptr<float>(), c10::cuda::getCurrentCUDAStream().stream());
        check("critic backward");
        return {torch::Tensor(), gflat};
    }
};

torch::Tensor fused_critic(const torch::Tensor& x, const torch::Tensor& flat) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kUInt8 && x.is_contiguous() && x.dim() == 2 && x.size(1) == CRITIC_IN_CH * 48 * 48,
                "fused_critic: x must be a contiguous CUDA uint8 [n, CRITIC_IN_CH*48*48]");
    TORCH_CHECK(flat.is_cuda() && flat.scalar_type() == torch::kFloat32 && flat.numel() == CRITIC_FLAT, "fused_critic: flat");
    return CriticFn::apply(x, flat.contiguous());
}

bool fused_trunk_built() { return true; }

bool copy_rows(const void* src, long src_stride, const torch::Tensor& sidx, void* dst, long dst_stride, const torch::Tensor& didx,
               long row_bytes) {
    TORCH_CHECK(src_stride % 16 == 0 && dst_stride % 16 == 0 && row_bytes % 16 == 0, "copy_rows: 16-byte rows and strides");
    TORCH_CHECK(sidx.is_cuda() && didx.is_cuda() && sidx.scalar_type() == torch::kLong && didx.scalar_type() == torch::kLong &&
                sidx.numel() == didx.numel() && sidx.is_contiguous() && didx.is_contiguous(), "copy_rows: indices");
    copy_rows16(src, src_stride / 16, sidx.data_ptr<int64_t>(), dst, dst_stride / 16, didx.data_ptr<int64_t>(), sidx.numel(),
                row_bytes / 16, c10::cuda::getCurrentCUDAStream().stream());
    check("copy_rows");
    return true;
}

bool unpack_rows(const torch::Tensor& ent, const torch::Tensor& off, long n, torch::Tensor& out) {
    TORCH_CHECK(ent.is_cuda() && off.is_cuda() && out.is_cuda() && ent.scalar_type() == torch::kInt32 && off.scalar_type() == torch::kLong &&
                out.scalar_type() == torch::kUInt8 && out.is_contiguous() && off.numel() == n + 1 && out.size(0) == n, "unpack_rows: arguments");
    unpack_rows8(reinterpret_cast<const uint32_t*>(ent.data_ptr<int32_t>()), off.data_ptr<int64_t>(), n, out.data_ptr<uint8_t>(), out.size(1),
                 c10::cuda::getCurrentCUDAStream().stream());
    check("unpack_rows");
    return true;
}
void critic_forward_ctas(int n) { critic_set_forward_ctas(n); }
static RolloutFeat g_roll_feat;
static RolloutJob* g_roll_jobs = nullptr;
static size_t g_roll_cap = 0;
bool rollout_setup(const std::vector<RolloutJobPtrs>& jobs, int hidden, const std::vector<int>& idx, const std::vector<float>& mul,
                   const std::vector<int>& clamp, float clip, int n_scalars) {
    TORCH_CHECK(idx.size() == mul.size() && idx.size() == clamp.size() && idx.size() <= ROLLOUT_MAX_FEAT, "rollout_setup: features");
    TORCH_CHECK(n_scalars <= ROLLOUT_MAX_SC && 32 + idx.size() <= 128 && hidden <= 256, "rollout_setup: sizes");
    for (auto& j : jobs) TORCH_CHECK(j.L >= 1 && j.L <= 256, "rollout_setup: logits per policy");
    RolloutFeat f{};
    f.n = int(idx.size()); f.nsc = n_scalars; f.hidden = hidden; f.clip = clip;
    for (size_t k = 0; k < idx.size(); k++) { f.idx[k] = idx[k]; f.mul[k] = mul[k]; f.clamp[k] = clamp[k]; }
    g_roll_feat = f;
    std::vector<RolloutJob> h(jobs.size());
    for (size_t k = 0; k < jobs.size(); k++) {
        h[k].flat = jobs[k].p[0]; h[k].fcw = jobs[k].p[1]; h[k].fcb = jobs[k].p[2]; h[k].ow = jobs[k].p[3]; h[k].ob = jobs[k].p[4];
        h[k].L = jobs[k].L; h[k].pad = 0;
    }
    if (jobs.size() > g_roll_cap) {
        if (g_roll_jobs) cudaFree(g_roll_jobs);
        g_roll_cap = jobs.size();
        if (cudaMalloc(&g_roll_jobs, sizeof(RolloutJob) * g_roll_cap) != cudaSuccess) { g_roll_jobs = nullptr; g_roll_cap = 0; return false; }
    }
    auto st = c10::cuda::getCurrentCUDAStream().stream();
    cudaMemcpyAsync(g_roll_jobs, h.data(), sizeof(RolloutJob) * h.size(), cudaMemcpyHostToDevice, st);
    cudaStreamSynchronize(st);
    check("rollout setup");
    return true;
}
bool rollout_launch(const int* sel, const int* job, const int* cnt, const int* dst, long n, const void* h_sp, long sp_stride,
                    const void* h_sc, long sc_stride, void* d_sp, long dsp_stride, void* d_sc, long dsc_stride, float* h_lg, long lg_stride) {
    TORCH_CHECK(dsp_stride % 16 == 0, "rollout_launch: device row stride");
    auto st = c10::cuda::getCurrentCUDAStream().stream();
    for (long lo = 0; lo < n; lo += ROLLOUT_MAX_ROWS) {
        RolloutIO io;
        io.n = std::min<long>(ROLLOUT_MAX_ROWS, n - lo);
        for (long k = 0; k < io.n; k++) {
            io.sel[k] = sel[lo + k]; io.job[k] = job[lo + k]; io.cnt[k] = cnt ? cnt[lo + k] : 0;
            io.dst[k] = (d_sp && dst) ? dst[lo + k] : -1;
        }
        io.packed = cnt != nullptr;
        io.h_sp = static_cast<const uint8_t*>(h_sp); io.sp_stride = sp_stride;
        io.h_sc = static_cast<const uint8_t*>(h_sc); io.sc_stride = sc_stride;
        io.d_sp = static_cast<uint8_t*>(d_sp); io.dsp_stride = dsp_stride;
        io.d_sc = static_cast<uint8_t*>(d_sc); io.dsc_stride = dsc_stride;
        io.h_lg = h_lg; io.lg_stride = lg_stride; io.jobs = g_roll_jobs;
        rollout_forward(io, g_roll_feat, st);
    }
    check("rollout forward");
    return true;
}

torch::Tensor fused_trunk(const torch::Tensor& x, const torch::Tensor& flat) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kUInt8 && x.is_contiguous() && x.dim() == 2 && x.size(1) == TRUNK_IN_CH * 289,
                "fused_trunk: x must be a contiguous CUDA uint8 [n, TRUNK_IN_CH*17*17]");
    TORCH_CHECK(flat.is_cuda() && flat.scalar_type() == torch::kFloat32 && flat.numel() == TRUNK_FLAT, "fused_trunk: flat");
    return TrunkFn::apply(x, flat.contiguous());
}

}  // namespace florent_rl
