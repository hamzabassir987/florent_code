// Fused CUDA kernels for the actor trunk (see model.hpp, ActorImpl):
//
//   stem 1x1 (TRUNK_IN_CH -> 32) + ReLU on the 17x17 patch, then 4 residual blocks
//   [1x1 -> ReLU -> depthwise 3x3 -> ReLU -> 1x1 -> ReLU -> depthwise 3x3
//   -> + input -> ReLU], read at the centre.
//
// Only the centre is read, so every depthwise conv runs unpadded on the
// shrinking window its centre output depends on: 17 -> 13 -> 9 -> 5 -> 1
// (ResBlock::forward_valid; the same values as the padded trunk's centre).
//
// One CTA per sample at a time (grid-stride over samples). A sample's layers
// all live in shared memory (three fp32 buffers, ~94 KB). All arithmetic is
// fp32 FMA (no TF32), so the result is at least as exact as the cuDNN path.
//
// Backward recomputes the sample's forward, keeping every activation in a
// per-CTA scratch area (~248 KB, stays in L2), then walks the blocks back,
// staging the activations it multiplies with into shared memory. Weight
// gradients accumulate per CTA (each entry owned by one thread: no atomics)
// and a second kernel sums the CTAs.
//
// Parameters come as one flat fp32 vector (layout below), built by
// trunk_fn.cpp with torch::cat, so autograd maps the flat gradient back to the
// module's parameters. 1x1 weights are present twice: transposed (forward
// reads 8 consecutive outputs) and as stored (backward reads 8 consecutive
// inputs); the gradient goes to the as-stored copy only.
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

#include "fused_layers.cuh"
#include "trunk_kernels.hpp"

namespace trunk {
using namespace fl;
#ifdef TRUNK_PROFILE
__device__ long long g_prof[64];
#define PROF(k) do { if (blockIdx.x == 0 && threadIdx.x == 0) g_prof[k] += clock64(); } while (0)
#define PROF0(k) do { if (blockIdx.x == 0 && threadIdx.x == 0) g_prof[k] -= clock64(); } while (0)
#else
#define PROF(k)
#define PROF0(k)
#endif

constexpr int CI = TRUNK_IN_CH, S0 = 17, P0 = S0 * S0;
constexpr int OFF_W0T = 0, OFF_B0 = CI * C, OFF_BLK = CI * C + C;
constexpr int NW = OFF_BLK + 4 * BLK;
static_assert(NW == TRUNK_FLAT, "flat layout");

constexpr int BIG = C * P0;                       // 9248: a 17x17 layer
constexpr int RES = C * 13 * 13;                  // 5408: block 0's residual / output
// shared memory: big1, big2, res, then the weights of the current / next
// 1x1 layer (WPW) and depthwise layer (WDW); 24960 floats = 99840 bytes
constexpr int SMEM_FLOATS = 2 * BIG + RES + WPW + WDW;
// the stem's weights, staged in big2 after the input bytes
constexpr int STEM_W = (CI * P0 + 15) / 16 * 4;   // float offset in big2 (16-byte aligned)
static_assert(STEM_W + CI * C + C <= BIG, "stem staging");

// scratch layout (floats, per CTA): H0, then per block A, B, Cc, O
__host__ __device__ constexpr int blk_base(int b) {
    int o = BIG;
    for (int k = 0; k < b; k++) { const int s = S0 - 4 * k; o += C * (sq(s) + 2 * sq(s - 2) + sq(s - 4)); }
    return o;
}
constexpr int SCRATCH = blk_base(4);              // 61984
static_assert(SCRATCH == TRUNK_SCRATCH, "scratch layout");
struct BlkOff { int A, B, Cc, O; };
__device__ inline BlkOff blk_off(int b) {
    const int s = S0 - 4 * b, base = blk_base(b);
    return {base, base + C * sq(s), base + C * (sq(s) + sq(s - 2)), base + C * (sq(s) + 2 * sq(s - 2))};
}

// The sample's input bytes to shared memory: aligned 32-bit loads, several in
// flight per thread.
__device__ __forceinline__ void load_x(const uint8_t* __restrict__ x, uint8_t* xs) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(x), a0 = a & ~uintptr_t(3);
    const int lead = int(a - a0), nw = (lead + CI * P0 + 3) >> 2;
    const uint32_t* w = reinterpret_cast<const uint32_t*>(a0);
    for (int i0 = threadIdx.x; i0 < nw; i0 += 4 * TRUNK_THREADS) {
        uint32_t v[4];
#pragma unroll
        for (int k = 0; k < 4; k++) { const int i = i0 + k * TRUNK_THREADS; v[k] = i < nw ? __ldg(w + i) : 0u; }
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int i = i0 + k * TRUNK_THREADS;
            if (i >= nw) break;
#pragma unroll
            for (int bt = 0; bt < 4; bt++) {
                const int j = i * 4 + bt - lead;
                if (j >= 0 && j < CI * P0) xs[j] = uint8_t(v[k] >> (8 * bt));
            }
        }
    }
}

// Forward of one sample: ends with the centre (32 values) in big1[0..31].
// With `scr`, every activation is also written to the scratch area.
__device__ void forward_sample(const uint8_t* __restrict__ x, const float* __restrict__ F, float* big1, float* big2,
                               float* res, float* scr) {
    float* wpw = res + RES;          // current / next 1x1 layer: [32][32] then bias
    float* wdw = wpw + WPW;          // current / next depthwise layer: [32][9] then bias
    // the sample's input (bytes) and the stem's weights, staged in big2 (free
    // until block 0); block 0's first 1x1 weights too
    uint8_t* xs = reinterpret_cast<uint8_t*>(big2);
    float* wst = big2 + STEM_W;
    PROF0(0);
    load_x(x, xs);
    stage(F + OFF_W0T, CI * C + C, nullptr, 0, wst);            // W0T then b0 (contiguous)
    stage(F + OFF_BLK + B_WPT, C * C, F + OFF_BLK + B_BP, C, wpw);
    __syncthreads();
    PROF(0); PROF0(1);
    {
        Pre q; q.fetch(F + OFF_BLK + B_WD, 9 * C, F + OFF_BLK + B_BD, C);
        pw<uint8_t, true, false, false>(xs, S0, CI, wst, wst + CI * C, big1);
        q.put(wdw, WDW);
    }
    __syncthreads();
    PROF(1);
    if (scr) copy(big1, scr, BIG);
    for (int b = 0; b < 4; b++) {
        const int S = S0 - 4 * b;
        const float* Wb = F + OFF_BLK + b * BLK;
        BlkOff o{}; if (scr) o = blk_off(b);
        PROF0(2 + 4 * b);
        pw<float, true, false, false>(big1, S, C, wpw, wpw + C * C, big2);       // dw weights already staged
        crop(big1, S, res);
        __syncthreads();
        PROF(2 + 4 * b); PROF0(3 + 4 * b);
        if (scr) copy(big2, scr + o.A, C * sq(S));
        {
            Pre q; q.fetch(Wb + B_WP2T, C * C, Wb + B_BP2, C);
            dw(big2, S, wdw, wdw + 9 * C, big1);
            q.put(wpw, WPW);
        }
        __syncthreads();
        PROF(3 + 4 * b); PROF0(4 + 4 * b);
        if (scr) copy(big1, scr + o.B, C * sq(S - 2));
        {
            Pre q; q.fetch(Wb + B_WD2, 9 * C, Wb + B_BD2, C);
            pw<float, true, false, false>(big1, S - 2, C, wpw, wpw + C * C, big2);
            q.put(wdw, WDW);
        }
        __syncthreads();
        PROF(4 + 4 * b); PROF0(5 + 4 * b);
        if (scr) copy(big2, scr + o.Cc, C * sq(S - 2));
        {
            Pre q;
            if (b < 3) q.fetch(Wb + BLK + B_WPT, C * C, Wb + BLK + B_BP, C);
            dw(big2, S - 2, wdw, wdw + 9 * C, big1, res);
            if (b < 3) q.put(wpw, WPW);
        }
        __syncthreads();
        PROF(5 + 4 * b);
        if (b < 3) {                      // the next block's depthwise weights (its 1x1 ones are staged)
            stage(Wb + BLK + B_WD, 9 * C, Wb + BLK + B_BD, C, wdw);
        }
        if (scr) copy(big1, scr + o.O, C * sq(S - 4));
    }
}

__global__ void __launch_bounds__(TRUNK_THREADS) fwd_kernel(const uint8_t* __restrict__ x, long n,
                                                             const float* __restrict__ F, float* __restrict__ out) {
    extern __shared__ float sm[];
    float *big1 = sm, *big2 = sm + BIG, *res = sm + 2 * BIG;
    for (long s = blockIdx.x; s < n; s += gridDim.x) {
        forward_sample(x + s * long(CI * P0), F, big1, big2, res, nullptr);
        if (threadIdx.x < C) out[s * C + threadIdx.x] = big1[threadIdx.x];
        __syncthreads();
    }
}

__global__ void __launch_bounds__(TRUNK_THREADS) bwd_kernel(const uint8_t* __restrict__ x, long n, const float* __restrict__ F,
                                                             const float* __restrict__ gout, float* __restrict__ scratch,
                                                             float* __restrict__ gacc) {
    extern __shared__ float sm[];
    float *big1 = sm, *big2 = sm + BIG, *res = sm + 2 * BIG;
    float *wpw = res + RES, *wdw = wpw + WPW;
    float* scr = scratch + long(blockIdx.x) * SCRATCH;
    float* G = gacc + long(blockIdx.x) * NW;
    for (long s = blockIdx.x; s < n; s += gridDim.x) {
        const uint8_t* xs = x + s * long(CI * P0);
        PROF0(44);
        forward_sample(xs, F, big1, big2, res, scr);
        PROF(44); PROF0(45);
        // the gradient of the centre: block 3's output is 1x1
        if (threadIdx.x < C) res[threadIdx.x] = gout[s * C + threadIdx.x];
        __syncthreads();
        // res: gradient of the current block's output (not yet masked by its ReLU)
        for (int b = 3; b >= 0; b--) {
            if (b == 3) { PROF(45); }
            PROF0(46 + 4 * (3 - b));
            const int S = S0 - 4 * b, Sm = S - 2, So = S - 4;
            const BlkOff o = blk_off(b);
            const float* Wb = F + OFF_BLK + b * BLK;
            float* Gb = G + OFF_BLK + b * BLK;
            // 1. gpre = g * [O > 0]        (res, in place)
            for (int i = threadIdx.x; i < C * sq(So); i += blockDim.x) if (!(scr[o.O + i] > 0.f)) res[i] = 0.f;
            copy(scr + o.Cc, big1, C * sq(Sm));                          // Cc
            stage(Wb + B_WD2, 9 * C, nullptr, 0, wdw);
            stage(Wb + B_WP2, C * C, nullptr, 0, wpw);
            __syncthreads();
            // 2. dw2 weight / bias gradient
            dw_dw(res, big1, Sm, Gb + B_WD2, Gb + B_BD2);
            // 3. gC = dw2^T(gpre) * [Cc > 0]   (big1, in place over Cc)
            __syncthreads();
            dw_t_mask(res, Sm, wdw, big1);
            copy(scr + o.B, big2, C * sq(Sm));                           // B
            __syncthreads();
            // 4. pw2 weight / bias gradient: gC x B
            pw_dw<float>(big1, big2, sq(Sm), C, Gb + B_WP2, C, 1, Gb + B_BP2);
            __syncthreads();
            PROF(46 + 4 * (3 - b)); PROF0(47 + 4 * (3 - b));
            // 5. gB = pw2^T(gC) * [B > 0]      (big2, in place over B)
            pw<float, false, true, false>(big1, Sm, C, wpw, nullptr, big2);
            __syncthreads();
            copy(scr + o.A, big1, C * sq(S));                            // A
            stage(Wb + B_WD, 9 * C, nullptr, 0, wdw);
            __syncthreads();
            // 6. dw weight / bias gradient: gB x A
            dw_dw(big2, big1, S, Gb + B_WD, Gb + B_BD);
            __syncthreads();
            PROF(47 + 4 * (3 - b)); PROF0(48 + 4 * (3 - b));
            // 7. gA = dw^T(gB) * [A > 0]      (big1, in place over A)
            dw_t_mask(big2, S, wdw, big1);
            __syncthreads();
            // block input X: H0 or the previous block's output
            copy(b == 0 ? scr : scr + blk_off(b - 1).O, big2, C * sq(S));
            stage(Wb + B_WP, C * C, nullptr, 0, wpw);
            __syncthreads();
            // 8. pw weight / bias gradient: gA x X
            pw_dw<float>(big1, big2, sq(S), C, Gb + B_WP, C, 1, Gb + B_BP);
            __syncthreads();
            PROF(48 + 4 * (3 - b)); PROF0(49 + 4 * (3 - b));
            // 9. gX = (pw^T(gA) + residual gpre) * [X > 0]  (big2, in place over X;
            //    the mask is the previous block's output ReLU, or the stem's)
            pw<float, false, true, true>(big1, S, C, wpw, nullptr, big2, res);
            __syncthreads();
            if (b > 0) { copy(big2, res, C * sq(S)); __syncthreads(); }
            PROF(49 + 4 * (3 - b));
        }
        // stem: gH0 (masked) in big2; gW0T[c][o] += sum_p gH0[o][p] x[c][p] (input bytes staged in big1)
        PROF0(62);
        load_x(xs, reinterpret_cast<uint8_t*>(big1));
        __syncthreads();
        pw_dw<uint8_t>(big2, reinterpret_cast<const uint8_t*>(big1), P0, CI, G + OFF_W0T, 1, C, G + OFF_B0);
        __syncthreads();
        PROF(62);
    }
}

__global__ void reduce_kernel(const float* __restrict__ gacc, int ctas, float* __restrict__ g) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= NW) return;
    float s = 0.f;
    for (int k = 0; k < ctas; k++) s += gacc[long(k) * NW + j];
    g[j] = s;
}

}  // namespace trunk
#include "trunk_fwd_fast.cuh"
namespace trunk {
// shared memory of the fast forward: the same buffers + the channel list
// (the channel list lives in big2 after the staged stem weights: free until block 0)
constexpr int FAST_LIST = (STEM_W + CI * C + C + 3) / 4 * 4;
static_assert(FAST_LIST + fast::FLAG_WORDS + fast::LIST_BYTES / 4 <= BIG, "fast forward: channel flags and list in big2");
constexpr int FAST_SMEM = SMEM_FLOATS * 4;
static_assert(STEM_W * 4 >= (CI * P0 + 15) / 16 * 16, "packed load zeroes whole 16-byte words below the stem weights");
__device__ __forceinline__ void fast_sample(const uint8_t* __restrict__ x, const float* __restrict__ F, float* sm,
                                            uint8_t* copy_to, float* out_row, int packed_cnt = -1) {
    float *big1 = sm, *big2 = sm + BIG, *res = sm + 2 * BIG;
    uint32_t* flags = reinterpret_cast<uint32_t*>(big2 + FAST_LIST);
    uint8_t* list = reinterpret_cast<uint8_t*>(flags + fast::FLAG_WORDS);
    const int nl = packed_cnt >= 0 ? fast::load_packed(reinterpret_cast<const uint32_t*>(x), packed_cnt, F, big2, res, list, flags, copy_to)
                                   : fast::load_sample(x, F, big2, res, list, flags, copy_to);
    fast::forward_staged(F, big1, big2, res, list, nl);
    if (out_row && threadIdx.x < C) out_row[threadIdx.x] = big1[threadIdx.x];
}
__global__ void __launch_bounds__(fast::NT) fwd_fast_kernel(const uint8_t* __restrict__ x, long n, const float* __restrict__ F,
                                                            float* __restrict__ out) {
    extern __shared__ float sm[];
    for (long s = blockIdx.x; s < n; s += gridDim.x) {
        fast_sample(x + s * long(CI * P0), F, sm, nullptr, out + s * C);
        __syncthreads();
    }
}

}  // namespace trunk
#include "trunk_bwd_fast.cuh"
namespace trunk {
// ---------------------------------------------------------------- fused rollout forward
constexpr int ROLL_SMEM = SMEM_FLOATS * 4 + ROLLOUT_MAX_SC * 2;
static_assert(ROLL_SMEM <= 101376, "rollout forward: shared memory");
__global__ void __launch_bounds__(fast::NT) rollout_kernel(const __grid_constant__ RolloutIO io, const __grid_constant__ RolloutFeat ft) {
    extern __shared__ float sm[];
    int16_t* scs = reinterpret_cast<int16_t*>(sm + SMEM_FLOATS);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (long r = blockIdx.x; r < io.n; r += gridDim.x) {
        const long slot = io.sel[r];
        const RolloutJob J = io.jobs[io.job[r]];
        // the scalars first (their PCIe reads overlap the patch's)
        PROF0(40);
        const long dst = io.dst[r];
        if (threadIdx.x < ft.nsc) {
            const int16_t v = reinterpret_cast<const int16_t*>(io.h_sc + slot * io.sc_stride)[threadIdx.x];
            scs[threadIdx.x] = v;
            if (io.d_sc && dst >= 0) reinterpret_cast<int16_t*>(io.d_sc + dst * io.dsc_stride)[threadIdx.x] = v;
        }
        fast_sample(io.h_sp + slot * io.sp_stride, J.flat, sm, io.d_sp && dst >= 0 ? io.d_sp + dst * io.dsp_stride : nullptr, nullptr,
                    io.packed ? io.cnt[r] : -1);
        PROF(40); PROF0(41);
        // head input: centre (big1[0..31]) ++ features, in big2
        float* x = sm + BIG;
        float* hid = sm + BIG + 128;
        const int nin = C + ft.n;
        if (threadIdx.x < C) x[threadIdx.x] = sm[threadIdx.x];
        else if (threadIdx.x < nin) {
            const int f = threadIdx.x - C;
            float v = float(scs[ft.idx[f]]) * ft.mul[f];
            if (ft.clamp[f]) v = fminf(fmaxf(v, -ft.clip), ft.clip);
            x[threadIdx.x] = v;
        }
        __syncthreads();
        PROF(41); PROF0(42);
        // hidden = relu(fcb + fcw x) from the TRANSPOSED weights fcwT [nin][hidden]:
        // thread (q, j) sums input quarter q for row j (a warp reads 32
        // consecutive rows: coalesced), the 4 partial sums meet in shared memory
        float* part = sm + 2 * BIG;                  // [4][256] (res: free after the trunk)
        {
            const int H = ft.hidden, q = threadIdx.x >> 7, kq = (nin + 3) / 4, k0 = q * kq, k1 = min(nin, k0 + kq);
            for (int j = threadIdx.x & 127; j < H; j += 128) {
                float a = 0.f;
#pragma unroll 4
                for (int k = k0; k < k1; k++) a = fmaf(__ldg(J.fcw + long(k) * H + j), x[k], a);
                part[q * 256 + j] = a;
            }
            __syncthreads();
            for (int j = threadIdx.x; j < H; j += fast::NT)
                hid[j] = fmaxf(((part[j] + part[256 + j]) + (part[512 + j] + part[768 + j])) + __ldg(J.fcb + j), 0.f);
        }
        __syncthreads();
        PROF(42); PROF0(43);
        {   // logits = ob + owT^T hid, owT [hidden][L], the same way
            float* lg = io.h_lg + slot * io.lg_stride;
            const int H = ft.hidden, L = J.L, q = threadIdx.x >> 7, kq = (H + 3) / 4, k0 = q * kq, k1 = min(H, k0 + kq);
            for (int o = threadIdx.x & 127; o < L; o += 128) {
                float a = 0.f;
#pragma unroll 4
                for (int k = k0; k < k1; k++) a = fmaf(__ldg(J.ow + long(k) * L + o), hid[k], a);
                part[q * 256 + o] = a;
            }
            __syncthreads();
            for (int o = threadIdx.x; o < L; o += fast::NT)
                lg[o] = ((part[o] + part[256 + o]) + (part[512 + o] + part[768 + o])) + __ldg(J.ob + o);
        }
        __syncthreads();
        PROF(43);
    }
}

static int sm_count() {
    static int n = 0;
    if (!n) { int d = 0; cudaGetDevice(&d); cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d); }
    return n;
}
static void set_smem() {
    static bool done = false;
    if (done) return;
    cudaFuncSetAttribute(fwd_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_FLOATS * 4);
    cudaFuncSetAttribute(bwd_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_FLOATS * 4);
    cudaFuncSetAttribute(fwd_fast_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, FAST_SMEM);
    cudaFuncSetAttribute(rollout_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, ROLL_SMEM);
    cudaFuncSetAttribute(bwd_fast_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, FAST_SMEM);
    done = true;
}

}  // namespace trunk

int trunk_grid(long n) { const long g = trunk::sm_count(); return int(n < g ? n : g); }

void trunk_forward(const uint8_t* x, long n, const float* flat, float* out, void* stream) {
    if (n <= 0) return;
    trunk::set_smem();
    static const bool fast = !std::getenv("FAST_TRUNK") || std::atoi(std::getenv("FAST_TRUNK")) != 0;
    if (fast) trunk::fwd_fast_kernel<<<trunk_grid(n), trunk::fast::NT, trunk::FAST_SMEM, (cudaStream_t)stream>>>(x, n, flat, out);
    else trunk::fwd_kernel<<<trunk_grid(n), TRUNK_THREADS, trunk::SMEM_FLOATS * 4, (cudaStream_t)stream>>>(x, n, flat, out);
}

void trunk_backward(const uint8_t* x, long n, const float* flat, const float* gout, float* scratch, float* gacc,
                    float* gflat, void* stream) {
    trunk::set_smem();
    const int grid = trunk_grid(n);
    cudaMemsetAsync(gacc, 0, sizeof(float) * size_t(grid) * TRUNK_FLAT, (cudaStream_t)stream);
    static const bool fast = !std::getenv("FAST_TRUNK_BWD") || std::atoi(std::getenv("FAST_TRUNK_BWD")) != 0;
    if (n > 0 && fast)
        trunk::bwd_fast_kernel<<<grid, trunk::fast::NT, trunk::FAST_SMEM, (cudaStream_t)stream>>>(x, n, flat, gout, scratch, gacc);
    else if (n > 0)
        trunk::bwd_kernel<<<grid, TRUNK_THREADS, trunk::SMEM_FLOATS * 4, (cudaStream_t)stream>>>(x, n, flat, gout, scratch, gacc);
    trunk::reduce_kernel<<<(TRUNK_FLAT + 255) / 256, 256, 0, (cudaStream_t)stream>>>(gacc, grid > 0 ? grid : 0, gflat);
}

void rollout_forward(const RolloutIO& io, const RolloutFeat& feat, void* stream) {
    if (io.n <= 0) return;
    trunk::set_smem();
    const long g = trunk::sm_count();
    trunk::rollout_kernel<<<unsigned(io.n < g ? io.n : g), trunk::fast::NT, trunk::ROLL_SMEM, (cudaStream_t)stream>>>(io, feat);
}

#ifdef TRUNK_PROFILE
void trunk_prof(long long* out) { cudaMemcpyFromSymbol(out, trunk::g_prof, sizeof(long long) * 64); }
void trunk_prof_reset() { long long z[64] = {}; cudaMemcpyToSymbol(trunk::g_prof, z, sizeof(z)); }
#endif
// Row copy in 16-byte chunks: dst row didx[r] <- src row sidx[r]. Either side
// may be mapped (zero-copy) pinned host memory: only the rows named cross PCIe.
namespace trunk {
__global__ void copy_rows16_kernel(const uint4* __restrict__ src, long ss, const long* __restrict__ sidx, uint4* __restrict__ dst,
                                   long ds, const long* __restrict__ didx, long row16) {
    const long r = blockIdx.x;
    const uint4* a = src + sidx[r] * ss;
    uint4* b = dst + didx[r] * ds;
    for (long j = threadIdx.x; j < row16; j += blockDim.x) b[j] = a[j];
}
}  // namespace trunk
void copy_rows16(const void* src, long src_stride16, const long* sidx, void* dst, long dst_stride16, const long* didx,
                 long n, long row16, void* stream) {
    if (n <= 0) return;
    trunk::copy_rows16_kernel<<<unsigned(n), 256, 0, (cudaStream_t)stream>>>((const uint4*)src, src_stride16, sidx, (uint4*)dst,
                                                                             dst_stride16, didx, row16);
}
namespace trunk {
__global__ void unpack_rows8_kernel(const uint32_t* __restrict__ ent, const long* __restrict__ off, uint8_t* __restrict__ out, long stride) {
    const long r = blockIdx.x;
    uint8_t* o = out + r * stride;
    for (long k = off[r] + threadIdx.x; k < off[r + 1]; k += blockDim.x) { const uint32_t e = ent[k]; o[e >> 8] = uint8_t(e & 255u); }
}
}  // namespace trunk
void unpack_rows8(const uint32_t* ent, const long* off, long n, uint8_t* out, long stride, void* stream) {
    if (n <= 0) return;
    trunk::unpack_rows8_kernel<<<unsigned(n), 256, 0, (cudaStream_t)stream>>>(ent, off, out, stride);
}
const char* trunk_last_error() {
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? nullptr : cudaGetErrorString(e);
}
