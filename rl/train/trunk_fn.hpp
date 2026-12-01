// Fused CUDA actor trunk, as a differentiable torch op (trunk_fn.cpp; a stub
// without CUDA). Input: raw uint8 actor patches [n, fe::ACTOR_CH*17*17] on the GPU and
// the flat parameter vector (ActorImpl::trunk_flat); output: the trunk's
// centre [n, 32] (same values as ActorImpl::trunk_centre).
#pragma once
#if defined(__AVX512BW__)
#include <immintrin.h>
#endif
#include <torch/torch.h>

namespace florent_rl {
bool fused_trunk_built();
torch::Tensor fused_trunk(const torch::Tensor& x, const torch::Tensor& flat);
// The critic's spatial part: raw uint8 boards [n, 29*48*48] on the GPU and
// CriticImpl::spatial_flat -> [n, 288] (the pooled map, PyTorch flatten order).
torch::Tensor fused_critic(const torch::Tensor& x, const torch::Tensor& flat);
// Row copy on the current CUDA stream: dst row didx[r] <- src row sidx[r]; rows
// of row_bytes (a multiple of 16) at the given strides (bytes, multiples of
// 16); src / dst device pointers, mapped pinned host memory included; sidx /
// didx device int64 [n]. False when the CUDA kernels are not built.
bool copy_rows(const void* src, long src_stride, const torch::Tensor& sidx, void* dst, long dst_stride, const torch::Tensor& didx,
               long row_bytes);
// Fused rollout forward (trunk_kernels.cu rollout_kernel): one launch runs
// every row of a batch, whatever its policy / net. rollout_setup uploads the
// job table (per job: trunk flat, fc weight TRANSPOSED [in][hidden], fc bias, out weight TRANSPOSED [hidden][L], out bias
// device pointers, and its logit count) and the scalar feature map; the
// pointers must stay valid (and their contents current) while launches run.
// rollout_launch: on the current CUDA stream; sel / job may be mapped host
// memory (int32 [n]); strides in bytes (logits: floats). False when not built.
// Cap on the critic forward's CTAs (0: none). The rollout sets it so the actor's
// latency-bound batches always find free SMs while critic batches run.
void critic_forward_ctas(int n);
// Packed rows (int32 entries (pos << 8) | value, int64 offsets [n + 1], both on
// the device) scattered into out (uint8 [n, row], zeroed by the caller), on the
// current stream. False when the CUDA kernels are not built.
bool unpack_rows(const torch::Tensor& ent, const torch::Tensor& off, long n, torch::Tensor& out);
struct RolloutJobPtrs { const float* p[5]; int L; };
bool rollout_setup(const std::vector<RolloutJobPtrs>& jobs, int hidden, const std::vector<int>& idx, const std::vector<float>& mul,
                   const std::vector<int>& clamp, float clip, int n_scalars);
// cnt != nullptr: h_sp rows are packed (see pack_actor_row), cnt[r] entries in row sel[r].
// dst[r] >= 0: row r's input (raw) is also written to device row dst[r] of d_sp / d_sc (strides: multiples of 16).
bool rollout_launch(const int* sel, const int* job, const int* cnt, const int* dst, long n, const void* h_sp, long sp_stride,
                    const void* h_sc, long sc_stride, void* d_sp, long dsp_stride, void* d_sc, long dsc_stride, float* h_lg, long lg_stride);
// Packed actor row: entry k = (byte position << 8) | value for the nonzero
// bytes, in order; returns the count. sp: 8-byte aligned, n bytes.
inline int pack_actor_row(const uint8_t* sp, int n, uint32_t* pk) {
    int c = 0;
#if defined(__AVX512BW__)
    // 64 bytes a step: the nonzero-byte mask, then its set bits
    int i = 0;
    for (; i + 64 <= n; i += 64) {
        const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(sp + i));
        for (uint64_t m = _mm512_test_epi8_mask(v, v); m; m &= m - 1) {
            const int pos = i + __builtin_ctzll(m);
            pk[c++] = (uint32_t(pos) << 8) | sp[pos];
        }
    }
    for (; i < n; i++) if (sp[i]) pk[c++] = (uint32_t(i) << 8) | sp[i];
    return c;
#endif
    const int nw = n / 8;
    const uint64_t* w = reinterpret_cast<const uint64_t*>(sp);
    for (int i = 0; i < nw; i++) {
        uint64_t v = w[i];
        while (v) {
            const int b = __builtin_ctzll(v) >> 3, pos = i * 8 + b;
            pk[c++] = (uint32_t(pos) << 8) | sp[pos];
            v &= ~(0xFFull << (8 * b));
        }
    }
    for (int pos = nw * 8; pos < n; pos++) if (sp[pos]) pk[c++] = (uint32_t(pos) << 8) | sp[pos];
    return c;
}
}
