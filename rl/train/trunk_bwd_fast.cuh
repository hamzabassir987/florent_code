// Faster backward of the fused actor trunk (see trunk_kernels.cu bwd_kernel for
// the step-by-step math; this computes the same gradients).
//
//   * the recompute is the fast forward (trunk_fwd_fast.cuh) saving every
//     activation to the per-CTA scratch;
//   * sizes are template parameters (no runtime division per element);
//   * the weight-gradient sums over pixels are split over lanes and reduced
//     with shuffles, instead of one thread summing every pixel of one weight;
//   * the stem's weight gradient is sparse: x is ~96% zeros, so only its
//     nonzero bytes are visited, in pixel order per channel (the same terms,
//     the zero ones left out).
// Input gradients (g of each activation) are computed the same way as the
// reference, output for output. Weight gradients differ from the reference
// kernel by fp32 rounding only (another summation order).
#pragma once
#include "trunk_fwd_fast.cuh"

#include "fused_layers_fast.cuh"

namespace trunk {
namespace fastb {
using namespace fl;
using namespace flf;
using fast::NT;

// One block's backward. On entry res = gradient of the block's output (not yet
// masked by its ReLU); on exit big2 = gradient of the block input, masked by
// the input's ReLU (and copied to res when b > 0).
template <int b>
__device__ __forceinline__ void block_bwd(const float* __restrict__ F, const float* __restrict__ scr, float* G, float* big1, float* big2,
                                          float* res, float* wpw, float* wdw) {
    constexpr int S = S0 - 4 * b, Sm = S - 2, So = S - 4;
    const BlkOff o = blk_off(b);
    const float* Wb = F + OFF_BLK + b * BLK;
    float* Gb = G + OFF_BLK + b * BLK;
    PROF0(46 + 4 * (3 - b));
    mask_by<C * So * So>(res, scr + o.O);                                   // 1. gpre
    load(scr + o.Cc, big1, C * Sm * Sm);
    stage(Wb + B_WD2, 9 * C, wdw);
    stage(Wb + B_WP2, C * C, wpw);
    __syncthreads();
    dw_dw<Sm>(res, big1, Gb + B_WD2, Gb + B_BD2);                           // 2.
    __syncthreads();
    dw_t_mask<Sm>(res, wdw, big1);                                          // 3. gC
    load(scr + o.B, big2, C * Sm * Sm);
    __syncthreads();
    pw_dw<Sm * Sm>(big1, big2, Gb + B_WP2, Gb + B_BP2);                     // 4.
    __syncthreads();
    PROF(46 + 4 * (3 - b)); PROF0(47 + 4 * (3 - b));
    pw_t_mask<Sm, false>(big1, wpw, big2, nullptr);                         // 5. gB
    __syncthreads();
    load(scr + o.A, big1, C * S * S);
    stage(Wb + B_WD, 9 * C, wdw);
    __syncthreads();
    dw_dw<S>(big2, big1, Gb + B_WD, Gb + B_BD);                             // 6.
    __syncthreads();
    PROF(47 + 4 * (3 - b)); PROF0(48 + 4 * (3 - b));
    dw_t_mask<S>(big2, wdw, big1);                                          // 7. gA
    __syncthreads();
    load(b == 0 ? scr : scr + blk_off(b - 1).O, big2, C * S * S);           // block input X
    stage(Wb + B_WP, C * C, wpw);
    __syncthreads();
    pw_dw<S * S>(big1, big2, Gb + B_WP, Gb + B_BP);                         // 8.
    __syncthreads();
    PROF(48 + 4 * (3 - b)); PROF0(49 + 4 * (3 - b));
    pw_t_mask<S, true>(big1, wpw, big2, res);                               // 9. gX
    __syncthreads();
    if (b > 0) { for (int i = threadIdx.x; i < C * S * S; i += NT) res[i] = big2[i]; __syncthreads(); }
    PROF(49 + 4 * (3 - b));
}

// Stem weight / bias gradient from gH0 (big2, masked) and the input bytes xs
// (shared): gW0T[c][o] += sum_p gH0[o][p] x[c][p] over the nonzero x only,
// p ascending per channel; gb0[o] += sum_p gH0[o][p]. A warp per channel
// (lane = output), the channel's nonzero pixels found 32 at a time (ballot).
__device__ __forceinline__ void stem_dw(const float* __restrict__ g, const uint8_t* __restrict__ xs, const uint8_t* list, int nl, float* G) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float* go = g + lane * P0;
    for (int k = warp; k < nl; k += NT / 32) {
        const int c = list[k];
        const uint8_t* xc = xs + c * P0;
        float a = 0.f;
        for (int p0 = 0; p0 < P0; p0 += 32) {
            const int p = p0 + lane;
            const uint8_t v = p < P0 ? xc[p] : 0;
            uint32_t m = __ballot_sync(0xffffffffu, v != 0);
            while (m) {
                const int j = __ffs(m) - 1; m &= m - 1;
                const float xv = float(__shfl_sync(0xffffffffu, int(v), j));
                a = fmaf(go[p0 + j], xv, a);
            }
        }
        G[OFF_W0T + c * C + lane] += a;
    }
    // bias: 16 warps x 2 outputs... a warp per 2 outputs, lanes over pixels
    for (int oo = warp * 2; oo < warp * 2 + 2; oo++) {
        float a = 0.f;
        for (int p = lane; p < P0; p += 32) a += g[oo * P0 + p];
#pragma unroll
        for (int q = 16; q; q >>= 1) a += __shfl_xor_sync(0xffffffffu, a, q);
        if (lane == 0) G[OFF_B0 + oo] += a;
    }
}

}  // namespace fastb

// shared memory: the forward's buffers (the channel list lives in big2, see FAST_LIST)
__global__ void __launch_bounds__(fast::NT, 1) bwd_fast_kernel(const uint8_t* __restrict__ x, long n, const float* __restrict__ F,
                                                               const float* __restrict__ gout, float* __restrict__ scratch,
                                                               float* __restrict__ gacc) {
    extern __shared__ float sm[];
    float *big1 = sm, *big2 = sm + BIG, *res = sm + 2 * BIG;
    float *wpw = res + RES, *wdw = wpw + WPW;
    float* scr = scratch + long(blockIdx.x) * SCRATCH;
    float* G = gacc + long(blockIdx.x) * NW;
    uint32_t* flags = reinterpret_cast<uint32_t*>(big2 + FAST_LIST);
    uint8_t* list = reinterpret_cast<uint8_t*>(flags + fast::FLAG_WORDS);
    __shared__ uint8_t keep_list[fast::LIST_BYTES];  // the stem's channel list (big2 is overwritten by the recompute)
    __shared__ int keep_nl;
    for (long s = blockIdx.x; s < n; s += gridDim.x) {
        const uint8_t* xs = x + s * long(CI * P0);
        PROF0(44);
        const int nl = fast::load_sample(xs, F, big2, res, list, flags, nullptr);
        if (threadIdx.x < fast::LIST_BYTES) keep_list[threadIdx.x] = list[threadIdx.x];
        if (threadIdx.x == 0) keep_nl = nl;
        fast::forward_staged(F, big1, big2, res, list, nl, scr);
        if (threadIdx.x < C) res[threadIdx.x] = gout[s * C + threadIdx.x];
        __syncthreads();
        PROF(44);
        fastb::block_bwd<3>(F, scr, G, big1, big2, res, wpw, wdw);
        fastb::block_bwd<2>(F, scr, G, big1, big2, res, wpw, wdw);
        fastb::block_bwd<1>(F, scr, G, big1, big2, res, wpw, wdw);
        fastb::block_bwd<0>(F, scr, G, big1, big2, res, wpw, wdw);
        // stem: gH0 (masked) in big2; the input bytes again, in big1
        PROF0(62);
        for (int j = threadIdx.x; j < CI * P0; j += fast::NT) reinterpret_cast<uint8_t*>(big1)[j] = xs[j];
        __syncthreads();
        fastb::stem_dw(big2, reinterpret_cast<const uint8_t*>(big1), keep_list, keep_nl, G);
        __syncthreads();
        PROF(62);
    }
}

}  // namespace trunk
