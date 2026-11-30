// Low-latency forward of the fused actor trunk (no activations kept): the
// rollout's forward, where a batch is a few rows and the time of ONE sample
// on one SM is what the GPU thread waits for.
//
// Same arithmetic as trunk_kernels.cu's forward_sample, output for output:
// each value is bias, then fmaf over its inputs in the same order, then the
// residual add, then ReLU. What changes is only how the work is spread:
//   * sizes are template parameters, so no runtime division / modulo per item;
//   * more threads per sample (FAST_THREADS) and smaller items;
//   * depthwise convs: each item makes XW outputs along a row (register reuse
//     of the 3 input rows) with the same 9-tap order per output;
//   * the stem skips input channels that are zero over the whole patch (a
//     warp-uniform branch): it only drops exact fmaf(w, 0, a) == a terms.
//     (The one way that can differ: a partial sum that is exactly -0.0 stays
//     -0.0 instead of becoming +0.0; the values compare equal.)
#pragma once
#include "fused_layers_fast.cuh"

namespace trunk {
namespace fast {
using namespace fl;
using flf::NT;
using flf::pw;
using flf::dw;
using flf::crop;
using flf::Pre;
using flf::stage;

// tuning: (pixels, outputs) per 1x1 item and outputs per depthwise item
#ifndef STEM_PX
#define STEM_PX 1
#endif
#ifndef STEM_OG
#define STEM_OG 16
#endif
#ifndef PW_PX
#define PW_PX 2
#endif
#ifndef PW_OG
#define PW_OG 8
#endif
#ifndef DW_XW
#define DW_XW 4
#endif

// copy n floats (multiple of 4, 16-byte aligned) shared -> global
__device__ __forceinline__ void save(const float* __restrict__ from, float* __restrict__ to, int n) {
    for (int i = threadIdx.x; i < n / 4; i += NT) reinterpret_cast<float4*>(to)[i] = reinterpret_cast<const float4*>(from)[i];
}
// scr (backward's recompute): every activation is saved in trunk_kernels.cu's scratch layout (blk_off)
template <int b, int S>
__device__ __forceinline__ void block(const float* __restrict__ F, float* big1, float* big2, float* res, float* wpw, float* wdw,
                                      float* scr = nullptr) {
    const float* Wb = F + OFF_BLK + b * BLK;
    BlkOff so{}; if (scr) so = blk_off(b);
    if (scr && b == 0) save(big1, scr, C * S0 * S0);                     // H0 (read-only during this phase)
    if (scr && b > 0) save(big1, scr + blk_off(b - 1).O, C * S * S);      // the previous block's output
    PROF0(22 + 4 * b);
    pw<float, S, C, false, false, PW_PX, PW_OG>(big1, wpw, wpw + C * C, big2, nullptr, nullptr, 0);   // dw weights already staged
    crop<S>(big1, res);
    __syncthreads();
    PROF(22 + 4 * b); PROF0(23 + 4 * b);
    {
        Pre q; q.fetch(Wb + B_WP2T, C * C, Wb + B_BP2, C);
        if (scr) save(big2, scr + so.A, C * S * S);
        dw<S, DW_XW, false>(big2, wdw, wdw + 9 * C, big1, nullptr);
        q.put(wpw, WPW);
    }
    __syncthreads();
    PROF(23 + 4 * b); PROF0(24 + 4 * b);
    {
        Pre q; q.fetch(Wb + B_WD2, 9 * C, Wb + B_BD2, C);
        if (scr) save(big1, scr + so.B, C * (S - 2) * (S - 2));
        pw<float, S - 2, C, false, false, PW_PX, PW_OG>(big1, wpw, wpw + C * C, big2, nullptr, nullptr, 0);
        q.put(wdw, WDW);
    }
    __syncthreads();
    PROF(24 + 4 * b); PROF0(25 + 4 * b);
    {
        Pre q;
        if (b < 3) q.fetch(Wb + BLK + B_WPT, C * C, Wb + BLK + B_BP, C);
        if (scr) save(big2, scr + so.Cc, C * (S - 2) * (S - 2));
        dw<S - 2, DW_XW, true>(big2, wdw, wdw + 9 * C, big1, res);
        if (b < 3) q.put(wpw, WPW);
    }
    __syncthreads();
    PROF(25 + 4 * b);
    if (b < 3) stage(Wb + BLK + B_WD, 9 * C, Wb + BLK + B_BD, C, wdw);   // read after the next block's first barrier
}

// One sample: xs (CI*289 bytes) already in shared memory (in big2's first
// bytes), its nonzero-channel list in `list` (nl entries). Ends with the
// centre (32 values) in big1[0..31].
__device__ __forceinline__ void forward_staged(const float* __restrict__ F, float* big1, float* big2, float* res,
                                               const uint8_t* list, int nl, float* scr = nullptr) {
    float* wpw = res + RES;
    float* wdw = wpw + WPW;
    const uint8_t* xs = reinterpret_cast<const uint8_t*>(big2);
    const float* wst = big2 + STEM_W;
    PROF0(21);
    {
        Pre q; q.fetch(F + OFF_BLK + B_WD, 9 * C, F + OFF_BLK + B_BD, C);
        pw<uint8_t, S0, CI, true, false, STEM_PX, STEM_OG>(xs, wst, wst + CI * C, big1, nullptr, list, nl);
        q.put(wdw, WDW);
    }
    __syncthreads();
    PROF(21);
    block<0, 17>(F, big1, big2, res, wpw, wdw, scr);
    block<1, 13>(F, big1, big2, res, wpw, wdw, scr);
    block<2, 9>(F, big1, big2, res, wpw, wdw, scr);
    block<3, 5>(F, big1, big2, res, wpw, wdw, scr);
    if (scr) save(big1, scr + blk_off(3).O, C);                           // block 3's output (1x1)
}

// Load a sample's input bytes (any 4-byte-aligned or not source, global or
// mapped host) to xs, the stem's and block 0's first weights to shared memory,
// then build the list of channels that are nonzero somewhere in the patch.
// Optionally the bytes are also written to `copy_to` (device row).
// channel flags: FLAG_WORDS words (one per input channel, up to 96), the
// nonzero-channel count in the last; the channel list (bytes) follows them
constexpr int FLAG_WORDS = 128, FLAG_COUNT = FLAG_WORDS - 1, LIST_BYTES = 96;
static_assert(CI <= 96 && CI < FLAG_COUNT, "channel flags: up to 96 input channels (3 warp ballots)");
__device__ __forceinline__ int load_sample(const uint8_t* __restrict__ x, const float* __restrict__ F, float* big2, float* res,
                                           uint8_t* list, uint32_t* flags, uint8_t* copy_to) {
    uint8_t* xs = reinterpret_cast<uint8_t*>(big2);
    float* wpw = res + RES;
    PROF0(20);
    if (threadIdx.x < FLAG_WORDS) flags[threadIdx.x] = 0;
    // 16-byte loads when aligned (the rollout's rows are), else 4-byte
    constexpr int NB = CI * P0;
    if ((reinterpret_cast<uintptr_t>(x) & 15) == 0) {
        const uint4* s = reinterpret_cast<const uint4*>(x);
        for (int i = threadIdx.x; i < NB / 16; i += NT) {
            const uint4 v = s[i];
            reinterpret_cast<uint4*>(xs)[i] = v;
            if (copy_to) reinterpret_cast<uint4*>(copy_to)[i] = v;
        }
        for (int j = NB / 16 * 16 + threadIdx.x; j < NB; j += NT) { xs[j] = x[j]; if (copy_to) copy_to[j] = x[j]; }
    } else {
        for (int j = threadIdx.x; j < NB; j += NT) { xs[j] = x[j]; if (copy_to) copy_to[j] = x[j]; }
    }
    stage(F + OFF_W0T, CI * C + C, nullptr, 0, big2 + STEM_W);
    stage(F + OFF_BLK + B_WPT, C * C, F + OFF_BLK + B_BP, C, wpw);
    __syncthreads();
    // channel flags: one warp-pass per channel
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int c = warp; c < CI; c += NT / 32) {
        bool nz = false;
        for (int j = lane; j < P0; j += 32) nz |= xs[c * P0 + j] != 0;
        nz = __any_sync(0xffffffffu, nz);
        if (lane == 0) flags[c] = nz;
    }
    __syncthreads();
    if (warp == 0) {                                 // compact, in channel order
        const bool f0 = flags[lane] != 0, f1 = lane + 32 < CI && flags[lane + 32] != 0,
                   f2 = lane + 64 < CI && flags[lane + 64] != 0;
        const uint32_t m0 = __ballot_sync(0xffffffffu, f0), m1 = __ballot_sync(0xffffffffu, f1),
                       m2 = __ballot_sync(0xffffffffu, f2);
        const uint32_t below = (1u << lane) - 1u;
        if (f0) list[__popc(m0 & below)] = uint8_t(lane);
        if (f1) list[__popc(m0) + __popc(m1 & below)] = uint8_t(lane + 32);
        if (f2) list[__popc(m0) + __popc(m1) + __popc(m2 & below)] = uint8_t(lane + 64);
        if (lane == 0) flags[FLAG_COUNT] = __popc(m0) + __popc(m1) + __popc(m2);
    }
    __syncthreads();
    PROF(20);
    return int(flags[FLAG_COUNT]);
}

// The same from a packed row: cnt entries (pos << 8) | value, the other bytes
// zero. The channel flags come from the entries (no scan).
__device__ __forceinline__ int load_packed(const uint32_t* __restrict__ pk, int cnt, const float* __restrict__ F, float* big2,
                                           float* res, uint8_t* list, uint32_t* flags, uint8_t* copy_to) {
    uint8_t* xs = reinterpret_cast<uint8_t*>(big2);
    float* wpw = res + RES;
    constexpr int NB = CI * P0, NB16 = (NB + 15) / 16;
    if (threadIdx.x < FLAG_WORDS) flags[threadIdx.x] = 0;
    for (int i = threadIdx.x; i < NB16; i += NT) reinterpret_cast<uint4*>(xs)[i] = make_uint4(0, 0, 0, 0);
    stage(F + OFF_W0T, CI * C + C, nullptr, 0, big2 + STEM_W);     // (after the bytes: STEM_W >= NB16 * 4)
    stage(F + OFF_BLK + B_WPT, C * C, F + OFF_BLK + B_BP, C, wpw);
    __syncthreads();
    for (int e = threadIdx.x; e < cnt; e += NT) {
        const uint32_t v = pk[e];
        const int pos = int(v >> 8);
        xs[pos] = uint8_t(v & 255u);
        flags[pos / P0] = 1u;
    }
    __syncthreads();
    if (copy_to)
        for (int i = threadIdx.x; i < NB / 16; i += NT) reinterpret_cast<uint4*>(copy_to)[i] = reinterpret_cast<const uint4*>(xs)[i];
    if (copy_to)
        for (int j = NB / 16 * 16 + threadIdx.x; j < NB; j += NT) copy_to[j] = xs[j];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (warp == 0) {
        const bool f0 = flags[lane] != 0, f1 = lane + 32 < CI && flags[lane + 32] != 0,
                   f2 = lane + 64 < CI && flags[lane + 64] != 0;
        const uint32_t m0 = __ballot_sync(0xffffffffu, f0), m1 = __ballot_sync(0xffffffffu, f1),
                       m2 = __ballot_sync(0xffffffffu, f2);
        const uint32_t below = (1u << lane) - 1u;
        if (f0) list[__popc(m0 & below)] = uint8_t(lane);
        if (f1) list[__popc(m0) + __popc(m1 & below)] = uint8_t(lane + 32);
        if (f2) list[__popc(m0) + __popc(m1) + __popc(m2 & below)] = uint8_t(lane + 64);
        if (lane == 0) flags[FLAG_COUNT] = __popc(m0) + __popc(m1) + __popc(m2);
    }
    __syncthreads();
    return int(flags[FLAG_COUNT]);
}

}  // namespace fast
}  // namespace trunk
