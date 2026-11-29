// Generic fast layer pieces for the fused kernels' backward passes (actor
// trunk: trunk_bwd_fast.cuh, critic: critic_kernels.cu). 512 threads a CTA;
// sizes are template parameters. Input gradients are computed as fused_layers.cuh
// computes them (same order per output); weight gradients split each pixel sum
// over lanes (shuffle reduction): the same terms in another order.
#pragma once
#include <cuda_runtime.h>
#include "fused_layers.cuh"

namespace flf {
using namespace fl;
#ifndef FAST_THREADS
#define FAST_THREADS 512
#endif
constexpr int NT = FAST_THREADS;

// ---------------------------------------------------------------- forward layers
// Same arithmetic as fused_layers.cuh's, output for output (bias, fmaf over the
// inputs in order, residual, ReLU); compile-time sizes, finer items.

// out[o][p] = b[o] + sum_k WT[ch(k)][o] * in[ch(k)][p], PX pixels x OG outputs
// per item (pixels pp + j * Pq: a warp reads consecutive addresses).
// LIST: channels from list[0..nl) (stem); otherwise all NI channels in order.
template <typename T, int S, int NI, bool LIST, bool RESC, int PX, int OG>
__device__ __forceinline__ void pw(const T* __restrict__ in, const float* __restrict__ WT, const float* __restrict__ b,
                                   float* __restrict__ out, const float* __restrict__ r, const uint8_t* __restrict__ list, int nl) {
    constexpr int P = S * S, Pq = (P + PX - 1) / PX, NG = C / OG, items = Pq * NG;
    for (int it = threadIdx.x; it < items; it += NT) {
        const int og = it / Pq, pp = it - og * Pq;
        float a[PX][OG];
        int pix[PX];
#pragma unroll
        for (int j = 0; j < PX; j++) {
            const int p = pp + j * Pq;
            pix[j] = p < P ? p : pp;
#pragma unroll
            for (int k = 0; k < OG; k++) a[j][k] = b[og * OG + k];
        }
        const float4* w4 = reinterpret_cast<const float4*>(WT) + og * (OG / 4);
        auto step = [&](int i) {
            float v[PX];
#pragma unroll
            for (int j = 0; j < PX; j++) v[j] = float(in[i * P + pix[j]]);
            float w[OG];
#pragma unroll
            for (int q = 0; q < OG / 4; q++) *reinterpret_cast<float4*>(w + 4 * q) = w4[i * 8 + q];
#pragma unroll
            for (int k = 0; k < OG; k++)
#pragma unroll
                for (int j = 0; j < PX; j++) a[j][k] = fmaf(w[k], v[j], a[j][k]);
        };
        if constexpr (LIST) {
#pragma unroll 2
            for (int k = 0; k < nl; k++) step(list[k]);
        } else {
#pragma unroll 4
            for (int i = 0; i < NI; i++) step(i);
        }
#pragma unroll
        for (int j = 0; j < PX; j++) {
            const int p = pp + j * Pq;
            if (p >= P) break;
            bool in_crop = false; int q = 0;
            if constexpr (RESC) {
                const int y = p / S, x = p - y * S;
                in_crop = y >= 2 && y < S - 2 && x >= 2 && x < S - 2;
                q = (y - 2) * (S - 4) + (x - 2);
            }
#pragma unroll
            for (int k = 0; k < OG; k++) {
                const int o = og * OG + k;
                float v = a[j][k];
                if (RESC && in_crop) v += r[o * sq(S - 4) + q];
                out[o * P + p] = fmaxf(v, 0.f);
            }
        }
    }
}

// Valid depthwise 3x3 + bias (+ r, the residual) then ReLU, XW outputs per item.
template <int Sin, int XW, bool RES>
__device__ __forceinline__ void dw(const float* __restrict__ in, const float* __restrict__ w, const float* __restrict__ b,
                                   float* __restrict__ out, const float* __restrict__ r) {
    constexpr int So = Sin - 2, Po = So * So, Pin = Sin * Sin, NX = (So + XW - 1) / XW, items = C * So * NX;
    for (int it = threadIdx.x; it < items; it += NT) {
        const int c = it / (So * NX), rem = it - c * (So * NX), y = rem / NX, x0 = (rem - y * NX) * XW;
        const float* ic = in + c * Pin + y * Sin + x0;
        const float* wc = w + c * 9;
        float wk[9];
#pragma unroll
        for (int t = 0; t < 9; t++) wk[t] = wc[t];
        const float bc = b[c];
        float row[3][XW + 2];
#pragma unroll
        for (int ty = 0; ty < 3; ty++)
#pragma unroll
            for (int k = 0; k < XW + 2; k++) row[ty][k] = (x0 + k < Sin) ? ic[ty * Sin + k] : 0.f;
#pragma unroll
        for (int k = 0; k < XW; k++) {
            if (x0 + k >= So) break;
            float acc = bc;
            acc = fmaf(wk[0], row[0][k], acc); acc = fmaf(wk[1], row[0][k + 1], acc); acc = fmaf(wk[2], row[0][k + 2], acc);
            acc = fmaf(wk[3], row[1][k], acc); acc = fmaf(wk[4], row[1][k + 1], acc); acc = fmaf(wk[5], row[1][k + 2], acc);
            acc = fmaf(wk[6], row[2][k], acc); acc = fmaf(wk[7], row[2][k + 1], acc); acc = fmaf(wk[8], row[2][k + 2], acc);
            const int p = y * So + x0 + k;
            if (RES) acc += r[c * Po + p];
            out[c * Po + p] = fmaxf(acc, 0.f);
        }
    }
}

template <int S>
__device__ __forceinline__ void crop(const float* __restrict__ from, float* __restrict__ to) {
    constexpr int so = S - 4, n = C * so * so;
    for (int i = threadIdx.x; i < n; i += NT) {
        const int c = i / (so * so), q = i - c * (so * so), y = q / so, x = q - y * so;
        to[i] = from[c * S * S + (y + 2) * S + (x + 2)];
    }
}

// weights to shared memory, n floats (multiple of 4) then nb from b
struct Pre {
    static constexpr int K = (WPW + 4 * NT - 1) / (4 * NT);
    float4 v[K];
    __device__ __forceinline__ void fetch(const float* w, int n, const float* b, int nb) {
#pragma unroll
        for (int k = 0; k < K; k++) {
            const int j = (threadIdx.x + k * NT) * 4;
            if (j < n) v[k] = __ldg(reinterpret_cast<const float4*>(w + j));
            else if (j < n + nb) v[k] = __ldg(reinterpret_cast<const float4*>(b + (j - n)));
        }
    }
    __device__ __forceinline__ void put(float* to, int n) const {
#pragma unroll
        for (int k = 0; k < K; k++) {
            const int j = (threadIdx.x + k * NT) * 4;
            if (j < n) *reinterpret_cast<float4*>(to + j) = v[k];
        }
    }
};
__device__ __forceinline__ void stage(const float* w, int n, const float* b, int nb, float* to) {
    for (int j = threadIdx.x * 4; j < n + nb; j += NT * 4)
        *reinterpret_cast<float4*>(to + j) = j < n ? __ldg(reinterpret_cast<const float4*>(w + j))
                                                   : __ldg(reinterpret_cast<const float4*>(b + (j - n)));
}


// ---------------------------------------------------------------- backward layers

__device__ __forceinline__ void load(const float* __restrict__ from, float* __restrict__ to, int n) {   // global -> shared, n % 4 == 0
    for (int i = threadIdx.x; i < n / 4; i += NT) reinterpret_cast<float4*>(to)[i] = __ldcg(reinterpret_cast<const float4*>(from) + i);
}
__device__ __forceinline__ void stage(const float* __restrict__ w, int n, float* to) {
    for (int i = threadIdx.x; i < n / 4; i += NT) reinterpret_cast<float4*>(to)[i] = __ldg(reinterpret_cast<const float4*>(w) + i);
}

// g (in place) *= [act > 0], act in global scratch
template <int N>
__device__ __forceinline__ void mask_by(float* g, const float* __restrict__ act) {
    for (int i = threadIdx.x; i < N; i += NT) if (!(__ldcg(act + i) > 0.f)) g[i] = 0.f;
}

// Depthwise weight / bias gradient: gw[c][t] += sum_p g[c][p] in[c][p + t],
// gb[c] += sum_p g[c][p]; g side So = Sin - 2. Thread = (channel, pixel split
// of 16): lanes 0-15 channel 2w, 16-31 channel 2w+1 (16 warps: 32 channels).
template <int Sin>
__device__ __forceinline__ void dw_dw(const float* __restrict__ g, const float* __restrict__ in, float* gw, float* gb) {
    static_assert(NT == 512, "dw_dw: 16 warps x 2 channels");
    constexpr int So = Sin - 2, Po = So * So, Pin = Sin * Sin;
    const int lane = threadIdx.x & 31, c = (threadIdx.x >> 5) * 2 + (lane >> 4), sp = lane & 15;
    const float* gc = g + c * Po;
    const float* ic = in + c * Pin;
    float a[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int p = sp; p < Po; p += 16) {
        const int y = p / So, x = p - y * So;
        const float v = gc[p];
        const float* r = ic + y * Sin + x;
        a[0] = fmaf(v, r[0], a[0]); a[1] = fmaf(v, r[1], a[1]); a[2] = fmaf(v, r[2], a[2]);
        a[3] = fmaf(v, r[Sin], a[3]); a[4] = fmaf(v, r[Sin + 1], a[4]); a[5] = fmaf(v, r[Sin + 2], a[5]);
        a[6] = fmaf(v, r[2 * Sin], a[6]); a[7] = fmaf(v, r[2 * Sin + 1], a[7]); a[8] = fmaf(v, r[2 * Sin + 2], a[8]);
        a[9] += v;
    }
#pragma unroll
    for (int k = 0; k < 10; k++)
#pragma unroll
        for (int o = 8; o; o >>= 1) a[k] += __shfl_xor_sync(0xffffffffu, a[k], o);
    if (sp == 0) {
#pragma unroll
        for (int t = 0; t < 9; t++) gw[c * 9 + t] += a[t];
        gb[c] += a[9];
    }
}

// Input gradient of the valid depthwise conv, masked in place by the
// activation already in `out` (> 0): out[c][Y][X] = [out > 0] * sum_t
// w[c][t] g[c][Y-ty][X-tx] over the taps inside g (side Sin - 2).
template <int Sin>
__device__ __forceinline__ void dw_t_mask(const float* __restrict__ g, const float* __restrict__ w, float* out) {
    constexpr int So = Sin - 2, Po = So * So, Pin = Sin * Sin, items = C * Pin;
    for (int it = threadIdx.x; it < items; it += NT) {
        const int c = it / Pin, p = it - c * Pin, Y = p / Sin, X = p - Y * Sin;
        if (!(out[it] > 0.f)) { out[it] = 0.f; continue; }
        const float* gc = g + c * Po;
        const float* wc = w + c * 9;
        float acc = 0.f;
#pragma unroll
        for (int ty = 0; ty < 3; ty++) {
            const int y = Y - ty;
            if (y < 0 || y >= So) continue;
#pragma unroll
            for (int tx = 0; tx < 3; tx++) {
                const int x = X - tx;
                if (x < 0 || x >= So) continue;
                acc = fmaf(wc[ty * 3 + tx], gc[y * So + x], acc);
            }
        }
        out[it] = acc;
    }
}

// 1x1 weight / bias gradient: gW[o][i] += sum_p g[o][p] in[i][p], gb[o] +=
// sum_p g[o][p] (32 x 32, as stored). Thread = (4 o x 4 i tile, pixel split
// of 8): warp w: o-block w / 2, i-blocks 4 (w & 1) .. +3, lanes = (i-block, split).
template <int P>
__device__ __forceinline__ void pw_dw(const float* __restrict__ g, const float* __restrict__ in, float* gW, float* gb) {
    static_assert(NT == 512, "pw_dw: 16 warps");
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int ob = w >> 1, ib = (w & 1) * 4 + (lane >> 3), sp = lane & 7;
    float a[4][4] = {}, ab[4] = {0, 0, 0, 0};
    const float* g0 = g + ob * 4 * P;
    const float* i0 = in + ib * 4 * P;
    for (int p = sp; p < P; p += 8) {
        float gv[4], iv[4];
#pragma unroll
        for (int k = 0; k < 4; k++) { gv[k] = g0[k * P + p]; iv[k] = i0[k * P + p]; }
#pragma unroll
        for (int k = 0; k < 4; k++) {
            ab[k] += gv[k];
#pragma unroll
            for (int j = 0; j < 4; j++) a[k][j] = fmaf(gv[k], iv[j], a[k][j]);
        }
    }
#pragma unroll
    for (int k = 0; k < 4; k++) {
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int o = 4; o; o >>= 1) a[k][j] += __shfl_xor_sync(0xffffffffu, a[k][j], o);
#pragma unroll
        for (int o = 4; o; o >>= 1) ab[k] += __shfl_xor_sync(0xffffffffu, ab[k], o);
    }
    if (sp == 0) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
#pragma unroll
            for (int j = 0; j < 4; j++) gW[(ob * 4 + k) * C + ib * 4 + j] += a[k][j];
            if (ib == 0) gb[ob * 4 + k] += ab[k];
        }
    }
}

// Transposed 1x1 with mask: out[o][p] = [out > 0] * (sum_i W[i][o] in[i][p]
// (+ r[o][crop q] inside the centre crop if RESC)); W as stored [i][o] in
// shared memory (the transposed layer's input index first). Accumulation as
// the reference (0, then i ascending, then + r, then the mask).
template <int S, bool RESC>
__device__ __forceinline__ void pw_t_mask(const float* __restrict__ in, const float* __restrict__ W, float* out, const float* __restrict__ r) {
    constexpr int P = S * S, PX = 2, OG = 8, Pq = (P + PX - 1) / PX, NG = C / OG, items = Pq * NG;
    for (int it = threadIdx.x; it < items; it += NT) {
        const int og = it / Pq, pp = it - og * Pq;
        float a[PX][OG];
        int pix[PX];
#pragma unroll
        for (int j = 0; j < PX; j++) {
            const int p = pp + j * Pq;
            pix[j] = p < P ? p : pp;
#pragma unroll
            for (int k = 0; k < OG; k++) a[j][k] = 0.f;
        }
        const float4* w4 = reinterpret_cast<const float4*>(W) + og * (OG / 4);
#pragma unroll 4
        for (int i = 0; i < C; i++) {
            float v[PX];
#pragma unroll
            for (int j = 0; j < PX; j++) v[j] = in[i * P + pix[j]];
            float wv[OG];
#pragma unroll
            for (int q = 0; q < OG / 4; q++) *reinterpret_cast<float4*>(wv + 4 * q) = w4[i * 8 + q];
#pragma unroll
            for (int k = 0; k < OG; k++)
#pragma unroll
                for (int j = 0; j < PX; j++) a[j][k] = fmaf(wv[k], v[j], a[j][k]);
        }
#pragma unroll
        for (int j = 0; j < PX; j++) {
            const int p = pp + j * Pq;
            if (p >= P) break;
            bool in_crop = false; int q = 0;
            if constexpr (RESC) {
                const int y = p / S, x = p - y * S;
                in_crop = y >= 2 && y < S - 2 && x >= 2 && x < S - 2;
                q = (y - 2) * (S - 4) + (x - 2);
            }
#pragma unroll
            for (int k = 0; k < OG; k++) {
                const int o = og * OG + k;
                float v = a[j][k];
                if (RESC && in_crop) v += r[o * sq(S - 4) + q];
                out[o * P + p] = out[o * P + p] > 0.f ? v : 0.f;
            }
        }
    }
}


// Sparse 1x1 weight gradient from uint8 inputs: gWT[i][o] += sum_p g[o][p] x[i][p]
// over the nonzero x only (p ascending), gb[o] += sum_p g[o][p]. A warp per
// input channel (lane = output), nonzero pixels found 32 at a time.
template <int P, int NI>
__device__ __forceinline__ void pw_dw_sparse8(const float* __restrict__ g, const uint8_t* __restrict__ xs, float* gWT, float* gb) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float* go = g + lane * P;
    for (int c = warp; c < NI; c += NT / 32) {
        const uint8_t* xc = xs + c * P;
        float a = 0.f;
        for (int p0 = 0; p0 < P; p0 += 32) {
            const int p = p0 + lane;
            const uint8_t v = p < P ? xc[p] : 0;
            uint32_t m = __ballot_sync(0xffffffffu, v != 0);
            while (m) {
                const int j = __ffs(m) - 1; m &= m - 1;
                a = fmaf(go[p0 + j], float(__shfl_sync(0xffffffffu, int(v), j)), a);
            }
        }
        if (a != 0.f) gWT[c * C + lane] += a;
    }
    for (int oo = warp * 2; oo < warp * 2 + 2; oo++) {
        float a = 0.f;
        for (int p = lane; p < P; p += 32) a += g[oo * P + p];
#pragma unroll
        for (int q = 16; q; q >>= 1) a += __shfl_xor_sync(0xffffffffu, a, q);
        if (lane == 0) gb[oo] += a;
    }
}

}  // namespace flf
