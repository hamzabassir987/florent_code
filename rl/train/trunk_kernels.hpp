// Fused CUDA actor trunk (trunk_kernels.cu); plain C interface, no torch.
#pragma once
#include <cstdint>

#define TRUNK_IN_CH 62          // fe::ACTOR_CH
// flat parameter vector length (layout in trunk_kernels.cu): the stem
// (TRUNK_IN_CH x 32 weights + 32 biases), then 4 blocks of 4800
#define TRUNK_FLAT (TRUNK_IN_CH * 32 + 32 + 4 * 4800)
#define TRUNK_SCRATCH 61984     // backward scratch floats per CTA
#define TRUNK_THREADS 320

// grid size (CTAs) for n samples: backward needs grid * TRUNK_SCRATCH scratch
// floats and grid * TRUNK_FLAT gradient-accumulator floats
int trunk_grid(long n);
// x: [n, TRUNK_IN_CH*17*17] uint8 (device); flat: [TRUNK_FLAT]; out: [n, 32]
void trunk_forward(const uint8_t* x, long n, const float* flat, float* out, void* stream);
// gout: [n, 32]; gflat: [TRUNK_FLAT] (overwritten)
void trunk_backward(const uint8_t* x, long n, const float* flat, const float* gout, float* scratch, float* gacc,
                    float* gflat, void* stream);
const char* trunk_last_error();   // nullptr if none

// dst row didx[r] <- src row sidx[r] (r < n), rows of row16 16-byte chunks,
// strides in 16-byte chunks; device pointers (mapped pinned host memory too)
// Fused rollout forward (trunk_kernels.cu): one CTA per row, every policy /
// net in one launch. Row r: slot sel[r], parameters jobs[job[r]]. Reads the
// slot's compact input from (mapped) host rows, copies it to the device rows,
// runs trunk + scalar features + head, writes the logits to the (mapped) host
// logits row. sel / job may be mapped host memory.
struct RolloutJob {
    const float* flat;               // trunk flat parameters (inference_flat)
    const float* fcw; const float* fcb;   // TRANSPOSED [in][hidden], [hidden]
    const float* ow; const float* ob;     // TRANSPOSED [hidden][L], [L]   (L <= 256, hidden <= 256)
    int L, pad;
};
#define ROLLOUT_MAX_FEAT 64
#define ROLLOUT_MAX_SC 64
struct RolloutFeat {                 // scalar features: f = float(sc[idx[f]]) * mul[f], clamped to +-clip if clamp[f]
    int n, nsc, hidden, pad;
    float clip;
    int idx[ROLLOUT_MAX_FEAT]; float mul[ROLLOUT_MAX_FEAT]; int clamp[ROLLOUT_MAX_FEAT];
};
#define ROLLOUT_MAX_ROWS 256       // rows per launch (the per-row ids travel in the kernel parameters)
struct RolloutIO {
    int sel[ROLLOUT_MAX_ROWS];                // slot of each row
    int job[ROLLOUT_MAX_ROWS];                // its job (net * policies + policy)
    int cnt[ROLLOUT_MAX_ROWS];                // packed: entries in its packed row
    int dst[ROLLOUT_MAX_ROWS];                // device row its input is copied to (-1: none)
    long n;
    int packed;                               // 1: h_sp rows are packed (uint32 (pos << 8) | value, cnt entries), else raw bytes
    const uint8_t* h_sp; long sp_stride;      // bytes
    const uint8_t* h_sc; long sc_stride;      // bytes (int16 values)
    uint8_t* d_sp; long dsp_stride;           // device copies of the raw rows, row dst[r] (nullptr: none); stride multiple of 16
    uint8_t* d_sc; long dsc_stride;
    float* h_lg; long lg_stride;              // floats
    const RolloutJob* jobs;
};
void rollout_forward(const RolloutIO& io, const RolloutFeat& feat, void* stream);

// Packed rows -> zeroed device rows: out[r * stride + (e >> 8)] = e & 255 for e in ent[off[r] .. off[r + 1]).
void unpack_rows8(const uint32_t* ent, const long* off, long n, uint8_t* out, long stride, void* stream);
void copy_rows16(const void* src, long src_stride16, const long* sidx, void* dst, long dst_stride16, const long* didx,
                 long n, long row16, void* stream);

// ---- the critic's spatial part (critic_kernels.cu)
#define CRITIC_IN_CH 36         // fe::CRITIC_CH
#define CRITIC_FLAT 15584       // flat parameter vector length (CRITIC_IN_CH * 32 + 32 + 3 * 4800)
#define CRITIC_SCRATCH 33536    // backward scratch floats per CTA
#define CRITIC_OUT 288          // 32 x 3 x 3
// CTAs of the backward: it needs grid * CRITIC_SCRATCH scratch floats and
// grid * CRITIC_FLAT gradient-accumulator floats
int critic_grid(long n);
// x: [n, 29*48*48] uint8; p1: [n, 32*24*24], p2: [n, 32*12*12] (level
// outputs, kept for the backward); out: [n, 288]
// cap on the critic forward's CTAs (0: one per SM): leaves SMs to concurrent latency-bound kernels
void critic_set_forward_ctas(int n);
void critic_forward(const uint8_t* x, long n, const float* flat, float* p1, float* p2, float* out, void* stream);
// gout: [n, 288]; gp1 / gp2: scratch gradients like p1 / p2; gflat overwritten
void critic_backward(const uint8_t* x, long n, const float* flat, const float* p1, const float* p2, const float* gout,
                     float* gp1, float* gp2, float* scratch, float* gacc, float* gflat, void* stream);
