// Rollout inference: parity and latency of the fused rollout forward
// (rollout_launch: one launch per batch, rows read from / logits written to
// mapped host memory) against Teacher::logits_split (the reference path).
//   infer_bench CHECKPOINT ROWS.bin [REPS]
// ROWS.bin: neural_train DUMP_INPUTS=... (int32 n, then n x (int32 policy,
// uint8 spatial[ACTOR_SPATIAL], int16 scalars[ACTOR_SCALARS])).
#include <cuda_runtime.h>

#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>

#include "model.hpp"

using namespace florent_rl;
using clk = std::chrono::steady_clock;

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "usage: infer_bench CHECKPOINT ROWS.bin [REPS]\n"; return 2; }
    const int R = argc > 3 ? std::atoi(argv[3]) : 2000;
    Teacher net;
    torch::load(net, argv[1]);
    torch::Device dev(torch::kCUDA);
    net->to(dev); net->eval();
    c10::InferenceMode im;
    // rows
    std::ifstream f(argv[2], std::ios::binary);
    int32_t N = 0; f.read((char*)&N, 4);
    const long SPS = (fe::ACTOR_SPATIAL + 15) / 16 * 16, SCS = (fe::ACTOR_SCALARS * 2 + 15) / 16 * 16;
    int LW = 0; for (int p = 0; p < NUM_POLICIES; p++) LW = std::max(LW, policy_logit_count(p));
    const long LWS = (LW * 4 + 15) / 16 * 16;
    uint8_t *h_sp, *h_sc; float* h_lg; int *h_sel, *h_job;
    cudaHostAlloc(&h_sp, N * SPS, cudaHostAllocMapped); cudaHostAlloc(&h_sc, N * SCS, cudaHostAllocMapped);
    cudaHostAlloc(&h_lg, N * LWS, cudaHostAllocMapped);
    cudaHostAlloc(&h_sel, 4 * N, cudaHostAllocMapped); cudaHostAlloc(&h_job, 4 * N, cudaHostAllocMapped);
    std::vector<int> pol(N);
    for (int k = 0; k < N; k++) {
        f.read((char*)&pol[k], 4);
        f.read((char*)h_sp + k * SPS, fe::ACTOR_SPATIAL);
        f.read((char*)h_sc + k * SCS, 2 * fe::ACTOR_SCALARS);
    }
    std::cout << "rows " << N << "\n";
    uint8_t *d_sp, *d_sc;
    cudaMalloc(&d_sp, N * SPS); cudaMalloc(&d_sc, N * SCS);
    // packed rows (what the rollout's workers send)
    const long PKS = long(fe::ACTOR_SPATIAL) * 4;
    uint32_t* h_pk; cudaHostAlloc(&h_pk, N * PKS, cudaHostAllocMapped);
    std::vector<int> cnt(N), h_cnt(N);
    long tot = 0;
    for (int k = 0; k < N; k++) { cnt[k] = pack_actor_row(h_sp + k * SPS, fe::ACTOR_SPATIAL, h_pk + k * (PKS / 4)); tot += cnt[k]; }
    std::cout << "packed: mean " << tot / N << " entries a row (" << 4 * tot / N << " bytes vs " << fe::ACTOR_SPATIAL << " raw)\n";
    const bool packed = !std::getenv("RAW");
    const void* src = packed ? (const void*)h_pk : (const void*)h_sp;
    const long src_stride = packed ? PKS : SPS;
    auto launch = [&](long n) {
        for (long k = 0; k < n; k++) h_cnt[k] = cnt[h_sel[k]];
        rollout_launch(h_sel, h_job, packed ? h_cnt.data() : nullptr, h_sel, n, src, src_stride, h_sc, SCS, d_sp, SPS, d_sc, SCS, h_lg, LWS / 4);
    };
    // device copies of the inputs for the reference path
    auto sp_all = torch::from_blob(h_sp, {N, SPS}, torch::kUInt8).narrow(1, 0, fe::ACTOR_SPATIAL).to(dev).contiguous();
    auto sc_all = torch::from_blob(h_sc, {N, SCS / 2}, torch::kInt16).narrow(1, 0, fe::ACTOR_SCALARS).to(dev).contiguous();
    // jobs: one per policy
    std::vector<RolloutJobPtrs> jobs;
    for (int p = 0; p < NUM_POLICIES; p++) jobs.push_back(net->rollout_job(p));
    std::vector<int> idx, clampv; std::vector<float> mul;
    net->rollout_feature_map(idx, mul, clampv);
    if (!rollout_setup(jobs, ACTOR_HIDDEN, idx, mul, clampv, SCALAR_CLIP, fe::ACTOR_SCALARS)) { std::cerr << "rollout_setup failed\n"; return 1; }
    auto st = c10::cuda::getStreamFromPool();
    c10::cuda::CUDAStreamGuard g(st);
    // ---- parity: every row under every policy, in batches of 200
    bool ok = true;
    for (int p = 0; p < NUM_POLICIES; p++) {
        double mx = 0, mag = 0;
        const int L = policy_logit_count(p);
        for (int lo = 0; lo < N; lo += 200) {
            const int n = std::min(200, N - lo);
            for (int k = 0; k < n; k++) { h_sel[k] = lo + k; h_job[k] = p; }
            launch(n);
            st.synchronize();
            auto ref = net->logits_split(p, sp_all.narrow(0, lo, n), sc_all.narrow(0, lo, n)).cpu();
            for (int k = 0; k < n; k++)
                for (int o = 0; o < L; o++) {
                    const float a = h_lg[(lo + k) * (LWS / 4) + o], b = ref[k][o].item<float>();
                    mx = std::max(mx, double(std::fabs(a - b))); mag = std::max(mag, double(std::fabs(b)));
                }
        }
        // the device copies of the inputs are exact
        auto dsp = torch::from_blob(d_sp, {N, SPS}, torch::TensorOptions().dtype(torch::kUInt8).device(dev)).narrow(1, 0, fe::ACTOR_SPATIAL);
        auto dsc = torch::from_blob(d_sc, {N, SCS / 2}, torch::TensorOptions().dtype(torch::kInt16).device(dev)).narrow(1, 0, fe::ACTOR_SCALARS);
        const bool same = dsp.equal(sp_all) && dsc.equal(sc_all);
        const bool pass = mx <= 1e-4 * std::max(1.0, mag) && same;
        ok &= pass;
        std::cout << "policy " << p << ": max |fused - reference| " << mx << " (max |logit| " << mag << "), device row copies "
                  << (same ? "exact" : "DIFFER") << (pass ? "   ok" : "   FAIL") << "\n";
    }
    // ---- latency: host-visible round trip (launch + sync), the rollout's mix of policies
    std::cout << std::fixed << std::setprecision(1);
    for (long n : {1L, 8L, 16L, 32L, 64L, 128L, 200L}) {
        // fused
        auto t0 = clk::now();
        for (int r = 0; r < R; r++) {
            const int lo = int((long(r) * 131) % (N - n));
            for (long k = 0; k < n; k++) { h_sel[k] = lo + int(k); h_job[k] = pol[lo + k]; }
            launch(n);
            st.synchronize();
        }
        const double fused = std::chrono::duration<double, std::micro>(clk::now() - t0).count() / R;
        // reference: per policy gather + forward + logits back (no graphs: an upper bound of the old path's kernels)
        t0 = clk::now();
        for (int r = 0; r < R / 4; r++) {
            const int lo = int((long(r) * 131) % (N - n));
            for (int p = 0; p < NUM_POLICIES; p++) {
                std::vector<long> ix; for (long k = 0; k < n; k++) if (pol[lo + k] == p) ix.push_back(lo + k);
                if (ix.empty()) continue;
                auto d = torch::tensor(ix, torch::kLong).to(dev, true);
                auto l = net->logits_split(p, sp_all.index_select(0, d), sc_all.index_select(0, d));
                (void)l.to(torch::kCPU);
            }
        }
        const double ref = std::chrono::duration<double, std::micro>(clk::now() - t0).count() / (R / 4);
        std::cout << "n " << std::setw(4) << n << "   fused round trip " << std::setw(6) << fused << " us   reference path " << std::setw(6) << ref
                  << " us\n";
    }
    std::cout << (ok ? "PARITY OK" : "PARITY FAIL") << std::endl;
    return ok ? 0 : 1;
}
