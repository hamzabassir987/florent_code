// OBS_PROF builds only: rdtsc section timers inside the encoder / observer
// (per-thread accumulators, summed by obs_prof_dump).
#pragma once
#ifdef OBS_PROF
#include <x86intrin.h>
#include <mutex>
#include <vector>
#include <cstdio>
namespace fe {
enum { OP_E_ZERO, OP_E_PATCH, OP_E_TURRET, OP_E_RAYS, OP_E_ROUTE, OP_E_ECORE, OP_E_PATCH2, OP_E_SCAL, OP_E_WALK, OP_E_NAV, OP_E_CLAMP,
       OP_U_MERGE, OP_U_TILES, OP_U_PROBE, OP_U_SYM, OP_U_QUEUES, OP_U_DELIV, OP_U_REPORTS, OP_M1, OP_M2, OP_N };
inline const char* OP_NAMES[OP_N] = {"e.zero", "e.patch", "e.turret", "e.rays", "e.route", "e.ecore", "e.patch2", "e.scal", "e.walk", "e.nav", "e.clamp",
                                    "u.merge", "u.tiles", "u.probe", "u.sym", "u.queues", "u.deliv", "u.reports", "m.clear", "m.slots"};
struct ObsProf { unsigned long long c[OP_N] = {}; unsigned long long calls[OP_N] = {}; };
inline std::mutex g_obs_prof_mu;
inline std::vector<ObsProf*> g_obs_prof_all;
inline ObsProf& obs_prof() {
    thread_local ObsProf* p = nullptr;
    if (!p) { p = new ObsProf(); std::lock_guard<std::mutex> lk(g_obs_prof_mu); g_obs_prof_all.push_back(p); }
    return *p;
}
inline void obs_prof_dump() {
    std::lock_guard<std::mutex> lk(g_obs_prof_mu);
    unsigned long long t[OP_N] = {}, n[OP_N] = {};
    for (auto* p : g_obs_prof_all) for (int k = 0; k < OP_N; k++) { t[k] += p->c[k]; n[k] += p->calls[k]; p->c[k] = 0; p->calls[k] = 0; }
    std::printf("  obs prof (Gcycles / calls):");
    for (int k = 0; k < OP_N; k++) std::printf(" %s %.2f/%llu", OP_NAMES[k], t[k] / 1e9, n[k]);
    std::printf("\n"); std::fflush(stdout);
}
}  // namespace fe
#define OPT(v) unsigned long long v = __rdtsc()
#define OPA(k, t0) do { auto& _p = fe::obs_prof(); const unsigned long long _n = __rdtsc(); _p.c[k] += _n - (t0); _p.calls[k]++; t0 = _n; } while (0)
#else
#define OPT(v)
#define OPA(k, t0)
#endif
