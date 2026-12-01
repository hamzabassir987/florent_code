// C API for the factorized heads (used by rl/tests/heads_parity.py). Linked
// into librlcapi.so together with the engine's own C API.
#include "florent_heads.hpp"
using namespace florent_rl;
extern "C" {
// plan4: 4 planned conveyor directions (N E S W, Dir code, 0 none), or NULL
// own_launchers: launcher-cap count (< 0: no cap)
// targets: ncore < 0: none; else core tiles, then nbld building tiles (y * W + x), own_turrets
static Targets make_tg(const int* tiles, int ncore, int nbld, int own_turrets, int own_vo) {
    Targets t; for (int i = 0; i < ncore; i++) t.core.push_back(tiles[i]);
    for (int i = 0; i < nbld; i++) t.bld.push_back(tiles[ncore + i]);
    t.own_turrets = own_turrets; t.own_vo_harvesters = own_vo; return t;
}
int rl_has_choice(fe::Game* g, int a, const int* plan4, int own_launchers, const int* tiles, int ncore, int nbld, int own_turrets, int own_vo) {
    int8_t p[4]; if (plan4) for (int i = 0; i < 4; i++) p[i] = int8_t(plan4[i]);
    Targets t = make_tg(tiles, ncore, nbld, own_turrets, own_vo);
    return has_choice(*g, a, plan4 ? p : nullptr, own_launchers, ncore < 0 ? nullptr : &t) ? 1 : 0;
}
void rl_pit(fe::Game* g, int* out3) { out3[0] = g->pit_axis; out3[1] = g->pit_at; out3[2] = g->pit_w; }
int rl_policy_of_type(int t) { return policy_of_type(t); }
int rl_policy_logits(int p) { return policy_logit_count(p); }
// Argmax decode. out layout: n_actions, then 5 ints per action (kind,a,b,c,d),
// n_records, then per record: head, choice, mask_len, mask...
int rl_decide(fe::Game* g, int a, const float* logits, int* out, const int* plan4, int own_launchers,
              const int* tiles, int ncore, int nbld, int own_turrets, int own_vo) {
    int8_t p[4]; if (plan4) for (int i = 0; i < 4; i++) p[i] = int8_t(plan4[i]);
    Targets t = make_tg(tiles, ncore, nbld, own_turrets, own_vo);
    Decision d = decide(*g, a, logits, [](int, const float* l, const std::vector<uint8_t>& m, float& lp) {
        return argmax_choice(l, m, lp);
    }, plan4 ? p : nullptr, own_launchers, ncore < 0 ? nullptr : &t);
    int k = 0;
    out[k++] = int(d.actions.size());
    for (auto& c : d.actions) { out[k++] = int(c.kind); out[k++] = c.a; out[k++] = c.b; out[k++] = c.c; out[k++] = c.d; }
    out[k++] = int(d.records.size());
    for (auto& r : d.records) {
        out[k++] = r.head; out[k++] = r.choice; out[k++] = int(r.mask.size());
        for (auto v : r.mask) out[k++] = v;
    }
    return k;
}
// sentinel gate: 1 and the aimed sentinel build in out5 (kind, a, b, c, d) if a
// builder can build one aimed at a known enemy core tile, else 0
int rl_gate(fe::Game* g, int a, const int* plan4, int own_launchers, const int* tiles, int ncore, int nbld, int own_turrets, int own_vo, int* out5) {
    int8_t p[4]; if (plan4) for (int i = 0; i < 4; i++) p[i] = int8_t(plan4[i]);
    Targets t = make_tg(tiles, ncore, nbld, own_turrets, own_vo);
    Candidate c;
    if (!sentinel_gate(*g, a, plan4 ? p : nullptr, own_launchers, ncore < 0 ? nullptr : &t, c)) return 0;
    out5[0] = int(c.kind); out5[1] = c.a; out5[2] = c.b; out5[3] = c.c; out5[4] = c.d;
    return 1;
}
// intention bits from a builder logit row (argmax): returns the 10-bit message
int rl_decide_msg(const float* logits) {
    uint16_t msg = 0;
    Chooser ch = [](int, const float* l, const std::vector<uint8_t>& m, float& lp) { return argmax_choice(l, m, lp); };
    decide_msg(logits, ch, msg);
    return msg;
}
int rl_destruct_turn(fe::Game* g, int a, int first) { return destruct_turn(*g, a, first != 0) ? 1 : 0; }
int rl_msg_turn(int round, int id) { return msg_turn(round, id) ? 1 : 0; }
int rl_conveyor_end_ok(fe::Game* g, int a, int x, int y, int d) { return conveyor_end_ok(*g, a, x, y, d) ? 1 : 0; }
// 0: nothing, 8: fire at xy, 11: self-destruct
int rl_spike(fe::Game* g, int a, int* xy, int first) { Candidate c; if (!spike_action(*g, a, c, first != 0)) return 0; xy[0] = c.a; xy[1] = c.b; return int(c.kind); }
int rl_apply(fe::Game* g, int a, int kind, int p, int q, int r, int s) { Candidate c{ActionKind(kind), p, q, r, s}; return apply_candidate(*g, a, c); }
}

extern "C" int rl_crossing_launcher(const uint8_t* terrain, int W, int H, int x, int y) {
    florent_rl::Targets t; t.terrain = terrain; t.tw = W; t.th = H;
    return florent_rl::crossing_launcher(x, y, &t) ? 1 : 0;
}
