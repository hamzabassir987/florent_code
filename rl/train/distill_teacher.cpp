// Distil a trained teacher into a FRESH float teacher (policy and critic), with
// smoothed policy labels so the new teacher starts uncollapsed.
//
//   distill_teacher OLD_TEACHER.pt NEW_TEACHER.pt ITERATIONS MAP [MAP...]
//
// OLD_TEACHER.pt must have the current input size: convert an older checkpoint
// first (widen_input OLD.pt OLD62.pt: zero weights for new channels, same decisions).
//
// Labels: per head, the old teacher's masked distribution mixed with the uniform
// one (ranks kept) just enough that the top action is <= SMOOTH_MAX (0.9) and the
// lowest legal action >= min(SMOOTH_MIN (0.1), 0.5 / n) (see smoothed_label).
// SMOOTH_MAX=1 SMOOTH_MIN=0 disables it.
// Critic: the new critic regresses the old critic's value (MSE) on the critic
// observation of the states the rollout visits (one per game per round).
//
//   env: GAMES (64) ROUNDS (10) STEPS (400) K_PER_HEAD (32) BUF_PER_HEAD (16384)
//        CRITIC_BUF (2048) CRITIC_BATCH (64) CRITIC_W (1) LR (1e-3) SMOOTH_MAX (0.9) SMOOTH_MIN (0.1)
//        TEMP_MIN / TEMP_MAX (0.5 / 1.5) DEVICE INIT (resume the new teacher)
//        EVAL_EVERY (40) EVAL_GAMES (100): new vs old, greedy, sides alternating
//        GATE_LABELS (0): 1 = distil the sentinel gate (P_SENTINEL) from the old
//        teacher's P_SENTINEL too. 0 (default): no gate labels (an older teacher's
//        P_SENTINEL learned sentinel fire, not the gate) and the new gate's output
//        layer is zeroed when saved: PPO starts it at exactly 50/50
// Map mix, game_rounds and ore_radius from the entropy file, as neural_train.
// Iteration 1: the old teacher plays; afterwards the new one (DAgger), sampled
// at each game's temperature.
#include <omp.h>
#include <torch/torch.h>

#include <chrono>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <unordered_map>
#include <random>
#include <sstream>

#include "../sim/florent_game.hpp"
#include "../sim/florent_heads.hpp"
#include "../sim/map_gen.hpp"
#include "entropy_file.hpp"
#include "fused_adam.hpp"
#include "model.hpp"

using namespace florent_rl;
static int env_int(const char* k, int d) { const char* v = std::getenv(k); return v ? std::atoi(v) : d; }
static float env_float(const char* k, float d) { const char* v = std::getenv(k); return v ? float(std::atof(v)) : d; }
static torch::Device g_dev(torch::kCPU);

// Decision inputs live on the device, compact (spatial uint8, scalars int16,
// the same values neural_train trains on): a row store with a free list and a
// reference count per row (the number of head records pointing at it), so the
// rollout's inputs never come back through host memory and training steps
// gather their rows on the device.
static torch::TensorOptions host_opts(torch::ScalarType t) { return torch::TensorOptions().dtype(t).pinned_memory(g_dev.is_cuda()); }
struct ObsStore {
    torch::Tensor sp, sc;                 // [cap, ACTOR_SPATIAL] uint8, [cap, ACTOR_SCALARS] int16
    long cap = 0, hi = 0;                 // rows ever handed out: [0, hi)
    std::vector<int> ref;
    std::vector<long> free_rows;
    long alloc() {
        if (!free_rows.empty()) { const long r = free_rows.back(); free_rows.pop_back(); return r; }
        if (hi == cap) {                  // grow (x1.5), keeping the rows
            const long nc = std::max<long>(4096, cap + cap / 2);
            auto o = torch::TensorOptions().device(g_dev);
            auto nsp = torch::empty({nc, fe::ACTOR_SPATIAL}, o.dtype(torch::kUInt8));
            auto nsc = torch::empty({nc, fe::ACTOR_SCALARS}, o.dtype(torch::kInt16));
            if (hi) { nsp.narrow(0, 0, hi).copy_(sp.narrow(0, 0, hi)); nsc.narrow(0, 0, hi).copy_(sc.narrow(0, 0, hi)); }
            sp = nsp; sc = nsc; cap = nc; ref.resize(nc, 0);
        }
        return hi++;
    }
    void release(long r) { if (--ref[r] == 0) free_rows.push_back(r); }
};
// Per-step rollout I/O: every waiting game encodes straight into its row of a
// pinned stage; one upload; per policy one forward of each net on the device;
// all logits (old, new, and both gate networks) land in one device table that
// comes back in one copy.
struct StepIO {
    long G = 0, LW = 0, LMAX = 0, GW = 0;
    torch::Tensor h_sp, h_sc, d_sp, d_sc, h_lg, d_lg, h_idx;
    void init(long g) {
        G = g;
        for (int p = 0; p < NUM_POLICIES; p++) LMAX = std::max<long>(LMAX, policy_logit_count(p));
        GW = policy_logit_count(P_SENTINEL);
        LW = 2 * LMAX + 2 * GW;
        h_sp = torch::zeros({G, fe::ACTOR_SPATIAL}, host_opts(torch::kUInt8));
        h_sc = torch::zeros({G, fe::ACTOR_SCALARS}, host_opts(torch::kInt16));
        h_lg = torch::zeros({G, LW}, host_opts(torch::kFloat32));
        h_idx = torch::zeros({(2 * NUM_POLICIES + 4) * G}, host_opts(torch::kLong));
        if (g_dev.is_cuda()) {
            auto o = torch::TensorOptions().device(g_dev);
            d_sp = torch::zeros({G, fe::ACTOR_SPATIAL}, o.dtype(torch::kUInt8));
            d_sc = torch::zeros({G, fe::ACTOR_SCALARS}, o.dtype(torch::kInt16));
            d_lg = torch::zeros({G, LW}, o.dtype(torch::kFloat32));
        } else { d_sp = h_sp; d_sc = h_sc; d_lg = h_lg; }
    }
    uint8_t* sp_row(int g) { return h_sp.data_ptr<uint8_t>() + long(g) * fe::ACTOR_SPATIAL; }
    int16_t* sc_row(int g) { return h_sc.data_ptr<int16_t>() + long(g) * fe::ACTOR_SCALARS; }
    const float* old_lg(int g) { return h_lg.data_ptr<float>() + long(g) * LW; }
    const float* new_lg(int g) { return old_lg(g) + LMAX; }
    const float* old_gate(int g) { return old_lg(g) + 2 * LMAX; }
    const float* new_gate(int g) { return old_lg(g) + 2 * LMAX + GW; }
    // int64 upload through the pinned scratch at region `reg` (asynchronous; the
    // regions of one step never overlap and the step ends with a blocking copy)
    torch::Tensor upload(const std::vector<long>& v, int reg) {
        long* p = h_idx.data_ptr<long>() + long(reg) * G;
        std::memcpy(p, v.data(), sizeof(long) * v.size());
        auto t = h_idx.narrow(0, long(reg) * G, long(v.size()));
        return g_dev.is_cuda() ? t.to(g_dev, /*non_blocking=*/true) : t.clone();
    }
};
struct CriticRec { std::vector<uint8_t> sp; std::vector<int32_t> sc; float v = 0; };
struct GameStep { std::vector<int> order; size_t pos = 0; bool in_round = false; int rounds = 0; bool active = true; };
struct Pend { int a = -1, p = -1; uint8_t* sp = nullptr; int16_t* sc = nullptr; int8_t plan4[4] = {0, 0, 0, 0}; int own_l = 0; Targets tg;
             bool gate = false; Candidate gb;     // gate: a builder that can build an aimed sentinel (sentinel_gate)
             bool msg_only = false;
             bool sd = false; };                 // a turret self-destruct decision (P_GUNNER, decide_destruct)

static Chooser greedy() {
    return [](int, const float* l, const std::vector<uint8_t>& m, float& lp) { return argmax_choice(l, m, lp); };
}
// smoothed label (log-probabilities over the mask; -1e9 off the mask): the old
// distribution mixed with the uniform one, p' = (1 - e) p + e / n (n legal
// options): every action gets the same extra mass, so the ranks are kept. e is
// the smallest value with the top action <= cap and the lowest >= floor, where
// floor = min(FLOOR, 0.5 / n) (a 0.1 floor each is impossible above 10 options:
// large heads mix at most half way to uniform). cap >= 1 and floor <= 0: no smoothing.
static std::vector<float> smoothed_label(const float* l, const std::vector<uint8_t>& mk, double cap, double floor_) {
    const int n = int(mk.size());
    std::vector<double> p(n, 0.0);
    double mx = -1e30; int legal = 0;
    for (int i = 0; i < n; i++) if (mk[i]) { mx = std::max(mx, double(l[i])); legal++; }
    double z = 0;
    for (int i = 0; i < n; i++) if (mk[i]) { p[i] = std::exp(double(l[i]) - mx); z += p[i]; }
    double pmax = 0, pmin = 1;
    for (int i = 0; i < n; i++) if (mk[i]) { p[i] /= z; pmax = std::max(pmax, p[i]); pmin = std::min(pmin, p[i]); }
    if (legal >= 2) {
        const double u = 1.0 / legal, fl = std::min(floor_, 0.5 * u);
        double e = 0;
        if (cap < 1.0 && pmax > cap && pmax > u) e = std::max(e, (pmax - cap) / (pmax - u));
        if (fl > 0 && pmin < fl && u > pmin) e = std::max(e, (fl - pmin) / (u - pmin));
        e = std::min(1.0, e);
        for (int i = 0; i < n; i++) if (mk[i]) p[i] = (1.0 - e) * p[i] + e * u;
    }
    std::vector<float> out(n, -1e9f);
    for (int i = 0; i < n; i++) if (mk[i]) out[i] = float(std::log(std::max(p[i], 1e-30)));
    return out;
}

int main(int argc, char** argv) {
    if (argc < 5) { std::cerr << "usage: distill_teacher OLD_TEACHER.pt NEW_TEACHER.pt ITERATIONS MAP...\n"; return 2; }
    const std::string opath = argv[1], npath = argv[2];
    const int iters = std::atoi(argv[3]);
    std::vector<std::string> maps(argv + 4, argv + argc);
    const int G = env_int("GAMES", 64), R = env_int("ROUNDS", 10);
    const double CAP = env_float("SMOOTH_MAX", 0.9f), FLOOR = env_float("SMOOTH_MIN", 0.1f);
    const bool GATE_LABELS = env_int("GATE_LABELS", 0) != 0;
    torch::manual_seed(17);
    {
        const char* d = std::getenv("DEVICE");
        if ((!d || std::string(d) == "cuda") && torch::cuda::is_available()) g_dev = torch::Device(torch::kCUDA);
        std::cout << "distill_teacher: device " << (g_dev.is_cuda() ? "cuda" : "cpu") << ", labels: top <= " << CAP << ", lowest >= min(" << FLOOR << ", 0.5/n)" << std::endl;
    }
    Teacher old_t;
    try { torch::load(old_t, opath, torch::Device(torch::kCPU)); }
    catch (const std::exception& e) {
        std::cerr << "cannot load " << opath << " (" << e.what() << ")\nAn older checkpoint needs its input widened first: widen_input OLD.pt OLD62.pt\n";
        return 3;
    }
    old_t->to(g_dev); old_t->eval();
    Teacher net;
    if (const char* init = std::getenv("INIT")) torch::load(net, init, torch::Device(torch::kCPU));
    net->to(g_dev);
    FusedAdam opt(net->parameters(), env_float("LR", 1e-3f));

    const std::string KNOB_PATH = std::getenv("ENTROPY_FILE") ? std::getenv("ENTROPY_FILE") : "entropy_file";
    Knobs K{}; K.actor_lr = 0;K.critic_lr = 0; K.epochs = 1;
    read_entropy_file(KNOB_PATH, K);
    std::mt19937 master(99);
    std::vector<Match> games(G);
    std::vector<std::mt19937> grng(G);
    const float TMIN = env_float("TEMP_MIN", 0.5f), TMAX = env_float("TEMP_MAX", 1.5f);
    std::vector<float> gtemp(G, 1.f);
    auto new_game = [&](int i, int start_round) {
        games[i] = Match();
        if (K.map_gen > 0.f && std::uniform_real_distribution<float>(0.f, 1.f)(master) < K.map_gen) {
            MapGenParams P; P.core_gap = K.core_distance; P.core_gap_min = K.core_distance_min; P.pit_share = K.pit_share; P.maze_share = K.maze_share; P.squeeze_share = K.squeeze_share;
            std::mt19937_64 mr(master());
            if (!games[i].load_bytes(generate_map(P, mr, nullptr), master())) { std::cerr << "generated map failed to load\n"; std::exit(3); }
        } else {
            games[i].load(maps[master() % maps.size()], master());
        }
        games[i].reset();
        games[i].game.round = start_round;
        games[i].game.max_turns = K.game_rounds;
        { const uint64_t os = master(); games[i].game.limit_ore(pick_ore_radius(K, os), os); }
        grng[i].seed(master());
        gtemp[i] = std::uniform_real_distribution<float>(TMIN, std::max(TMIN, TMAX))(grng[i]);
    };
    for (int i = 0; i < G; i++) new_game(i, int(long(i) * std::max(1, K.game_rounds) / G));

    // plays until a unit needs a forward (true) or the game is over / `limit` rounds done
    // (false); scripted turrets act here; one critic observation per round (crit != nullptr)
    auto advance = [&](Match& m, GameStep& gs, Pend& pd, int limit, std::vector<CriticRec>* crit) -> bool {
        for (;;) {
            if (!gs.in_round) {
                if (m.game.over || gs.rounds >= limit) return false;
                gs.order = m.acting_units(); gs.pos = 0; gs.in_round = true;
                if (crit && m.round_critic()) {
                    CriticRec c;
                    c.sp.resize(m.critic_channels.size());
                    for (size_t i = 0; i < c.sp.size(); i++) c.sp[i] = uint8_t(std::min(255, std::max(0, m.critic_channels[i])));
                    c.sc = m.critic_scalars;
                    crit->push_back(std::move(c));
                }
            }
            while (gs.pos < gs.order.size()) {
                const int a = gs.order[gs.pos];
                if (a >= int(m.game.ents.size()) || !m.game.ents[a].alive) { gs.pos++; continue; }
                const int type = m.game.ents[a].type;
                if (type == fe::SPIKE || type == fe::SENTINEL) {   // scripted turrets
                    const bool first = !m.memories.count(a); m.observe(a); Candidate c;
                    const bool fired = spike_action(m.game, a, c, first);
                    if (fired) m.act(a, c);
                    if (!fired && type == fe::SPIKE && destruct_turn(m.game, a, first)) {   // the turret network: self-destruct?
                        m.encode_compact(a, pd.sp, pd.sc);
                        pd.a = a; pd.p = P_GUNNER; pd.sd = true; pd.msg_only = false; pd.gate = false;
                        return true;
                    }
                    gs.pos++; continue;
                }
                const int p = policy_of_type(type);
                if (p < 0) { gs.pos++; continue; }
                m.observe(a);
                m.encode_compact(a, pd.sp, pd.sc);
                plan4_from_obs(pd.sp, pd.plan4);
                pd.own_l = m.memories.at(a).own_count(fe::LAUNCHER);
                targets_from_memory(m.memories.at(a), pd.tg);
                pd.sd = false;
                if (p == P_LAUNCHER && destruct_turn(m.game, a, false)) {   // the launcher's self-destruct turn (only that decision)
                    pd.a = a; pd.p = P_GUNNER; pd.sd = true; pd.msg_only = false; pd.gate = false;
                    return true;
                }
                const bool choice = has_choice(m.game, a, pd.plan4, pd.own_l, &pd.tg);
                if (!needs_forward(m.game, a, choice)) { gs.pos++; continue; }
                pd.a = a; pd.p = p; pd.msg_only = !choice;
                pd.gate = choice && p == P_BUILDER && sentinel_gate(m.game, a, pd.plan4, pd.own_l, &pd.tg, pd.gb);
                return true;
            }
            m.game.end_round(); gs.in_round = false; gs.rounds++;
        }
    };
    // One step's forwards: the waiting games' inputs go up in one copy; per
    // policy the old (labels) and new nets run on the device (fused trunk on
    // CUDA); builders asking the sentinel gate also get both gate networks
    // (P_SENTINEL) on the same input. All logits come back in one copy.
    auto forward_step = [&](StepIO& io, const std::vector<int>& idx, std::vector<Pend>& pend) {
        torch::NoGradGuard ng;
        int hi = 0; for (int g : idx) hi = std::max(hi, g);
        if (g_dev.is_cuda()) {
            io.d_sp.narrow(0, 0, hi + 1).copy_(io.h_sp.narrow(0, 0, hi + 1), true);
            io.d_sc.narrow(0, 0, hi + 1).copy_(io.h_sc.narrow(0, 0, hi + 1), true);
        }
        int reg = 0;
        for (int p = 0; p < NUM_POLICIES; p++) {
            std::vector<long> sub, gsub;
            for (int g : idx) if (pend[g].p == p) { sub.push_back(g); if (p == P_BUILDER && pend[g].gate) gsub.push_back(g); }
            if (sub.empty()) continue;
            const long L = policy_logit_count(p);
            auto di = io.upload(sub, reg++);
            auto xs = io.d_sp.index_select(0, di), xc = io.d_sc.index_select(0, di);
            io.d_lg.narrow(1, 0, L).index_copy_(0, di, old_t->logits_split(p, xs, xc));
            io.d_lg.narrow(1, io.LMAX, L).index_copy_(0, di, net->logits_split(p, xs, xc));
            if (!gsub.empty()) {
                auto gi = io.upload(gsub, reg++);
                auto gs_ = io.d_sp.index_select(0, gi), gc = io.d_sc.index_select(0, gi);
                io.d_lg.narrow(1, 2 * io.LMAX, io.GW).index_copy_(0, gi, old_t->logits_split(P_SENTINEL, gs_, gc));
                io.d_lg.narrow(1, 2 * io.LMAX + io.GW, io.GW).index_copy_(0, gi, net->logits_split(P_SENTINEL, gs_, gc));
            }
        }
        if (g_dev.is_cuda()) io.h_lg.narrow(0, 0, hi + 1).copy_(io.d_lg.narrow(0, 0, hi + 1));   // waits for the forwards
    };

    const long BUF_CAP = env_int("BUF_PER_HEAD", 16384), CBUF = env_int("CRITIC_BUF", 2048);
    const int KH = env_int("K_PER_HEAD", 32), STEPS = env_int("STEPS", 400), CB = env_int("CRITIC_BATCH", 64);
    const double CW = env_float("CRITIC_W", 1.f);
    // Head records: per head a ring of BUF_CAP entries, slot h * BUF_CAP + pos.
    // On the host: each slot's input row and policy; on the device: its mask and
    // label padded to MAXW columns (off the head: mask 0, label -1e9).
    int MAXW = 0; for (int h = 0; h < NUM_HEAD_IDS; h++) MAXW = std::max(MAXW, HEAD_SIZE[h]);
    std::vector<long> rec_row(size_t(NUM_HEAD_IDS) * BUF_CAP, -1);
    std::vector<int> rec_pol(size_t(NUM_HEAD_IDS) * BUF_CAP, 0);
    std::vector<long> bsize(NUM_HEAD_IDS, 0), bpos(NUM_HEAD_IDS, 0);
    torch::Tensor RMASK = torch::zeros({long(NUM_HEAD_IDS) * BUF_CAP, MAXW}, torch::TensorOptions().device(g_dev).dtype(torch::kBool));
    torch::Tensor RTLOG = torch::full({long(NUM_HEAD_IDS) * BUF_CAP, MAXW}, -1e9f, torch::TensorOptions().device(g_dev));
    // column of each padded entry in its policy's logit row (padding: column 0, masked)
    torch::Tensor COLIDX;
    {
        std::vector<long> c(size_t(NUM_HEAD_IDS) * MAXW, 0);
        for (int p = 0; p < NUM_POLICIES; p++)
            for (int h : policy_heads(p))
                for (int j = 0; j < HEAD_SIZE[h]; j++) c[size_t(h) * MAXW + j] = head_offset(p, h) + j;
        COLIDX = torch::tensor(c, torch::kLong).view({NUM_HEAD_IDS, MAXW}).to(g_dev);
    }
    ObsStore store;
    // critic ring (device): raw board, scalars, the old critic's value
    torch::Tensor CSP, CSC, CV; long csize = 0, cpos = 0;
    std::mt19937 brng(1234);
    const bool resumed = std::getenv("INIT") != nullptr;
    StepIO io; io.init(G);
    StepIO eio;
    const int T = omp_get_max_threads();
    std::cout << "distill_teacher: " << G << " games x " << R << " rounds, " << STEPS << " steps x " << KH << " per head, "
              << T << " threads" << std::endl;

    for (int it = 1; it <= iters; it++) {
        const auto t_it = std::chrono::steady_clock::now();
        read_entropy_file(KNOB_PATH, K);
        g_turret_destruct = K.turret_destruct;
        for (auto& m : games) m.game.max_turns = K.game_rounds;
        const bool old_plays = it == 1 && !resumed;
        long agree = 0, compared = 0, nsamples = 0;
        std::vector<long> hagree(NUM_HEAD_IDS, 0), hcomp(NUM_HEAD_IDS, 0);
        net->eval();
        double t_fwd = 0;
        {
            std::vector<GameStep> gs(G);
            std::vector<Pend> pend(G);
            for (int gi = 0; gi < G; gi++) { pend[gi].sp = io.sp_row(gi); pend[gi].sc = io.sc_row(gi); }
            // a head record: (head, store row, policy, mask, label)
            struct NewRec { int head; long row; int policy; std::vector<uint8_t> mask; std::vector<float> tlog; };
            std::vector<std::vector<NewRec>> ghr(G);
            std::vector<std::vector<CriticRec>> gcrit(G);
            std::vector<long> gagree(G, 0), gcomp(G, 0), nsamp(G, 0);
            std::vector<std::vector<long>> gha(G, std::vector<long>(NUM_HEAD_IDS, 0)), ghc(G, std::vector<long>(NUM_HEAD_IDS, 0));
            std::vector<char> need(G, 0);
            std::vector<long> gplaced(G, 0), grow(G, -1);
            for (;;) {
                #pragma omp parallel for schedule(dynamic, 1)
                for (int gi = 0; gi < G; gi++)
                    need[gi] = gs[gi].active && advance(games[gi], gs[gi], pend[gi], R, &gcrit[gi]);
                std::vector<int> idx;
                for (int gi = 0; gi < G; gi++) { if (need[gi]) idx.push_back(gi); else gs[gi].active = false; }
                if (idx.empty()) break;
                const auto tf0 = std::chrono::steady_clock::now();
                forward_step(io, idx, pend);
                t_fwd += std::chrono::duration<double>(std::chrono::steady_clock::now() - tf0).count();
                // every waiting game's input gets a store row (released below if it made no record)
                for (int gi : idx) grow[gi] = store.alloc();
                #pragma omp parallel for schedule(dynamic, 1)
                for (size_t k = 0; k < idx.size(); k++) {
                    const int gi = idx[k];
                    Match& m = games[gi];
                    Pend& pd = pend[gi];
                    const float* ol = io.old_lg(gi);
                    const float* nl = io.new_lg(gi);
                    if (pd.gate) {
                        // sentinel gate: label = the old gate network's (smoothed) distribution, for the new gate network
                        const int off = head_offset(P_SENTINEL, HS_MODE);
                        const float* og = io.old_gate(gi) + off;
                        const float* ng = io.new_gate(gi) + off;
                        const std::vector<uint8_t> gm = {1, 1};
                        ghc[gi][HS_MODE]++; gha[gi][HS_MODE] += (og[1] > og[0]) == (ng[1] > ng[0]);
                        const float* GL = old_plays ? og : ng;
                        const double T = std::max(1e-3, double(gtemp[gi]));
                        const double w1 = 1.0 / (1.0 + std::exp((double(GL[0]) - double(GL[1])) / T));
                        const bool place = std::uniform_real_distribution<double>(0, 1)(grng[gi]) < w1;
                        if (GATE_LABELS)
                            ghr[gi].push_back({HS_MODE, grow[gi], P_SENTINEL, gm, smoothed_label(og, gm, CAP, FLOOR)});
                        if (place) { m.act(pd.a, pd.gb); gplaced[gi]++; nsamp[gi]++; gs[gi].pos++; continue; }
                    }
                    Decision dt = (pd.sd ? decide_destruct(ol, greedy()) : decide_turn(m.game, pd.a, ol, greedy(), pd.plan4, pd.own_l, &pd.tg, nullptr, pd.msg_only));
                    Decision ds = (pd.sd ? decide_destruct(nl, greedy()) : decide_turn(m.game, pd.a, nl, greedy(), pd.plan4, pd.own_l, &pd.tg, nullptr, pd.msg_only));
                    gcomp[gi]++;
                    bool same = dt.actions.size() == ds.actions.size();
                    for (size_t j = 0; same && j < dt.actions.size(); j++) {
                        auto &x = dt.actions[j], &y = ds.actions[j];
                        same = x.kind == y.kind && x.a == y.a && x.b == y.b && x.c == y.c && x.d == y.d;
                    }
                    gagree[gi] += same;
                    for (auto& rt : dt.records)
                        for (auto& rs : ds.records)
                            if (rs.head == rt.head) { ghc[gi][rt.head]++; gha[gi][rt.head] += rs.choice == rt.choice; break; }
                    const float* L = old_plays ? ol : nl;
                    std::mt19937& rng = grng[gi];
                    const double T = std::max(1e-3, double(gtemp[gi]));
                    Decision d = (pd.sd ? decide_destruct(L, [&](int, const float* l, const std::vector<uint8_t>& mk, float& lp) {
                        double mx = -1e30; for (size_t i = 0; i < mk.size(); i++) if (mk[i]) mx = std::max(mx, double(l[i]));
                        std::vector<double> w(mk.size(), 0.0); double z = 0;
                        for (size_t i = 0; i < mk.size(); i++) if (mk[i]) { w[i] = std::exp((double(l[i]) - mx) / T); z += w[i]; }
                        double u = std::uniform_real_distribution<double>(0, z)(rng), c = 0; int pick = -1;
                        for (size_t i = 0; i < mk.size(); i++) if (mk[i]) { pick = int(i); c += w[i]; if (u <= c) break; }
                        lp = 0; return pick;
                    }) : decide_turn(m.game, pd.a, L, [&](int, const float* l, const std::vector<uint8_t>& mk, float& lp) {
                        double mx = -1e30; for (size_t i = 0; i < mk.size(); i++) if (mk[i]) mx = std::max(mx, double(l[i]));
                        std::vector<double> w(mk.size(), 0.0); double z = 0;
                        for (size_t i = 0; i < mk.size(); i++) if (mk[i]) { w[i] = std::exp((double(l[i]) - mx) / T); z += w[i]; }
                        double u = std::uniform_real_distribution<double>(0, z)(rng), c = 0; int pick = -1;
                        for (size_t i = 0; i < mk.size(); i++) if (mk[i]) { pick = int(i); c += w[i]; if (u <= c) break; }
                        lp = 0; return pick;
                    }, pd.plan4, pd.own_l, &pd.tg, &m.memories.at(pd.a), pd.msg_only));
                    // labels: every head either decode visited (the old teacher's smoothed distribution)
                    for (auto& c : d.actions) m.act(pd.a, c);
                    for (auto* recs : {&d.records, &dt.records})
                        for (auto& hr : *recs)
                            ghr[gi].push_back({hr.head, grow[gi], pd.p, hr.mask, smoothed_label(ol + head_offset(pd.p, hr.head), hr.mask, CAP, FLOOR)});
                    nsamp[gi]++;
                    gs[gi].pos++;
                }
                // the recorded inputs -> their store rows (device to device)
                std::vector<long> from, to;
                for (int gi : idx) {
                    const bool used = !ghr[gi].empty() && ghr[gi].back().row == grow[gi];
                    if (used) { from.push_back(gi); to.push_back(grow[gi]); }
                    else store.free_rows.push_back(grow[gi]);
                }
                if (!from.empty()) {
                    torch::NoGradGuard ng;
                    auto df = io.upload(from, 2 * NUM_POLICIES + 2), dt = io.upload(to, 2 * NUM_POLICIES + 3);
                    store.sp.index_copy_(0, dt, io.d_sp.index_select(0, df));
                    store.sc.index_copy_(0, dt, io.d_sc.index_select(0, df));
                }
            }
            // critic targets: the old critic's value of every collected critic
            // observation, straight into the device critic ring
            std::vector<CriticRec> fresh;
            for (int gi = 0; gi < G; gi++) for (auto& c : gcrit[gi]) fresh.push_back(std::move(c));
            if (!fresh.empty()) {
                torch::NoGradGuard ng;
                if (!CSP.defined()) {
                    auto o = torch::TensorOptions().device(g_dev);
                    CSP = torch::zeros({CBUF, fe::CRITIC_SPATIAL}, o.dtype(torch::kUInt8));
                    CSC = torch::zeros({CBUF, fe::CRITIC_SCALARS}, o.dtype(torch::kInt32));
                    CV = torch::zeros({CBUF}, o);
                }
                // ring slot of each fresh row (as push_back then overwrite oldest); the last write of a slot wins
                std::vector<long> slot(fresh.size());
                for (size_t r = 0; r < fresh.size(); r++) {
                    if (csize < CBUF) slot[r] = csize++;
                    else { slot[r] = cpos % CBUF; cpos++; }
                }
                std::vector<long> keep_src, keep_dst;
                {
                    std::vector<long> last(CBUF, -1);
                    for (size_t r = 0; r < fresh.size(); r++) last[slot[r]] = long(r);
                    for (long sl = 0; sl < CBUF; sl++) if (last[sl] >= 0) { keep_src.push_back(last[sl]); keep_dst.push_back(sl); }
                }
                const long CHUNK = 1024;
                for (size_t s0 = 0; s0 < keep_src.size(); s0 += CHUNK) {
                    const size_t s1 = std::min(keep_src.size(), s0 + CHUNK), n = s1 - s0;
                    auto hsp = torch::empty({long(n), fe::CRITIC_SPATIAL}, host_opts(torch::kUInt8));
                    auto hsc = torch::empty({long(n), fe::CRITIC_SCALARS}, host_opts(torch::kInt32));
                    auto hdst = torch::empty({long(n)}, host_opts(torch::kLong));
                    #pragma omp parallel for schedule(static)
                    for (long r = 0; r < long(n); r++) {
                        const CriticRec& c = fresh[keep_src[s0 + r]];
                        std::memcpy(hsp.data_ptr<uint8_t>() + r * fe::CRITIC_SPATIAL, c.sp.data(), fe::CRITIC_SPATIAL);
                        std::memcpy(hsc.data_ptr<int32_t>() + r * fe::CRITIC_SCALARS, c.sc.data(), sizeof(int32_t) * fe::CRITIC_SCALARS);
                    }
                    for (long r = 0; r < long(n); r++) hdst.data_ptr<long>()[r] = keep_dst[s0 + r];
                    auto spt = hsp.to(g_dev), sct = hsc.to(g_dev), dst = hdst.to(g_dev);
                    CSP.index_copy_(0, dst, spt);
                    CSC.index_copy_(0, dst, sct);
                    CV.index_copy_(0, dst, old_t->value_split(spt, sct));
                }
            }
            // head records into their rings (host bookkeeping in order; the
            // device mask / label rows uploaded once, last write per slot)
            std::vector<long> up_slot; std::vector<uint8_t> up_mask; std::vector<float> up_tlog;
            std::unordered_map<long, long> slot_pos;           // slot -> its entry in up_*
            // references first, evictions after: a row is freed only once no record (old or new) uses it
            for (int gi = 0; gi < G; gi++) for (auto& nr : ghr[gi]) store.ref[nr.row]++;
            for (int gi = 0; gi < G; gi++) {
                agree += gagree[gi]; compared += gcomp[gi]; nsamples += nsamp[gi];
                for (int h = 0; h < NUM_HEAD_IDS; h++) { hagree[h] += gha[gi][h]; hcomp[h] += ghc[gi][h]; }
                for (auto& nr : ghr[gi]) {
                    const int h = nr.head;
                    long pos;
                    if (bsize[h] < BUF_CAP) pos = bsize[h]++;
                    else { pos = bpos[h] % BUF_CAP; bpos[h]++; }
                    const long sl = long(h) * BUF_CAP + pos;
                    if (rec_row[sl] >= 0) store.release(rec_row[sl]);
                    rec_row[sl] = nr.row; rec_pol[sl] = nr.policy;
                    long e;
                    auto f = slot_pos.find(sl);
                    if (f != slot_pos.end()) e = f->second;
                    else {
                        e = long(up_slot.size()); slot_pos[sl] = e; up_slot.push_back(sl);
                        up_mask.resize(up_mask.size() + MAXW, 0); up_tlog.resize(up_tlog.size() + MAXW, -1e9f);
                    }
                    uint8_t* mk = up_mask.data() + e * MAXW; float* tl = up_tlog.data() + e * MAXW;
                    std::fill(mk, mk + MAXW, 0); std::fill(tl, tl + MAXW, -1e9f);
                    std::copy(nr.mask.begin(), nr.mask.end(), mk);
                    std::copy(nr.tlog.begin(), nr.tlog.end(), tl);
                }
                if (games[gi].game.over) new_game(gi, 0);
            }
            if (!up_slot.empty()) {
                torch::NoGradGuard ng;
                const long n = long(up_slot.size());
                auto ds = torch::tensor(up_slot, torch::kLong).to(g_dev);
                RMASK.index_copy_(0, ds, torch::from_blob(up_mask.data(), {n, MAXW}, torch::kUInt8).to(g_dev).to(torch::kBool));
                RTLOG.index_copy_(0, ds, torch::from_blob(up_tlog.data(), {n, MAXW}, torch::kFloat32).to(g_dev));
            }
        }
        const auto t_roll = std::chrono::steady_clock::now();
        // ---- training: per step K_PER_HEAD records of every head (heads weigh equally)
        // plus CRITIC_BATCH critic rows (MSE to the old critic). Everything is on
        // the device: a step uploads one small index tensor and never syncs.
        net->train();
        torch::Tensor HKL = torch::zeros({NUM_HEAD_IDS}, torch::TensorOptions().device(g_dev).dtype(torch::kFloat64));
        torch::Tensor VSE = torch::zeros({}, torch::TensorOptions().device(g_dev).dtype(torch::kFloat64));
        std::vector<long> hkn(NUM_HEAD_IDS, 0); long vn = 0;
        // pinned index buffers, double-buffered: a step's upload is still in flight while the next one is packed
        const long IDX_MAX = 3L * NUM_HEAD_IDS * KH + CB + 16;
        torch::Tensor hbuf[2] = {torch::empty({IDX_MAX}, host_opts(torch::kLong)), torch::empty({IDX_MAX}, host_opts(torch::kLong))};
        std::optional<torch::Tensor> inflight[2];
        for (int step = 0; step < STEPS; step++) {
            std::vector<long> prow[NUM_POLICIES], pslot[NUM_POLICIES], phead[NUM_POLICIES];
            int heads_present = 0;
            for (int h = 0; h < NUM_HEAD_IDS; h++) {
                if (!bsize[h]) continue;
                heads_present++;
                std::uniform_int_distribution<long> pick(0, bsize[h] - 1);
                for (int k = 0; k < KH; k++) {
                    const long sl = long(h) * BUF_CAP + pick(brng);
                    const int p = rec_pol[sl];
                    prow[p].push_back(rec_row[sl]); pslot[p].push_back(sl); phead[p].push_back(h);
                }
                hkn[h] += KH;
            }
            std::vector<long> cidx;
            if (csize > 0 && CW > 0) {
                std::uniform_int_distribution<long> pick(0, csize - 1);
                const int n = int(std::min<long>(CB, csize));
                for (int r = 0; r < n; r++) cidx.push_back(pick(brng));
                vn += n;
            }
            // one upload: per policy rows | slots | heads, then the critic rows
            torch::Tensor& hb = hbuf[step & 1];
            if (inflight[step & 1]) { if (g_dev.is_cuda()) torch::cuda::synchronize(); inflight[step & 1].reset(); }
            long* hp = hb.data_ptr<long>(); long off = 0;
            long poff[NUM_POLICIES], coff = 0;
            for (int p = 0; p < NUM_POLICIES; p++) {
                poff[p] = off;
                for (auto* v : {&prow[p], &pslot[p], &phead[p]}) { std::memcpy(hp + off, v->data(), sizeof(long) * v->size()); off += long(v->size()); }
            }
            coff = off; std::memcpy(hp + off, cidx.data(), sizeof(long) * cidx.size()); off += long(cidx.size());
            if (!off) continue;
            torch::Tensor d = g_dev.is_cuda() ? hb.narrow(0, 0, off).to(g_dev, /*non_blocking=*/true) : hb.narrow(0, 0, off).clone();
            inflight[step & 1] = d;
            torch::Tensor loss = torch::zeros({}, g_dev);
            for (int p = 0; p < NUM_POLICIES && heads_present; p++) {
                const long n = long(prow[p].size());
                if (!n) continue;
                auto rows = d.narrow(0, poff[p], n), slots = d.narrow(0, poff[p] + n, n), heads = d.narrow(0, poff[p] + 2 * n, n);
                auto nl = net->logits_split(p, store.sp.index_select(0, rows), store.sc.index_select(0, rows));
                auto pl = nl.gather(1, COLIDX.index_select(0, heads));
                auto mask = RMASK.index_select(0, slots);
                auto tlog = RTLOG.index_select(0, slots);
                auto slog = torch::log_softmax(pl.masked_fill(~mask, -1e9f), 1);
                auto kl = (tlog.exp() * (tlog - slog)).masked_fill(~mask, 0.f).sum(1);
                // every present head has exactly KH records: sum_h mean_h / present
                loss = loss + kl.sum() / double(KH * heads_present);
                HKL.index_add_(0, heads, kl.detach().to(torch::kFloat64));
            }
            if (!cidx.empty()) {
                auto ci = d.narrow(0, coff, long(cidx.size()));
                auto se = (net->value_split(CSP.index_select(0, ci), CSC.index_select(0, ci)) - CV.index_select(0, ci)).pow(2);
                loss = loss + CW * se.mean();
                VSE += se.detach().sum().to(torch::kFloat64);
            }
            opt.zero_grad(); loss.backward(); opt.step();
        }
        std::vector<double> hkl(NUM_HEAD_IDS, 0.0);
        {
            auto h = HKL.to(torch::kCPU);
            for (int i = 0; i < NUM_HEAD_IDS; i++) hkl[i] = h[i].item<double>();
        }
        const double vse = VSE.item<double>();
        const auto t_train = std::chrono::steady_clock::now();
        {
            std::ostringstream o;
            o << "  heads:";
            for (int h = 0; h < NUM_HEAD_IDS; h++) {
                if (!hkn[h] && !hcomp[h]) continue;
                o << " " << HEAD_NAMES[h] << " kl " << std::fixed << std::setprecision(3) << (hkn[h] ? hkl[h] / hkn[h] : 0.0)
                  << " agr " << std::setprecision(0) << (hcomp[h] ? 100.0 * hagree[h] / hcomp[h] : 0.0) << "% (" << hcomp[h] << ")";
            }
            std::cout << o.str() << std::endl;
        }
        double klsum = 0; long kln = 0; for (int h = 0; h < NUM_HEAD_IDS; h++) { klsum += hkl[h]; kln += hkn[h]; }
        std::cout << "iter " << it << (old_plays ? " (old plays)" : " (new plays)") << " samples " << nsamples
                  << " kl " << (kln ? klsum / kln : 0.0) << " critic_mse " << (vn ? vse / vn : 0.0)
                  << " action_agreement " << (compared ? double(agree) / compared : 0.0) << " (" << agree << "/" << compared << ")" << std::endl;
        auto secs = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
        std::cout << std::fixed << std::setprecision(2) << "  time: rollout " << secs(t_it, t_roll) << " s (forward " << t_fwd
                  << " s), train " << secs(t_roll, t_train) << " s, store " << store.hi - long(store.free_rows.size()) << " rows"
                  << std::defaultfloat << std::setprecision(6) << std::endl;
        // ---- eval: new vs old, greedy, full games, sides alternating
        const int EV = env_int("EVAL_EVERY", 40), EG = env_int("EVAL_GAMES", 100);
        if (EV > 0 && (it % EV == 0 || it == iters)) {
            const auto t_ev = std::chrono::steady_clock::now();
            net->eval();
            torch::NoGradGuard ng;
            if (eio.G < EG) eio.init(EG);
            int nw = 0, ow = 0; long nti = 0, oti = 0;
            std::mt19937 er(0xE7A1u + unsigned(it));
            std::vector<Match> ev(EG);
            for (int e = 0; e < EG; e++) {
                const uint32_t s1 = er(), s2 = er();
                ev[e].load(maps[(e / 2) % maps.size()], s1); ev[e].reset();
                ev[e].game.max_turns = K.game_rounds; ev[e].game.limit_ore(pick_ore_radius(K, s2), s2);
            }
            std::vector<GameStep> gs(EG);
            std::vector<Pend> pend(EG);
            for (int e = 0; e < EG; e++) { pend[e].sp = eio.sp_row(e); pend[e].sc = eio.sc_row(e); }
            std::vector<char> need(EG, 0);
            for (;;) {
                #pragma omp parallel for schedule(dynamic, 1)
                for (int e = 0; e < EG; e++)
                    need[e] = gs[e].active && advance(ev[e], gs[e], pend[e], 1 << 30, nullptr);
                std::vector<int> idx;
                for (int e = 0; e < EG; e++) { if (need[e]) idx.push_back(e); else gs[e].active = false; }
                if (idx.empty()) break;
                forward_step(eio, idx, pend);
                #pragma omp parallel for schedule(dynamic, 1)
                for (size_t k = 0; k < idx.size(); k++) {
                    const int e = idx[k];
                    Pend& pd = pend[e];
                    const bool mine = ev[e].game.ents[pd.a].team == (e & 1);
                    if (pd.gate) {                     // greedy gate, each side its own gate network
                        const float* GL = (mine ? eio.new_gate(e) : eio.old_gate(e)) + head_offset(P_SENTINEL, HS_MODE);
                        if (GL[1] > GL[0]) { ev[e].act(pd.a, pd.gb); gs[e].pos++; continue; }
                    }
                    Decision d = (pd.sd ? decide_destruct(mine ? eio.new_lg(e) : eio.old_lg(e), greedy()) : decide_turn(ev[e].game, pd.a, mine ? eio.new_lg(e) : eio.old_lg(e), greedy(), pd.plan4, pd.own_l, &pd.tg, &ev[e].memories.at(pd.a), pd.msg_only));
                    for (auto& c : d.actions) ev[e].act(pd.a, c);
                    gs[e].pos++;
                }
            }
            for (int e = 0; e < EG; e++) {
                const int nt = e & 1;
                const fe::Game& gm = ev[e].game;
                if (gm.winner == nt) nw++; else if (gm.winner >= 0) ow++;
                nti += gm.teams[nt].ti_collected; oti += gm.teams[1 - nt].ti_collected;
            }
            std::cout << "eval " << it << ": new vs old (greedy, " << EG << " games, " << K.game_rounds << " rounds): new wins "
                      << nw << ", old wins " << ow << ", mean Ti collected new " << nti / std::max(1, EG) << " old " << oti / std::max(1, EG)
                      << " (" << std::fixed << std::setprecision(1) << secs(t_ev, std::chrono::steady_clock::now()) << " s)" << std::defaultfloat << std::setprecision(6) << std::endl;
        }
        if (it % 5 == 0 || it == iters) {
            if (!GATE_LABELS) {                 // a fresh gate: zero output layer (50/50 for PPO)
                torch::NoGradGuard ng;
                auto a = net->actors[P_SENTINEL]->as<Actor>();
                a->out->weight.zero_(); a->out->bias.zero_();
            }
            torch::save(net, npath);
        }
    }
    std::cout << "DISTILL_TEACHER COMPLETE new teacher=" << npath << std::endl;
}
