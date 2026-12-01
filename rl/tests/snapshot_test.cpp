// Snapshot resume test (neural_train's start-state curriculum): a game played
// greedily by MODEL is saved (Match::snapshot) every 25 rounds; each saved state
// is then resumed and played greedily to the end, and must finish exactly like
// the original game (same winner, round, resources, entities, fog memories and
// team store). Also prints the snapshot sizes (the curriculum's memory budget).
//
//   snapshot_test MODEL.pt MAP [MAP...]      env: ROUNDS (300)
#include <torch/torch.h>

#include <cmath>
#include <iostream>
#include <random>

#include "../sim/florent_game.hpp"
#include "../sim/florent_heads.hpp"
#include "../train/model.hpp"

using namespace florent_rl;

static Teacher g_net{nullptr};
static std::mt19937 g_rng(7);
static bool g_sample = false;      // sample actions (mirror test) instead of argmax

static std::vector<float> logits(int p, const std::vector<float>& obs) {
    auto t = torch::from_blob(const_cast<float*>(obs.data()), {1, long(obs.size())}, torch::kFloat32).clone();
    auto o = g_net->logits(p, t).contiguous();
    return std::vector<float>(o.data_ptr<float>(), o.data_ptr<float>() + o.size(1));
}

// one round, greedy (as neural_train's evals: gate first, scripted turrets)
static void play_round(Match& m) {
    Chooser greedy = [](int, const float* l, const std::vector<uint8_t>& mk, float& lp) {
        if (!g_sample) return argmax_choice(l, mk, lp);
        double mx = -1e30; for (size_t i = 0; i < mk.size(); i++) if (mk[i]) mx = std::max(mx, double(l[i]));
        std::vector<double> w(mk.size(), 0.0); double z = 0;
        for (size_t i = 0; i < mk.size(); i++) if (mk[i]) { w[i] = std::exp(double(l[i]) - mx); z += w[i]; }
        double u = std::uniform_real_distribution<double>(0, z)(g_rng); int c = -1;
        for (size_t i = 0; i < mk.size(); i++) if (mk[i]) { c = int(i); u -= w[i]; if (u <= 0) break; }
        lp = 0; return c;
    };
    for (int a : m.acting_units()) {
        if (a >= int(m.game.ents.size()) || !m.game.ents[a].alive) continue;
        const int type = m.game.ents[a].type;
        if (type == fe::SPIKE || type == fe::SENTINEL) {
            const bool first = !m.memories.count(a); m.observe(a); Candidate c;
            const bool fired = spike_action(m.game, a, c, first);
            if (fired) m.act(a, c);
            else if (type == fe::SPIKE && destruct_turn(m.game, a, first)) {
                std::vector<float> o; m.encode_only(a, o);
                for (auto& c2 : decide_destruct(logits(P_GUNNER, o).data(), greedy).actions) m.act(a, c2);
            }
            continue;
        }
        const int p = policy_of_type(type);
        if (p < 0) continue;
        m.observe(a);
        std::vector<float> obs; m.encode_only(a, obs);
        if (p == P_LAUNCHER && destruct_turn(m.game, a, false)) {
            const auto da = decide_destruct(logits(P_GUNNER, obs).data(), greedy).actions;
            for (auto& c2 : da) m.act(a, c2);
            if (!da.empty()) continue;
        }
        int8_t plan4[4]; plan4_from_obs(obs.data(), plan4);
        const int own_l = m.memories.at(a).own_count(fe::LAUNCHER);
        Targets tg; targets_from_memory(m.memories.at(a), tg);
        const bool choice = has_choice(m.game, a, plan4, own_l, &tg);
        if (!needs_forward(m.game, a, choice)) continue;
        Candidate gb;
        if (choice && p == P_BUILDER && sentinel_gate(m.game, a, plan4, own_l, &tg, gb)) {
            auto gl = logits(P_SENTINEL, obs);
            Decision d = decide_gate(gl.data() + head_offset(P_SENTINEL, HS_MODE), greedy, gb);
            if (!d.actions.empty()) { for (auto& c : d.actions) m.act(a, c); continue; }
        }
        for (auto& c : decide_turn(m.game, a, logits(p, obs).data(), greedy, plan4, own_l, &tg, &m.memories.at(a), !choice).actions) m.act(a, c);
    }
    m.game.end_round();
}

// everything that must match after a resume
static uint64_t fingerprint(const Match& m) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](long v) { h = (h ^ uint64_t(v)) * 1099511628211ull; };
    const auto& g = m.game;
    mix(g.round); mix(g.winner); mix(g.over);
    for (int t = 0; t < 2; t++) { const auto& T = g.teams[t]; mix(T.ti); mix(T.vo); mix(T.ammo); mix(T.ti_collected); mix(T.vo_collected); mix(T.units); }
    for (const auto& e : g.ents) { mix(e.id); mix(e.type); mix(e.team); mix(e.x); mix(e.y); mix(e.hp); mix(e.alive); mix(e.dir); mix(e.acd); mix(e.mcd); }
    for (int t = 0; t < 2; t++) for (int k = 0; k < 16; k++) { mix(long(g.teams[t].store[k])); mix(long(g.teams[t].store_next[k])); }
    std::vector<int> keys;      // the living units' memories (dead units' are not kept in a snapshot)
    for (auto& kv : m.memories) if (kv.first < int(g.ents.size()) && g.ents[kv.first].alive) keys.push_back(kv.first);
    std::sort(keys.begin(), keys.end());
    for (int k : keys) {
        const auto& mm = m.memories.at(k);
        mix(k);
        for (auto v : mm.bld_id) mix(v);
        for (auto v : mm.bot_id) mix(v);
        for (auto v : mm.seen_round) mix(v);
        for (auto v : mm.bld_hp) mix(v);
        for (const auto& q : mm.bus_q) for (const auto& b : q) { mix(b.key); mix(b.word); mix(b.due); mix(b.sent); }
        mix(mm.my_msg); for (auto v : mm.tag_msg) mix(v);
        for (auto v : mm.conv_lost) mix(v);
    }
    return h;
}

// Mirror test: a mirrored state must be symmetric (every unit / building of one
// side has its image on the other: type, HP, cooldowns, facing; same resources).
static int check_mirror(const Match& m) {
    const auto& g = m.game;
    int s = -1;
    for (int k = 0; k < 3 && s < 0; k++) {          // the symmetry the cores follow
        const auto& a = g.ents[g.teams[0].core]; const auto& b = g.ents[g.teams[1].core];
        const int mx = k == 2 ? a.x : g.W - 2 - a.x, my = k == 1 ? a.y : g.H - 2 - a.y;
        if (mx == b.x && my == b.y) s = k;
    }
    int bad = 0, n = 0;
    for (const auto& e : g.ents) {
        if (!e.alive || e.type == fe::CORE) continue;
        n++;
        const int mx = s == 2 ? e.x : g.W - 1 - e.x, my = s == 1 ? e.y : g.H - 1 - e.y;
        const int j = e.type == fe::BUILDER ? g.bot[g.idx(mx, my)] : g.bld[g.idx(mx, my)];
        if (j < 0) { bad++; continue; }
        const auto& f = g.ents[j];
        int md = e.dir;
        if (e.dir >= 1 && e.dir <= 8)
            for (int k = 1; k <= 8; k++)
                if (fe::DX[k] == (s == 2 ? fe::DX[e.dir] : -fe::DX[e.dir]) && fe::DY[k] == (s == 1 ? fe::DY[e.dir] : -fe::DY[e.dir])) md = k;
        if (f.team == e.team || f.type != e.type || f.hp != e.hp || f.acd != e.acd || f.mcd != e.mcd || f.hcd != e.hcd || f.dir != md) bad++;
    }
    const auto &A = g.teams[0], &B = g.teams[1];
    if (A.ti != B.ti || A.vo != B.vo || A.ammo != B.ammo || A.ti_collected != B.ti_collected || A.scale != B.scale || A.units != B.units) bad++;
    if (g.ents[A.core].hp != g.ents[B.core].hp) bad++;
    std::cout << "    mirrored state: " << n << " units / buildings, " << bad << " asymmetric\n";
    return bad;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "usage: snapshot_test MODEL.pt|fresh MAP [MAP...]   env MIRROR=1: mirror test\n"; return 2; }
    torch::NoGradGuard ng;
    g_net = Teacher();
    if (std::string(argv[1]) != "fresh") torch::load(g_net, argv[1], torch::Device(torch::kCPU));
    g_net->eval();
    if (std::getenv("MIRROR")) {
        // play to rounds 40 / 80 / 120, mirror each side, check symmetry, then play
        // windows of WINDOW rounds (sampled) from the mirrored state: A vs B wins
        g_sample = true;
        const int WINDOW = std::getenv("WINDOW") ? std::atoi(std::getenv("WINDOW")) : 100;
        const int REP = std::getenv("REP") ? std::atoi(std::getenv("REP")) : 6;
        int bad = 0, wa = 0, wb = 0, ties = 0;
        for (int mi = 2; mi < argc; mi++) {
            Match m;
            if (!m.load(argv[mi], 99 + mi)) { std::cerr << "bad map\n"; return 3; }
            m.reset(); m.game.max_turns = 1000;
            std::cout << argv[mi] << "\n";
            for (int stop : {40, 80, 120}) {
                while (m.game.round < stop && !m.game.over) play_round(m);
                if (m.game.over) break;
                for (int side = 0; side < 2; side++) {
                    Match c = m.mirrored(side, side == 1);
                    bad += check_mirror(c);
                    for (int r = 0; r < REP; r++) {
                        Match w = c.snapshot();
                        w.win_start = w.game.round; w.game.max_turns = w.game.round + WINDOW;
                        while (!w.game.over) play_round(w);
                        if (w.game.winner == 0) wa++; else if (w.game.winner == 1) wb++; else ties++;
                    }
                }
            }
        }
        std::cout << "mirrored windows: A wins " << wa << ", B wins " << wb << ", undecided " << ties << "\n";
        std::cout << (bad ? "MIRROR TEST FAILED" : "MIRROR TEST OK") << "\n";
        return bad ? 1 : 0;
    }
    const int R = std::getenv("ROUNDS") ? std::atoi(std::getenv("ROUNDS")) : 300;
    int bad = 0, checked = 0;
    for (int mi = 2; mi < argc; mi++) {
        Match m;
        if (!m.load(argv[mi], 1234 + mi)) { std::cerr << "bad map " << argv[mi] << "\n"; return 3; }
        m.reset();
        m.game.max_turns = R;
        std::vector<std::pair<int, Match>> saved;
        while (!m.game.over) {
            if (m.game.round > 0 && m.game.round % 25 == 0) saved.push_back({m.game.round, m.snapshot()});
            play_round(m);
        }
        const uint64_t want = fingerprint(m);
        std::cout << argv[mi] << ": ended round " << m.game.round << " winner " << m.game.winner << " (" << m.game.win_condition << ")\n";
        for (auto& [r, sm] : saved) {
            const size_t bytes = sm.approx_bytes();
            Match c = sm.snapshot();
            while (!c.game.over) play_round(c);
            const bool ok = fingerprint(c) == want;
            bad += !ok; checked++;
            std::cout << "  resume from round " << r << ": " << (ok ? "identical" : "DIFFERENT") << "   snapshot ~" << bytes / 1024
                      << " KB, " << sm.memories.size() << " unit memories\n";
        }
    }
    std::cout << (bad ? "SNAPSHOT TEST FAILED " : "SNAPSHOT TEST OK ") << checked - bad << "/" << checked << "\n";
    return bad ? 1 : 0;
}
