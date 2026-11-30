// Snapshot resume test (neural_train's start-state curriculum): a game played
// greedily by MODEL is saved (Match::snapshot) every 25 rounds; each saved state
// is then resumed and played greedily to the end, and must finish exactly like
// the original game (same winner, round, resources, entities, fog memories and
// team store). Also prints the snapshot sizes (the curriculum's memory budget).
//
//   snapshot_test MODEL.pt MAP [MAP...]      env: ROUNDS (300)
#include <torch/torch.h>

#include <iostream>
#include <random>

#include "../sim/florent_game.hpp"
#include "../sim/florent_heads.hpp"
#include "../train/model.hpp"

using namespace florent_rl;

static Teacher g_net{nullptr};

static std::vector<float> logits(int p, const std::vector<float>& obs) {
    auto t = torch::from_blob(const_cast<float*>(obs.data()), {1, long(obs.size())}, torch::kFloat32).clone();
    auto o = g_net->logits(p, t).contiguous();
    return std::vector<float>(o.data_ptr<float>(), o.data_ptr<float>() + o.size(1));
}

// one round, greedy (as neural_train's evals: gate first, scripted turrets)
static void play_round(Match& m) {
    Chooser greedy = [](int, const float* l, const std::vector<uint8_t>& mk, float& lp) { return argmax_choice(l, mk, lp); };
    for (int a : m.acting_units()) {
        if (a >= int(m.game.ents.size()) || !m.game.ents[a].alive) continue;
        const int type = m.game.ents[a].type;
        if (type == fe::SPIKE || type == fe::SENTINEL) {
            const bool first = !m.memories.count(a); m.observe(a); Candidate c;
            if (spike_action(m.game, a, c, first)) m.act(a, c);
            continue;
        }
        const int p = policy_of_type(type);
        if (p < 0) continue;
        m.observe(a);
        std::vector<float> obs; m.encode_only(a, obs);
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

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "usage: snapshot_test MODEL.pt MAP [MAP...]\n"; return 2; }
    torch::NoGradGuard ng;
    g_net = Teacher();
    torch::load(g_net, argv[1], torch::Device(torch::kCPU));
    g_net->eval();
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
