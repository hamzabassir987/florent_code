// Self-play Voltium census: a teacher plays itself (sampled, T=1) and we count
// how Voltium gets used.
//
//   selfplay_vo MODEL.pt GAMES MAP [MAP...]
//
// OPP=OTHER.pt: MODEL plays OTHER instead of itself (MODEL is team A in even
// games, team B in odd ones; the summary counts MODEL's wins). GREEDY=1: argmax
// actions (as the trainers' evals) instead of sampling.
//
// env: ROUNDS (from the entropy file's game_rounds, else 400), GEN (entropy
// file's map_gen share; 0 = only the given maps), SEED (1), ENTROPY_FILE.
// Per game: Voltium ore tiles on the map (after limit_ore), harvesters built on
// Voltium per team, Voltium collected, ammo converted, sentinel gate calls /
// places, sentinels built, winner.
#include <torch/torch.h>

#include <iomanip>
#include <iostream>
#include <random>

#include "../sim/florent_game.hpp"
#include "../sim/florent_heads.hpp"
#include "../sim/map_gen.hpp"
#include "entropy_file.hpp"
#include "model.hpp"

using namespace florent_rl;

int main(int argc, char** argv) {
    if (argc < 4) { std::cerr << "usage: selfplay_vo MODEL.pt GAMES MAP [MAP...]\n"; return 2; }
    torch::Device dev(torch::cuda::is_available() ? torch::kCUDA : torch::kCPU);
    Teacher net;
    torch::load(net, argv[1], torch::Device(torch::kCPU));
    net->to(dev); net->eval();
    Teacher opp_net{nullptr};
    if (const char* op = std::getenv("OPP")) { opp_net = Teacher(); torch::load(opp_net, op, torch::Device(torch::kCPU)); opp_net->to(dev); opp_net->eval(); }
    const bool GREEDY = std::getenv("GREEDY") && std::atoi(std::getenv("GREEDY")) != 0;
    torch::NoGradGuard ng;
    const int N = std::atoi(argv[2]);
    std::vector<std::string> maps(argv + 3, argv + argc);
    Knobs K{}; K.actor_lr = 0;K.critic_lr = 0; K.epochs = 1;
    read_entropy_file(std::getenv("ENTROPY_FILE") ? std::getenv("ENTROPY_FILE") : "entropy_file", K);
    if (const char* r = std::getenv("ROUNDS")) K.game_rounds = std::atoi(r);
    if (K.game_rounds <= 0) K.game_rounds = 400;
    const float GEN = std::getenv("GEN") ? float(std::atof(std::getenv("GEN"))) : K.map_gen;
    std::mt19937 rng(std::getenv("SEED") ? std::atoi(std::getenv("SEED")) : 1);
    std::uniform_real_distribution<float> U(0.f, 1.f);

    Chooser sample = [&](int, const float* l, const std::vector<uint8_t>& m, float& lp) {
        if (GREEDY) return argmax_choice(l, m, lp);
        double mx = -1e30;
        for (size_t i = 0; i < m.size(); i++) if (m[i]) mx = std::max(mx, double(l[i]));
        std::vector<double> p(m.size(), 0.0); double z = 0;
        for (size_t i = 0; i < m.size(); i++) if (m[i]) { p[i] = std::exp(double(l[i]) - mx); z += p[i]; }
        double r = U(rng) * z; int c = -1;
        for (size_t i = 0; i < m.size(); i++) if (m[i]) { c = int(i); r -= p[i]; if (r <= 0) break; }
        lp = float(std::log(p[c] / z));
        return c;
    };
    Teacher* cur = &net;
    auto logits = [&](int p, const std::vector<float>& obs) {
        auto t = torch::from_blob(const_cast<float*>(obs.data()), {1, long(obs.size())}, torch::kFloat32).clone().to(dev);
        auto o = (*cur)->logits(p, t).to(torch::kCPU).contiguous();
        return std::vector<float>(o.data_ptr<float>(), o.data_ptr<float>() + o.size(1));
    };

    long tot_vo_tiles = 0, tot_vharv = 0, tot_vo = 0, games_with_vharv = 0, games_with_vo_tiles = 0;
    long tot_gate = 0, tot_place = 0, tot_sent = 0, mw = 0, ow = 0, mti = 0, oti = 0;
    std::cout << "game  map            vo_tiles  vo_harv A/B  vo_collected A/B  ammo A/B  gate calls/places  sentinels  winner\n";
    for (int gi = 0; gi < N; gi++) {
        Match m;
        std::string label;
        if (GEN > 0.f && U(rng) < GEN) {
            MapGenParams P; P.core_gap = K.core_distance; P.core_gap_min = K.core_distance_min; P.pit_share = K.pit_share; P.maze_share = K.maze_share; P.squeeze_share = K.squeeze_share;
            std::mt19937_64 mr(rng());
            m.load_bytes(generate_map(P, mr, nullptr), rng()); label = "generated";
        } else {
            label = maps[gi % maps.size()]; m.load(label, rng());
            label = label.substr(label.find_last_of('/') + 1);
        }
        m.reset();
        m.game.max_turns = K.game_rounds;
        { const uint64_t os = rng(); m.game.limit_ore(pick_ore_radius(K, os), os); }
        int vo_tiles = 0;
        for (auto e : m.game.env) vo_tiles += e == fe::ORE_VO;
        int vharv[2] = {0, 0}, gate = 0, place = 0, sent[2] = {0, 0};
        while (!m.game.over) {
            for (int a : m.acting_units()) {
                if (a >= int(m.game.ents.size()) || !m.game.ents[a].alive) continue;
                const int type = m.game.ents[a].type, team = m.game.ents[a].team;
                cur = (opp_net && team != (gi & 1)) ? &opp_net : &net;
                if (type == fe::SPIKE || type == fe::SENTINEL) {
                    const bool first = !m.memories.count(a); m.observe(a); Candidate c;
                    const bool fired = spike_action(m.game, a, c, first);
                    if (fired) m.act(a, c);
                    else if (type == fe::SPIKE && destruct_turn(m.game, a, first)) {   // the turret network: self-destruct?
                        std::vector<float> o; m.encode_only(a, o);
                        for (auto& c2 : decide_destruct(logits(P_GUNNER, o).data(), sample).actions) m.act(a, c2);
                    }
                    continue;
                }
                const int p = policy_of_type(type);
                if (p < 0) continue;
                m.observe(a);
                std::vector<float> obs; m.encode_only(a, obs);
                if (p == P_LAUNCHER && destruct_turn(m.game, a, false)) {   // the launcher's self-destruct turn
                    const auto da = decide_destruct(logits(P_GUNNER, obs).data(), sample).actions;
                    for (auto& c2 : da) m.act(a, c2);
                    if (!da.empty()) continue;
                }
                int8_t plan4[4]; plan4_from_obs(obs.data(), plan4);
                const int own_l = m.memories.at(a).own_count(fe::LAUNCHER);
                Targets tg; targets_from_memory(m.memories.at(a), tg);
                const bool choice = has_choice(m.game, a, plan4, own_l, &tg);
                if (!needs_forward(m.game, a, choice)) continue;
                std::vector<Candidate> acts;
                Candidate gb;
                if (choice && p == P_BUILDER && sentinel_gate(m.game, a, plan4, own_l, &tg, gb)) {
                    gate++;
                    auto gl = logits(P_SENTINEL, obs);
                    Decision d = decide_gate(gl.data() + head_offset(P_SENTINEL, HS_MODE), sample, gb);
                    if (!d.actions.empty()) { place++; acts = d.actions; }
                }
                if (acts.empty()) acts = decide_turn(m.game, a, logits(p, obs).data(), sample, plan4, own_l, &tg, &m.memories.at(a), !choice).actions;
                for (auto& c : acts) {
                    if (c.kind == ActionKind::Build && c.a == fe::HARVESTER && m.game.inb(c.b, c.c)
                        && m.game.env[m.game.idx(c.b, c.c)] == fe::ORE_VO) {
                        const int before = int(m.game.ents.size());
                        m.act(a, c);
                        if (int(m.game.ents.size()) > before) vharv[team]++;
                        continue;
                    }
                    if (c.kind == ActionKind::Build && c.a == fe::SENTINEL) {
                        const int before = int(m.game.ents.size());
                        m.act(a, c);
                        if (int(m.game.ents.size()) > before) sent[team]++;
                        continue;
                    }
                    m.act(a, c);
                }
            }
            m.game.end_round();
        }
        const auto& T = m.game.teams;
        std::cout << std::setw(4) << gi << "  " << std::left << std::setw(14) << label.substr(0, 14) << std::right
                  << std::setw(9) << vo_tiles << std::setw(8) << vharv[0] << "/" << vharv[1]
                  << std::setw(12) << T[0].vo_collected << "/" << T[1].vo_collected
                  << std::setw(8) << T[0].ammo << "/" << T[1].ammo
                  << std::setw(12) << gate << "/" << place << std::setw(9) << sent[0] << "/" << sent[1]
                  << "  " << m.game.winner << " (round " << m.game.round << ") ti " << T[0].ti_collected << "/" << T[1].ti_collected << (opp_net ? ((gi & 1) ? "  [MODEL=B]" : "  [MODEL=A]") : "") << "\n";
        tot_vo_tiles += vo_tiles; tot_vharv += vharv[0] + vharv[1]; tot_vo += T[0].vo_collected + T[1].vo_collected;
        games_with_vharv += (vharv[0] + vharv[1]) > 0; games_with_vo_tiles += vo_tiles > 0;
        if (opp_net) { const int mt = gi & 1; mw += m.game.winner == mt; ow += m.game.winner == 1 - mt;
                       mti += T[mt].ti_collected; oti += T[1 - mt].ti_collected; }
        tot_gate += gate; tot_place += place; tot_sent += sent[0] + sent[1];
    }
    std::cout << "\n" << N << " games: maps with Voltium ore " << games_with_vo_tiles << ", mean Vo tiles " << double(tot_vo_tiles) / N
              << "\nVoltium harvesters built " << tot_vharv << " (in " << games_with_vharv << " games), Voltium collected " << tot_vo
              << (opp_net ? "\nMODEL (A in even games) vs OPP: MODEL wins " + std::to_string(mw) + ", OPP wins " + std::to_string(ow)
                            + ", mean Ti collected MODEL " + std::to_string(mti / N) + " OPP " + std::to_string(oti / N) : std::string())
              << "\nsentinel gate calls " << tot_gate << ", places " << tot_place << ", sentinels built " << tot_sent << "\n";
}
