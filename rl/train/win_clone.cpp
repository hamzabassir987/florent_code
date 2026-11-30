// Filtered behaviour cloning against one fixed opponent ("overfit it").
//
//   win_clone LIVE.pt OPPONENT.pt OUT.pt ITERATIONS MAP [MAP...]
//
// Each iteration: the live policy plays full games against the frozen opponent
// (the opponent greedy, the live policy sampled at LIVE_TEMP, sides alternating) until
// WINS games are won; lost games are dropped. The live policy is then trained by
// maximum likelihood on its own decisions in those won games: every head's
// chosen action (the sentinel gate included), heads weighted equally (K_PER_HEAD
// records of every head per step, as distill). The critic is not trained.
//
//   env: GAMES (128 parallel) WINS (200) LIVE_TEMP (1.0) RECORD_P (0.1: share of the live
//        decisions kept, ~18 KB each) STEPS (400) K_PER_HEAD (256) LR (1e-4)
//        EVAL_EVERY (1) EVAL_GAMES (100: greedy live vs greedy opponent) DEVICE
// Map mix, game_rounds and ore_radius from the entropy file, as neural_train.
#include <omp.h>
#include <torch/torch.h>

#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>

#include "../sim/florent_game.hpp"
#include "../sim/florent_heads.hpp"
#include "../sim/map_gen.hpp"
#include "entropy_file.hpp"
#include "model.hpp"

using namespace florent_rl;
static int env_int(const char* k, int d) { const char* v = std::getenv(k); return v ? std::atoi(v) : d; }
static float env_float(const char* k, float d) { const char* v = std::getenv(k); return v ? float(std::atof(v)) : d; }
static torch::Device g_dev(torch::kCPU);

struct Obs { std::vector<uint8_t> sp; std::vector<int16_t> sc; };
// one recorded head decision of the live policy: its input, head, mask and choice
struct Rec { int policy, head, choice; std::shared_ptr<const Obs> obs; std::vector<uint8_t> mask; };
struct GameStep { std::vector<int> order; size_t pos = 0; bool in_round = false; bool active = true; };
struct Pend { int a = -1, p = -1; std::vector<float> obs; int8_t plan4[4] = {0, 0, 0, 0}; int own_l = 0; Targets tg;
              bool gate = false; Candidate gb; };

static std::shared_ptr<Obs> compact(const std::vector<float>& v) {
    auto o = std::make_shared<Obs>();
    o->sp.resize(fe::ACTOR_SPATIAL); o->sc.resize(fe::ACTOR_SCALARS);
    for (int i = 0; i < fe::ACTOR_SPATIAL; i++) o->sp[i] = uint8_t(std::min(255.f, std::max(0.f, v[i])));
    for (int i = 0; i < fe::ACTOR_SCALARS; i++) o->sc[i] = int16_t(std::min(32767.f, std::max(-32768.f, v[fe::ACTOR_SPATIAL + i])));
    return o;
}
static torch::Tensor batch_raw(const std::vector<const Obs*>& v) {
    const long n = long(v.size()), D = fe::ACTOR_SPATIAL + fe::ACTOR_SCALARS;
    std::vector<float> b(n * D);
    for (long r = 0; r < n; r++) {
        float* x = b.data() + r * D;
        for (int i = 0; i < fe::ACTOR_SPATIAL; i++) x[i] = v[r]->sp[i];
        for (int i = 0; i < fe::ACTOR_SCALARS; i++) x[fe::ACTOR_SPATIAL + i] = v[r]->sc[i];
    }
    return torch::from_blob(b.data(), {n, D}, torch::kFloat32).clone().to(g_dev);
}
static int sample_choice(const float* l, const std::vector<uint8_t>& mk, std::mt19937& rng, double T) {
    double mx = -1e30; for (size_t i = 0; i < mk.size(); i++) if (mk[i]) mx = std::max(mx, double(l[i]));
    std::vector<double> w(mk.size(), 0.0); double z = 0;
    for (size_t i = 0; i < mk.size(); i++) if (mk[i]) { w[i] = std::exp((double(l[i]) - mx) / T); z += w[i]; }
    double u = std::uniform_real_distribution<double>(0, z)(rng), c = 0; int pick = -1;
    for (size_t i = 0; i < mk.size(); i++) if (mk[i]) { pick = int(i); c += w[i]; if (u <= c) break; }
    return pick;
}

int main(int argc, char** argv) {
    if (argc < 6) { std::cerr << "usage: win_clone LIVE.pt OPPONENT.pt OUT.pt ITERATIONS MAP...\n"; return 2; }
    const std::string lpath = argv[1], opath = argv[2], outp = argv[3];
    const int iters = std::atoi(argv[4]);
    std::vector<std::string> maps(argv + 5, argv + argc);
    const int G = env_int("GAMES", 128), WINS = env_int("WINS", 200), STEPS = env_int("STEPS", 400), KH = env_int("K_PER_HEAD", 256);
    const double TEMP = std::max(1e-3f, env_float("LIVE_TEMP", 1.f)), RECORD_P = env_float("RECORD_P", 0.1f);
    {
        const char* d = std::getenv("DEVICE");
        if ((!d || std::string(d) == "cuda") && torch::cuda::is_available()) g_dev = torch::Device(torch::kCUDA);
    }
    Teacher live, opp;
    torch::load(live, lpath, torch::Device(torch::kCPU)); live->to(g_dev);
    torch::load(opp, opath, torch::Device(torch::kCPU)); opp->to(g_dev); opp->eval();
    std::vector<torch::Tensor> actor_params;
    for (int p = 0; p < NUM_POLICIES; p++) for (auto& t : live->actors[p]->parameters()) actor_params.push_back(t);
    torch::optim::Adam optim(actor_params, torch::optim::AdamOptions(env_float("LR", 1e-4f)));
    std::cout << "win_clone: device " << (g_dev.is_cuda() ? "cuda" : "cpu") << ", " << G << " games in parallel, "
              << WINS << " wins per batch, live sampled at T " << TEMP << ", opponent greedy, record share " << RECORD_P << std::endl;

    const std::string KNOB_PATH = std::getenv("ENTROPY_FILE") ? std::getenv("ENTROPY_FILE") : "entropy_file";
    Knobs K{}; K.actor_lr = 0;K.critic_lr = 0; K.epochs = 1;
    read_entropy_file(KNOB_PATH, K);
    std::mt19937 master(4242);
    long game_counter = 0;
    auto load_game = [&](Match& m, std::mt19937& rng, bool real_only) {
        m = Match();
        if (!real_only && K.map_gen > 0.f && std::uniform_real_distribution<float>(0.f, 1.f)(rng) < K.map_gen) {
            MapGenParams P; P.core_gap = K.core_distance; P.core_gap_min = K.core_distance_min; P.pit_share = K.pit_share; P.maze_share = K.maze_share; P.squeeze_share = K.squeeze_share;
            std::mt19937_64 mr(rng());
            if (!m.load_bytes(generate_map(P, mr, nullptr), rng())) { std::cerr << "generated map failed\n"; std::exit(3); }
        } else {
            m.load(maps[rng() % maps.size()], rng());
        }
        m.reset();
        m.game.max_turns = K.game_rounds;
        const uint64_t os = rng(); m.game.limit_ore(pick_ore_radius(K, os), os);
    };

    // plays until a unit needs a forward (true) or the game is over (false); scripted turrets act here
    auto advance = [&](Match& m, GameStep& gs, Pend& pd) -> bool {
        for (;;) {
            if (!gs.in_round) {
                if (m.game.over) return false;
                gs.order = m.acting_units(); gs.pos = 0; gs.in_round = true;
            }
            while (gs.pos < gs.order.size()) {
                const int a = gs.order[gs.pos];
                if (a >= int(m.game.ents.size()) || !m.game.ents[a].alive) { gs.pos++; continue; }
                const int type = m.game.ents[a].type;
                if (type == fe::SPIKE || type == fe::SENTINEL) {
                    const bool first = !m.memories.count(a); m.observe(a); Candidate c;
                    if (spike_action(m.game, a, c, first)) m.act(a, c);
                    gs.pos++; continue;
                }
                const int p = policy_of_type(type);
                if (p < 0) { gs.pos++; continue; }
                m.observe(a);
                m.encode_only(a, pd.obs);
                plan4_from_obs(pd.obs.data(), pd.plan4);
                pd.own_l = m.memories.at(a).own_count(fe::LAUNCHER);
                targets_from_memory(m.memories.at(a), pd.tg);
                if (!has_choice(m.game, a, pd.plan4, pd.own_l, &pd.tg)) { gs.pos++; continue; }
                pd.a = a; pd.p = p;
                pd.gate = p == P_BUILDER && sentinel_gate(m.game, a, pd.plan4, pd.own_l, &pd.tg, pd.gb);
                return true;
            }
            m.game.end_round(); gs.in_round = false;
        }
    };
    // one batched forward per (net, policy); gate rows also get that net's P_SENTINEL forward
    auto forward = [&](const std::vector<int>& idx, std::vector<Pend>& pend, std::vector<std::shared_ptr<Obs>>& ob,
                       const std::vector<char>& is_live, std::vector<std::vector<float>>& L, std::vector<std::vector<float>>& GL) {
        torch::NoGradGuard ng;
        for (int side = 0; side < 2; side++) {
            Teacher& net = side ? live : opp;
            for (int p = 0; p < NUM_POLICIES; p++) {
                std::vector<int> sub; std::vector<const Obs*> rows;
                for (int g : idx) if (pend[g].p == p && bool(is_live[g]) == bool(side)) { sub.push_back(g); rows.push_back(ob[g].get()); }
                if (sub.empty()) continue;
                auto rt = batch_raw(rows);
                auto lg = net->logits(p, rt).to(torch::kCPU).contiguous();
                const long k = lg.size(1);
                for (size_t b = 0; b < sub.size(); b++) L[sub[b]].assign(lg.data_ptr<float>() + b * k, lg.data_ptr<float>() + (b + 1) * k);
                if (p == P_BUILDER) {
                    std::vector<long> gi;
                    for (size_t b = 0; b < sub.size(); b++) if (pend[sub[b]].gate) gi.push_back(long(b));
                    if (!gi.empty()) {
                        auto gl = net->logits(P_SENTINEL, rt.index_select(0, torch::tensor(gi, torch::kLong).to(g_dev))).to(torch::kCPU).contiguous();
                        const long w = gl.size(1), off = head_offset(P_SENTINEL, HS_MODE);
                        for (size_t j = 0; j < gi.size(); j++)
                            GL[sub[gi[j]]].assign(gl.data_ptr<float>() + j * w + off, gl.data_ptr<float>() + j * w + off + 2);
                    }
                }
            }
        }
    };
    auto greedy = []() -> Chooser { return [](int, const float* l, const std::vector<uint8_t>& m, float& lp) { return argmax_choice(l, m, lp); }; };

    // eval: greedy live vs greedy opponent, sides alternating, real maps only
    auto evaluate = [&](int it) {
        const int EG = env_int("EVAL_GAMES", 100);
        live->eval();
        std::vector<Match> ev(EG); std::vector<GameStep> gs(EG); std::vector<Pend> pend(EG); std::vector<std::shared_ptr<Obs>> ob(EG);
        std::vector<char> need(EG, 0), lv(EG, 0);
        std::mt19937 er(0xC10Eu + unsigned(it));
        for (int e = 0; e < EG; e++) { std::mt19937 r2(er()); load_game(ev[e], r2, true); }
        for (;;) {
            #pragma omp parallel for schedule(dynamic, 1)
            for (int e = 0; e < EG; e++) {
                need[e] = gs[e].active && advance(ev[e], gs[e], pend[e]);
                if (need[e]) { ob[e] = compact(pend[e].obs); lv[e] = ev[e].game.ents[pend[e].a].team == (e & 1); }
            }
            std::vector<int> idx;
            for (int e = 0; e < EG; e++) { if (need[e]) idx.push_back(e); else gs[e].active = false; }
            if (idx.empty()) break;
            std::vector<std::vector<float>> L(EG), GL(EG);
            forward(idx, pend, ob, lv, L, GL);
            #pragma omp parallel for schedule(dynamic, 1)
            for (size_t k = 0; k < idx.size(); k++) {
                const int e = idx[k]; Pend& pd = pend[e];
                if (pd.gate && GL[e][1] > GL[e][0]) { ev[e].act(pd.a, pd.gb); gs[e].pos++; continue; }
                Decision d = decide(ev[e].game, pd.a, L[e].data(), greedy(), pd.plan4, pd.own_l, &pd.tg);
                for (auto& c : d.actions) ev[e].act(pd.a, c);
                gs[e].pos++;
            }
        }
        int w = 0, l = 0; long lti = 0, oti = 0;
        for (int e = 0; e < EG; e++) {
            const int lt = e & 1; const fe::Game& gm = ev[e].game;
            if (gm.winner == lt) w++; else if (gm.winner >= 0) l++;
            lti += gm.teams[lt].ti_collected; oti += gm.teams[1 - lt].ti_collected;
        }
        std::cout << "eval " << it << ": live vs opponent (both greedy, " << EG << " games, " << K.game_rounds << " rounds): live wins " << w
                  << ", opponent wins " << l << ", mean Ti collected live " << lti / std::max(1, EG) << " opponent " << oti / std::max(1, EG) << std::endl;
    };

    evaluate(0);
    for (int it = 1; it <= iters; it++) {
        read_entropy_file(KNOB_PATH, K);
        live->eval();
        // ---- collect WINS won games
        std::vector<Match> games(G); std::vector<GameStep> gs(G); std::vector<Pend> pend(G);
        std::vector<std::shared_ptr<Obs>> ob(G); std::vector<std::mt19937> rng(G);
        std::vector<int> live_team(G, 0); std::vector<std::vector<Rec>> grec(G);
        std::vector<char> need(G, 0), lv(G, 0);
        auto start = [&](int g) {
            load_game(games[g], master, false);
            gs[g] = GameStep(); grec[g].clear();
            rng[g].seed(master());
            live_team[g] = int(game_counter++ & 1);
        };
        for (int g = 0; g < G; g++) start(g);
        std::vector<Rec> batch; int won = 0, lost = 0, drawn = 0;
        while (won < WINS) {
            #pragma omp parallel for schedule(dynamic, 1)
            for (int g = 0; g < G; g++) {
                need[g] = advance(games[g], gs[g], pend[g]);
                if (need[g]) { ob[g] = compact(pend[g].obs); lv[g] = games[g].game.ents[pend[g].a].team == live_team[g]; }
            }
            // finished games: keep the wins
            for (int g = 0; g < G; g++) {
                if (need[g]) continue;
                const int w = games[g].game.winner;
                if (w == live_team[g]) { won++; for (auto& r : grec[g]) batch.push_back(std::move(r)); }
                else if (w >= 0) lost++; else drawn++;
                start(g);
            }
            std::vector<int> idx;
            for (int g = 0; g < G; g++) if (need[g]) idx.push_back(g);
            if (idx.empty()) continue;
            std::vector<std::vector<float>> L(G), GL(G);
            forward(idx, pend, ob, lv, L, GL);
            #pragma omp parallel for schedule(dynamic, 1)
            for (size_t k = 0; k < idx.size(); k++) {
                const int g = idx[k]; Pend& pd = pend[g]; Match& m = games[g];
                const bool record = lv[g] && std::uniform_real_distribution<double>(0, 1)(rng[g]) < RECORD_P;
                if (pd.gate) {
                    const std::vector<uint8_t> gm = {1, 1};
                    float lp;
                    const int c = lv[g] ? sample_choice(GL[g].data(), gm, rng[g], TEMP) : argmax_choice(GL[g].data(), gm, lp);
                    if (record) grec[g].push_back({P_SENTINEL, HS_MODE, c, ob[g], gm});
                    if (c == 1) { m.act(pd.a, pd.gb); gs[g].pos++; continue; }
                }
                Decision d = lv[g]
                    ? decide(m.game, pd.a, L[g].data(), [&](int, const float* l, const std::vector<uint8_t>& mk, float& lp) {
                          lp = 0; return sample_choice(l, mk, rng[g], TEMP); }, pd.plan4, pd.own_l, &pd.tg)
                    : decide(m.game, pd.a, L[g].data(), greedy(), pd.plan4, pd.own_l, &pd.tg);
                if (record)
                    for (auto& hr : d.records) {
                        int n = 0; for (uint8_t v : hr.mask) n += v != 0;
                        if (n >= 2) grec[g].push_back({pd.p, hr.head, hr.choice, ob[g], hr.mask});
                    }
                for (auto& c : d.actions) m.act(pd.a, c);
                gs[g].pos++;
            }
        }
        std::cout << "iter " << it << ": played " << (won + lost + drawn) << " games (live won " << won << ", lost " << lost
                  << ", drawn " << drawn << ", win rate " << std::fixed << std::setprecision(1) << 100.0 * won / std::max(1, won + lost + drawn)
                  << "%), " << batch.size() << " head records from the wins" << std::endl;
        // ---- maximum likelihood on the won games, heads weighted equally
        std::vector<std::vector<const Rec*>> by_head(NUM_POLICIES * NUM_HEAD_IDS);
        for (auto& r : batch) by_head[r.policy * NUM_HEAD_IDS + r.head].push_back(&r);
        live->train();
        std::mt19937 brng(uint32_t(it) * 7919u);
        double nll_sum = 0; long nll_n = 0;
        std::vector<double> hn(NUM_POLICIES * NUM_HEAD_IDS, 0.0); std::vector<long> hc(NUM_POLICIES * NUM_HEAD_IDS, 0);
        for (int step = 0; step < STEPS; step++) {
            torch::Tensor loss = torch::zeros({}, g_dev);
            int present = 0;
            for (auto& v : by_head) present += !v.empty();
            if (!present) break;
            for (int p = 0; p < NUM_POLICIES; p++) {
                std::vector<std::pair<int, const Rec*>> rows;
                for (int head = 0; head < NUM_HEAD_IDS; head++) {
                    auto& v = by_head[p * NUM_HEAD_IDS + head];
                    if (v.empty()) continue;
                    std::uniform_int_distribution<size_t> pick(0, v.size() - 1);
                    for (int k = 0; k < KH; k++) rows.push_back({head, v[pick(brng)]});
                }
                if (rows.empty()) continue;
                std::vector<const Obs*> obs; for (auto& r : rows) obs.push_back(r.second->obs.get());
                auto lg = live->logits(p, batch_raw(obs));
                for (int head = 0; head < NUM_HEAD_IDS; head++) {
                    std::vector<long> ri, ch; std::vector<uint8_t> mk;
                    for (size_t b = 0; b < rows.size(); b++) if (rows[b].first == head) {
                        ri.push_back(long(b)); ch.push_back(rows[b].second->choice);
                        mk.insert(mk.end(), rows[b].second->mask.begin(), rows[b].second->mask.end());
                    }
                    if (ri.empty()) continue;
                    const long k = long(ri.size()), nh = HEAD_SIZE[head];
                    auto mask = torch::from_blob(mk.data(), {k, nh}, torch::kUInt8).to(g_dev).to(torch::kBool);
                    auto lsm = torch::log_softmax(lg.index_select(0, torch::tensor(ri, torch::kLong).to(g_dev))
                                                      .narrow(1, head_offset(p, head), nh).masked_fill(~mask, -1e9f), 1);
                    auto nll = -lsm.gather(1, torch::tensor(ch, torch::kLong).to(g_dev).view({k, 1})).squeeze(1);
                    loss = loss + nll.mean() / double(present);
                    const double s = nll.sum().item<double>();
                    hn[p * NUM_HEAD_IDS + head] += s; hc[p * NUM_HEAD_IDS + head] += k; nll_sum += s; nll_n += k;
                }
            }
            optim.zero_grad(); loss.backward();
            torch::nn::utils::clip_grad_norm_(actor_params, 1.0);
            optim.step();
        }
        std::ostringstream o;
        o << "  nll per head:";
        for (int i = 0; i < NUM_POLICIES * NUM_HEAD_IDS; i++)
            if (hc[i]) o << " " << HEAD_NAMES[i % NUM_HEAD_IDS] << " " << std::setprecision(3) << hn[i] / hc[i] << " (" << by_head[i].size() << ")";
        std::cout << o.str() << "\n  mean nll " << (nll_n ? nll_sum / nll_n : 0.0) << std::endl;
        torch::save(live, outp);
        if (env_int("EVAL_EVERY", 1) > 0 && it % env_int("EVAL_EVERY", 1) == 0) evaluate(it);
    }
    std::cout << "WIN_CLONE COMPLETE " << outp << std::endl;
}
