// PPO self-play trainer for the float teacher, with factorized heads.
//
// Policy semantics (locked, see SESSION_HANDOFF.md):
//  * every head is its own masked categorical;
//  * one record per participating head: head id, legal mask, choice, old logp;
//  * new logp recomputed per head; ratio and clipping per head; the same
//    team-round advantage applies to every head of that decision;
//  * losses are averaged over head records; log-probs are never summed.
//
// Rollouts (batched): the GAMES training games live ACROSS iterations; each
// iteration plays ROUNDS more rounds of every one (restarting games that end),
// then bootstraps from the critic at the cut. All games advance together: a
// step encodes the next deciding unit of every game (OpenMP, game i on thread
// i % T), runs one forward per policy over all of them, and every game plays
// its unit's decision. Units act in order inside a round, so a step takes one
// unit per game. The critic is deferred: its rows are queued and evaluated in
// big batches (the weights do not change during a rollout). Terminal reward
// only (+1 / -1 / 0). Self-play: one network plays both teams.
//
// PPO: advantages normalized over the batch then clipped to +-ADV_CLIP;
// per-head TARGET entropy (coef * H / H.detach(): each head's push has the
// same size whatever its number of options); separate gradient clipping for
// the policy (actors) and the value (critic); with epochs > 1 a minibatch
// whose KL(old || new) is over KL_STOP ends the iteration's updates.
//
// Eval: every eval_every iterations, eval_games games of the live net against
// the frozen one (half on each side), sampled then greedy; >= PROMOTE greedy
// wins promotes the live net. Greedy game 0 is logged to replays/
// (rl/tools/make_replay.py turns it into an official .replay26).
//
//   neural_train ITERATIONS OUT.pt MAP [MAP...]
//   env: GAMES (200) ROUNDS (150) N_MINI (15 minibatches a pass) VALUE_KEEP (0.1)
//        MICRO (512 rows per forward/backward) CRITIC_BATCH (1024 rows per critic inference)
//        RECORD_P (0.05: share of decisions kept for PPO; ~17 KB each) INIT (checkpoint) START_ITER (0) FROZEN (checkpoint)
//        THREADS (all) DEVICE (cuda if available | cpu) SNAP_EVERY (400)
//        SAVE_EVERY (10) ENTROPY_FILE (./entropy_file)
// Live knobs in the entropy file, see entropy_file.hpp.
#include <omp.h>
#include <torch/torch.h>
#ifdef FLORENT_CUDA_GRAPHS
#include <ATen/cuda/CUDAEvent.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <climits>
#include <iostream>
#include <map>
#include <mutex>
#include <thread>
#include <atomic>
#include <exception>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "../sim/florent_game.hpp"
#include "../../engine/src/obs_prof.hpp"
#include "../sim/florent_heads.hpp"
#include "trunk_fn.hpp"
#include "entropy_file.hpp"
#include "fused_adam.hpp"
#include "game_log.hpp"
#include "../sim/map_gen.hpp"
#include "model.hpp"
#include "trajectory.hpp"

using namespace florent_rl;
namespace fs = std::filesystem;

static int env_int(const char* k, int d) { const char* v = std::getenv(k); return v ? std::atoi(v) : d; }
// ---- builder slots (entropy_file builder_slots 1): 8 builder models, slot = spawn order % 8 (the
// core announces it on the team bus, ObsMemory::my_slot), plus the
// base model (core, launchers, sentinel gate, turrets). Nets: 0 live base, 1 frozen
// base, 2..9 live slots, 10..17 frozen slots. Each phase one slot learns (samples,
// recorded); the other slots play greedy and are not recorded; the base always
// learns. A phase lasts slot_phase (entropy_file, 400) iterations in which the learning slot made
// at least slot_min (200) recorded decisions (a slot that rarely exists, e.g. the 8th
// builder, takes longer). The phase state is kept in RUN/slot_phase.txt.
constexpr int N_SLOTS = 8;
static bool g_slot_mode = false;
static int g_active_slot = 0;
static float env_float(const char* k, float d) { const char* v = std::getenv(k); return v ? float(std::atof(v)) : d; }

constexpr double INITIAL_LR = 3e-5, FINAL_LR = 1e-5;
constexpr double ADV_CLIP = 6.0;
constexpr double KL_STOP = 0.03;
constexpr double CLIP_POL = 1.0, CLIP_VAL = 1.0;    // gradient-norm clip per model
constexpr float VALUE_COEF = 0.5f;
constexpr float PROMOTE = 0.85f;
static int CRITIC_BATCH = 4000;                      // rows per critic inference forward (env CRITIC_BATCH)
static int MICRO = 4000;                              // rows per forward/backward when training (env MICRO)
constexpr int CRITIC_QUEUE = 40000;                 // queued critic rows before an early flush

// ===========================================================================
// LOG FORMATTING
// ===========================================================================
namespace lfmt {
inline std::string num(double x, int w = 9) {
    std::ostringstream o;
    const double a = std::fabs(x);
    if (x != 0.0 && (a < 1e-3 || a >= 1e5)) o << std::scientific << std::setprecision(2);
    else                                    o << std::fixed << std::setprecision(a >= 100 ? 1 : 4);
    o << x;
    std::string s = o.str();
    if ((int)s.size() < w) s.insert(0, w - s.size(), ' ');
    return s;
}
inline std::string ratio(long a, long b) {
    std::ostringstream o;
    o << std::setw(4) << a << "/" << std::left << std::setw(4) << b << std::right
      << " (" << std::fixed << std::setprecision(1) << std::setw(5) << (b ? 100.0 * a / b : 0.0) << "%)";
    return o.str();
}
inline std::string label(const char* l, int w = 12) {
    std::string s(l);
    if ((int)s.size() < w) s.append(w - s.size(), ' ');
    return s;
}
}  // namespace lfmt

// CSV files next to the checkpoint; appended when the run resumes (START_ITER > 0).
static std::ofstream open_log(const fs::path& p, const std::string& header, bool append) {
    const bool fresh = !append || !fs::exists(p);
    std::ofstream f(p, fresh ? std::ios::trunc : std::ios::app);
    if (fresh) f << header << "\n";
    return f;
}

static const char* KIND_NAMES[] = {"wait", "move", "spawn", "convert", "build", "attack", "heal", "destroy", "fire", "rotate", "launch"};
constexpr int NUM_KINDS = 11;

// ===========================================================================
// GAMES
// ===========================================================================
struct EndStat {
    std::string kind;              // map: file stem, or gen_g<gap>[_pit]; + _ore<r> with ore_radius
    int rounds = 0, winner = -1;   // rounds: the game round it ended at
    int start = 0;                 // the round its window started at (a saved-state start: > 0)
    int ti_start[2] = {0, 0};      // Ti collected per team when the window started
    std::string cond;
    int ti_col[2] = {0, 0}, vo_col[2] = {0, 0}, harv[2] = {0, 0}, units[2] = {0, 0};
};
static EndStat end_stat(const fe::Game& g) {
    EndStat e; e.rounds = g.round; e.winner = g.winner; e.cond = g.win_condition;
    for (int t = 0; t < 2; t++) { e.ti_col[t] = g.teams[t].ti_collected; e.vo_col[t] = g.teams[t].vo_collected; }
    for (auto& en : g.ents) if (en.alive) { e.units[en.team]++; if (en.type == fe::HARVESTER) e.harv[en.team]++; }
    return e;
}

struct Rec { int head, choice; std::vector<uint8_t> mask; float old_logp; };

// One recorded decision. Its input (spatial uint8: every actor channel is
// 0..255; scalars int16) lives in the device-side sample store, at `row`.
struct Sample {
    int policy, team;
    int seg, rnd;                  // where its round lives in its slot (for the advantage)
    long row = -1;                 // row in the sample store
    std::vector<Rec> recs;
    float adv = 0;
    int8_t utype = -1;             // the deciding unit's type (turret samples: spike / launcher, for the log)
};

// One team-round of a game segment (team-0 frame for the value).
struct RoundE {
    float value = 0, reward = 0, adv[2] = {0, 0}, ret0 = 0;
    bool terminal = false;
    int keep = -1;                 // -2: keep at the flush; >= 0: index into the kept value rows
    int gr = -1; uint64_t uid = 0; // the game round and the game it belongs to (swing detection)
};
struct Segment {                    // one game's rounds inside this stretch
    std::vector<RoundE> rounds;
    bool terminal = false;
    float boot = 0;                // value after the last round if not terminal
};

// A critic row waiting for its value.
// A critic board row, packed: entry k = (byte position << 8) | value for its
// nonzero bytes (the board is ~99% zeros), as the uint8 cast of the encoder's
// int32 channels (Match::round_critic_packed); expanded on the device (unpack_rows).
struct CriticRow { std::vector<uint32_t> pk; std::vector<int32_t> sc; int seg, rnd; bool boot; bool keep = false; long keep_idx = -1; };

// CPU_PROF build: per-slot rdtsc accumulators of the workers' hot path
#ifdef CPU_PROF
#include <x86intrin.h>
enum { CP_OBSERVE, CP_ENCODE, CP_PACK, CP_TARGETS, CP_CHOICE, CP_GATE, CP_SCRIPTED, CP_ENDROUND, CP_CRITIC, CP_DECIDE, CP_ACT, CP_RECORD, CP_N };
static const char* CP_NAMES[CP_N] = {"observe", "encode", "pack", "targets+plan", "has_choice", "gate", "spike/sentinel", "end_round", "critic_row", "decide", "act", "record"};
#define CPT(v) const unsigned long long v = __rdtsc()
#define CPA(slot, k, t0) (slot).cp[k] += __rdtsc() - (t0)
#else
#define CPT(v)
#define CPA(slot, k, t0)
#endif
// ---- start-state curriculum: saved mid-game states (entropy_file snap_*).
// kind 0: event states, 1: critic-swing states, 2: random states. Each is started snap_repeat
// times (the copies diverge through their own action sampling), then dropped;
// the oldest go first when the memory budget (snap_mb) is exceeded.
struct Snap {
    std::shared_ptr<const Match> m;
    int kind = 0, uses = 0;
    size_t bytes = 0;
    std::string label;             // games.csv kind of the game it came from + what triggered it
    std::string base;              // the map kind of the game it came from (no snapshot prefixes)
};
// kinds 3..10 (builder slots): the state when a builder of slot k - 3 got its slot.
static constexpr int SNAP_KINDS = 11;
struct SnapBuffer {
    std::mutex mu;
    std::deque<Snap> q[SNAP_KINDS];
    size_t bytes = 0, cap = 0;     // cap: the memory budget of EACH kind (snap_mb, per builder slot)
    size_t kbytes[SNAP_KINDS] = {};
    int repeat = 1;                // uses of each saved state (snap_repeat)
    long added[SNAP_KINDS] = {}, started[SNAP_KINDS] = {}, dropped = 0;
    void add(Snap&& sn) {
        std::lock_guard<std::mutex> lk(mu);
        sn.uses = repeat;
        const int k = sn.kind;
        bytes += sn.bytes; kbytes[k] += sn.bytes; added[k]++;
        q[k].push_back(std::move(sn));
        trim(k);
    }
    void trim(int k) {             // each kind on its own budget: its oldest first
        auto& d = q[k];
        while (kbytes[k] > cap && !d.empty()) {
            bytes -= d.front().bytes; kbytes[k] -= d.front().bytes; d.pop_front(); dropped++;
        }
    }
    // one use of a random saved state of this kind (false: none)
    bool take(int kind, std::mt19937_64& rng, std::shared_ptr<const Match>& m, std::string& label, std::string* base = nullptr) {
        std::lock_guard<std::mutex> lk(mu);
        auto& d = q[kind];
        if (d.empty()) return false;
        const size_t i = rng() % d.size();
        m = d[i].m; label = d[i].label; if (base) *base = d[i].base; started[kind]++;
        if (--d[i].uses <= 0) { bytes -= d[i].bytes; kbytes[kind] -= d[i].bytes; d.erase(d.begin() + long(i)); }
        return true;
    }
    size_t count(int kind) { std::lock_guard<std::mutex> lk(mu); return q[kind].size(); }
};
static SnapBuffer g_snaps;

struct Slot {
    uint64_t row_hash = 0;                           // ROW_HASH=1: hash chain of every encoded input row
#ifdef CPU_PROF
    unsigned long long cp[CP_N] = {};
#endif
    Match m;
    std::mt19937_64 rng;
    bool started = false, done = false, paused = false;
    std::vector<int> order; size_t pos = 0; bool in_round = false;
    int start_round = 0;
    int played = 0;                                  // rounds this stretch
    // the unit waiting for a forward
    bool need = false; int ent = -1, policy = -1, net = 0;
    int8_t plan4[4] = {0, 0, 0, 0};                  // the waiting unit's conveyor plan (adjacent tiles N E S W)
    int own_launchers = 0;                           // own launchers it knows of (launcher cap)
    Targets tg;                                      // its target knowledge (turret / convert masks)
    uint8_t* in_sp = nullptr; int16_t* in_sc = nullptr;   // this slot's row of the (pinned) input stage
    uint32_t* pk = nullptr; int pk_n = 0;                 // fused rollout: its packed input row (mapped) and entry count
    long store_row = -1;                                  // fused rollout: the sample-store row its input went to (-1: none)
    long store_skipped = 0;                               // fused rollout: recorded decisions dropped (store full)
    const float* lg = nullptr;                            // its logits row after the forward
    bool recorded = false;                                // the last decision was recorded
    bool dec_greedy = false; int bnet = 0;
    std::vector<uint8_t> slot_seen;                  // slot mode: builders already counted for the spawn states (per entity index)
    bool sd = false; int sd_then = -1;               // turret self-destruct forward (P_GUNNER) first; then this policy (-1: none)
    bool gate = false; Candidate gate_build;              // the waiting builder asks the sentinel gate first
    bool msg_only = false;                                // the waiting builder only chooses its intention (no other choice)
    // play setup
    int net_of[2] = {0, 0}; bool greedy = false, record = true;
    std::vector<ActionLine>* log = nullptr;
    std::string map_path; uint64_t seed = 0;
    std::string kind;                                // for games.csv (see EndStat::kind)
    std::string base_kind;                           // the map kind (a snapshot game: of the game its state came from)
    // start-state curriculum (training games only)
    bool snap_ok = false;                            // new games of this slot may start from a saved state
    bool fresh = true;                               // this slot always restarts at round 0 (fresh_share)
    float phi_prev = 0.f;                            // Ti-collected potential at this round's start (ti_shaping)
    int ti_start[2] = {0, 0};                        // Ti collected per team when the running game's window started
    uint64_t uid = 0;                                // the running game's id (slot << 40 | count)
    uint64_t games_started = 0;
    std::deque<std::pair<std::pair<uint64_t, int>, std::shared_ptr<const Match>>> ring;   // ((game id, round), state) every snap_every rounds
    std::vector<Snap> snap_new;                      // event states found this stretch (added after the rollout)
    int ev_last = -1000;                             // the round of this game's last event state
    int ev_sent[2] = {0, 0}, ev_vo[2] = {0, 0};      // sentinels / Voltium harvesters per team at the last check
    bool ev_core_low[2] = {false, false};
    int ev_raid[2] = {0, 0};                         // consecutive rounds with an enemy builder next to the core
    std::deque<std::pair<int, float>> vhist;         // (round, value) of this game, for swing detection
    uint64_t vhist_uid = 0;
    int swing_last = -1000;
    bool real_maps_only = false;                     // eval: the real maps only
    // outputs
    std::vector<Segment> segs;
    std::vector<Sample> samples;
    std::vector<CriticRow> crit;
    std::vector<EndStat> ended;
    long decisions = 0, oob = 0;
    long tried[NUM_KINDS] = {}, refused[NUM_KINDS] = {};
    double cpu_s = 0;                                // worker time spent on this slot this stretch (PROF_GPU report)
    // PROF_GPU: where its time goes. t_mark: when its state last changed (ns);
    // waits: ready -> picked by the GPU thread, picked -> logits, logits -> claimed by a worker
    long long t_mark = 0; double w_pick = 0, w_gpu = 0, w_worker = 0;
};

struct Setup {
    std::vector<std::string> maps;
    Knobs* K = nullptr;
    float record_p = 1.f, value_keep = 0.25f;
};

static void advance(Slot& s, const Setup& S, int stretch, bool restart, bool train);

// Event-state bookkeeping: per team, sentinels and harvesters on Voltium ore.
static void event_counts(const fe::Game& g, int sent[2], int vo[2]) {
    sent[0] = sent[1] = vo[0] = vo[1] = 0;
    for (const auto& e : g.ents) {
        if (!e.alive || e.team < 0 || e.team > 1) continue;
        if (e.type == fe::SENTINEL) sent[e.team]++;
        else if (e.type == fe::HARVESTER && g.inb(e.x, e.y) && g.env[g.idx(e.x, e.y)] == fe::ORE_VO) vo[e.team]++;
    }
}
static void event_baseline(Slot& s) {
    event_counts(s.m.game, s.ev_sent, s.ev_vo);
    for (int t = 0; t < 2; t++) {
        const int c = s.m.game.teams[t].core;
        const auto& g = s.m.game;
        s.ev_core_low[t] = c >= 0 && c < int(g.ents.size()) && g.ents[c].alive && g.ents[c].max_hp && 10 * g.ents[c].hp < 6 * g.ents[c].max_hp;
    }
    s.ev_raid[0] = s.ev_raid[1] = 0;
    s.ev_last = s.m.game.round;    // no event state right at the start
}
// After a round: did something worth replaying happen? (a sentinel placed, a core
// down to 60% HP, an enemy builder next to a core for 3 rounds in a row, a
// Voltium harvester lost).
// At most one event state per 30 rounds of a game.
static void check_events(Slot& s) {
    const fe::Game& g = s.m.game;
    int sent[2], vo[2];
    event_counts(g, sent, vo);
    const char* why = nullptr;
    for (int t = 0; t < 2 && !why; t++) {
        if (sent[t] > s.ev_sent[t]) why = "sentinel";
        else if (vo[t] < s.ev_vo[t]) why = "vo_harvester_lost";
        const int c = g.teams[t].core;
        if (why || c < 0 || c >= int(g.ents.size()) || !g.ents[c].alive) continue;
        const auto& ce = g.ents[c];
        const bool low = ce.max_hp && 10 * ce.hp < 6 * ce.max_hp;
        if (low && !s.ev_core_low[t]) why = "core_low";
        s.ev_core_low[t] = low;
        bool raider = false;                   // an enemy builder next to the core's 2x2 footprint
        for (int y = ce.y - 1; y <= ce.y + 2 && !raider; y++)
            for (int x = ce.x - 1; x <= ce.x + 2 && !raider; x++) {
                if (!g.inb(x, y)) continue;
                const int b = g.bot[g.idx(x, y)];
                raider = b >= 0 && g.ents[b].alive && g.ents[b].team != t;
            }
        s.ev_raid[t] = raider ? s.ev_raid[t] + 1 : 0;
        if (!why && s.ev_raid[t] == 3) why = "raid";
    }
    for (int t = 0; t < 2; t++) { s.ev_sent[t] = sent[t]; s.ev_vo[t] = vo[t]; }
    if (!why || g.round - s.ev_last < 30) return;
    s.ev_last = g.round;
    Snap sn;
    sn.m = std::make_shared<const Match>(s.m.snapshot());
    sn.kind = 0; sn.bytes = sn.m->approx_bytes();
    sn.label = std::string(why); sn.base = s.base_kind;
    s.snap_new.push_back(std::move(sn));
}

static float g_slot_snap_share = 0.5f, g_slot_snap_p = 0.5f;   // entropy_file slot_snap_share / slot_snap_p
static bool start_from_snapshot(Slot& s, const Setup& S) {
    if (!s.snap_ok) return false;
    // builder slots: a share of the saved-state starts from the learning slot's spawn states
    if (g_slot_mode && std::uniform_real_distribution<float>(0.f, 1.f)(s.rng) < g_slot_snap_share) {
        std::shared_ptr<const Match> sm; std::string label, base;
        if (g_snaps.take(3 + g_active_slot, s.rng, sm, label, &base)) {
            s.base_kind = base;
            if (S.K->snap_mirror) { const int side = int(s.rng() & 1); s.m = sm->mirrored(side, (s.rng() & 1) != 0); label += side ? "_mB" : "_mA"; }
            else s.m = sm->snapshot();
            s.m.win_start = s.m.game.round;
            s.m.game.max_turns = s.m.game.round + S.K->game_rounds;
            s.map_path = sm->map_path; s.seed = sm->seed;
            s.kind = "snapslot" + std::to_string(g_active_slot) + "_" + label + "_" + base;
            return true;
        }
    }
    const float u = std::uniform_real_distribution<float>(0.f, 1.f)(s.rng);
    // fresh slots: only the (older) event / swing shares; the others: event, swing, else random
    int kind = u < S.K->snap_event ? 0 : u < S.K->snap_event + S.K->snap_swing ? 1 : (s.fresh ? -1 : 2);
    if (kind < 0) return false;
    std::shared_ptr<const Match> sm; std::string label, base;
    if (!g_snaps.take(kind, s.rng, sm, label, &base) && (s.fresh || kind == 2 || !g_snaps.take(kind = 2, s.rng, sm, label, &base))) return false;
    s.base_kind = base;
    if (S.K->snap_mirror) {
        const int side = int(s.rng() & 1);
        s.m = sm->mirrored(side, (s.rng() & 1) != 0);
        label += side ? "_mB" : "_mA";
    } else s.m = sm->snapshot();
    s.m.win_start = s.m.game.round;                       // a window of game_rounds from here
    s.m.game.max_turns = s.m.game.round + S.K->game_rounds;
    s.map_path = sm->map_path; s.seed = sm->seed;
    s.kind = (kind == 0 ? "snapev_" : kind == 1 ? "snapsw_" : "snaprd_") + label + "_" + base;
    return true;
}

static void start_game(Slot& s, const Setup& S) {
    s.uid = (s.uid & ~0xFFFFFFFFFFull) | (++s.games_started & 0xFFFFFFFFFFull);
    s.swing_last = -1000;
    if (start_from_snapshot(s, S)) {
        s.start_round = 0;
        s.started = true; s.in_round = false; s.done = false; s.slot_seen.clear(); s.slot_seen.clear();
        s.segs.push_back(Segment());
        event_baseline(s);
        for (int t = 0; t < 2; t++) s.ti_start[t] = s.m.game.teams[t].ti_collected;
        return;
    }
    s.m = Match();
    const bool gen = !s.real_maps_only && S.K->map_gen > 0.f && std::uniform_real_distribution<float>(0.f, 1.f)(s.rng) < S.K->map_gen;
    if (gen) {
        // a generated map (rl/sim/map_gen.hpp): core distance and pits under the entropy file's control
        MapGenParams P; P.core_gap = S.K->core_distance; P.core_gap_min = S.K->core_distance_min; P.pit_share = S.K->pit_share; P.maze_share = S.K->maze_share; P.squeeze_share = S.K->squeeze_share;
        MapGenInfo info;
        const std::string bytes = generate_map(P, s.rng, &info);
        s.map_path = "(generated)";
        s.seed = s.rng() & 0xFFFFFFFFull;
        if (!s.m.load_bytes(bytes, s.seed)) { std::cerr << "generated map failed to load: " << info.line << "\n"; std::exit(3); }
        s.kind = "gen_g" + std::to_string(info.gap) + (info.pit ? "_pit" : "");
    } else {
        s.map_path = S.maps[s.rng() % S.maps.size()];
        s.seed = s.rng() & 0xFFFFFFFFull;
        if (!s.m.load(s.map_path, s.seed)) { std::cerr << "bad map " << s.map_path << "\n"; std::exit(3); }
        s.kind = fs::path(s.map_path).stem().string();
    }
    const uint64_t ore_seed = s.rng();
    const int ore_r = pick_ore_radius(*S.K, ore_seed);
    if (ore_r >= 0) s.kind += "_ore" + std::to_string(ore_r);
    s.base_kind = s.kind;
    s.m.reset();
    s.m.game.round = s.start_round;
    s.start_round = 0;              // staggered once (the games of iteration 0); every restart starts at round 0
    s.m.win_start = 0;
    s.m.game.max_turns = S.K->game_rounds;
    s.m.game.limit_ore(ore_r, ore_seed);
    s.started = true; s.in_round = false; s.done = false; s.slot_seen.clear();
    s.segs.push_back(Segment());
    event_baseline(s);
    for (int t = 0; t < 2; t++) s.ti_start[t] = s.m.game.teams[t].ti_collected;
}

// Advance one game until its next unit needs a forward, the stretch ends
// (paused) or the game ends without restart (done).
static void advance(Slot& s, const Setup& S, int stretch, bool restart, bool train) {
    std::uniform_real_distribution<float> u01(0.f, 1.f);
    for (;;) {
        if (!s.in_round) {
            if (s.m.game.over) {
                s.segs.back().terminal = true;
                s.ended.push_back(end_stat(s.m.game));
                s.ended.back().kind = s.kind;
                s.ended.back().start = s.m.win_start;
                s.ended.back().ti_start[0] = s.ti_start[0]; s.ended.back().ti_start[1] = s.ti_start[1];
                if (!restart) { s.done = true; return; }
                start_game(s, S);
            }
            if (stretch > 0 && s.played >= stretch) { s.paused = true; return; }
            if (train) {                              // round start: the critic row of this team-round
                CPT(tc0);
                Segment& sg = s.segs.back();
                CriticRow cr;
                s.m.round_critic_packed(cr.pk);
                cr.sc = s.m.critic_scalars;
                cr.seg = int(s.segs.size()) - 1; cr.rnd = int(sg.rounds.size()); cr.boot = false;
                sg.rounds.push_back(RoundE());
                sg.rounds.back().gr = s.m.game.round; sg.rounds.back().uid = s.uid;
                {
                    const auto& T = s.m.game.teams;
                    s.phi_prev = float(T[0].ti_collected - T[1].ti_collected) / 1000.f;
                }
                // random states for the restarts (round 0 excluded; the next window must fit in 1000 rounds)
                if (s.snap_ok && S.K->snap_random_p > 0.f && s.m.game.round > s.m.win_start
                    && s.m.game.round % S.K->snap_every == 0 && s.m.game.round + S.K->game_rounds <= fe::MAX_TURNS
                    && u01(s.rng) < S.K->snap_random_p) {
                    Snap sn;
                    sn.m = std::make_shared<const Match>(s.m.snapshot());
                    sn.kind = 2; sn.bytes = sn.m->approx_bytes();
                    sn.label = "r" + std::to_string(s.m.game.round); sn.base = s.base_kind;
                    s.snap_new.push_back(std::move(sn));
                }
                // builder slots: the state when a builder first knows its slot (kind 3 + slot)
                if (g_slot_mode && s.snap_ok && g_slot_snap_p > 0.f && s.m.game.round + S.K->game_rounds <= fe::MAX_TURNS) {
                    if (s.slot_seen.size() < s.m.game.ents.size()) s.slot_seen.resize(s.m.game.ents.size(), 0);
                    for (auto& [u, mem] : s.m.memories) {
                        if (u >= int(s.m.game.ents.size()) || !s.m.game.ents[u].alive || s.m.game.ents[u].type != fe::BUILDER) continue;
                        if (mem.my_slot < 0 || s.slot_seen[u]) continue;
                        s.slot_seen[u] = 1;
                        if (u01(s.rng) >= g_slot_snap_p) continue;
                        Snap sn;
                        sn.m = std::make_shared<const Match>(s.m.snapshot());
                        sn.kind = 3 + mem.my_slot; sn.bytes = sn.m->approx_bytes();
                        sn.label = "s" + std::to_string(mem.my_slot) + "r" + std::to_string(s.m.game.round); sn.base = s.base_kind;
                        s.snap_new.push_back(std::move(sn));
                        break;                                  // one state a round is enough
                    }
                }
                if (u01(s.rng) < S.value_keep) { sg.rounds.back().keep = -2; cr.keep = true; }
                if (s.snap_ok && S.K->snap_swing > 0.f && s.m.game.round % S.K->snap_every == 0) {
                    // swing detection needs the state swing_lookback rounds before a swing
                    s.ring.push_back({{s.uid, s.m.game.round}, std::make_shared<const Match>(s.m.snapshot())});
                    const size_t keep_n = size_t(2 + (stretch + S.K->swing_lookback + S.K->swing_window + S.K->snap_every) / S.K->snap_every);
                    while (s.ring.size() > keep_n) s.ring.pop_front();
                }
                s.crit.push_back(std::move(cr));
                CPA(s, CP_CRITIC, tc0);
            }
            s.order = s.m.acting_units(); s.pos = 0; s.in_round = true;
        }
        Match& m = s.m;
        while (s.pos < s.order.size()) {
            const int a = s.order[s.pos];
            if (a >= int(m.game.ents.size()) || !m.game.ents[a].alive) { s.pos++; continue; }
            const int type = m.game.ents[a].type;
            if (type == fe::SPIKE || type == fe::SENTINEL) {                   // deterministic, as deployed
                CPT(ts0);
                const bool first = !m.memories.count(a);   // its first turn (no memory yet): fires once
                m.observe(a);                          // its memory + the team report bus, as every unit
                Candidate c;
                const bool fired = spike_action(m.game, a, c, first);
                if (fired && m.act(a, c) == fe::OK && s.log) s.log->push_back({m.game.round, m.game.ents[a].id, c});
                CPA(s, CP_SCRIPTED, ts0);
                if (!fired && type == fe::SPIKE && destruct_turn(m.game, a, first)) {
                    // nothing near: the turret network decides whether it self-destructs
                    s.oob += m.encode_compact(a, s.in_sp, s.in_sc);
                    if (s.pk) s.pk_n = pack_actor_row(s.in_sp, fe::ACTOR_SPATIAL, s.pk);
                    s.msg_only = false; s.gate = false;
                    s.sd = true; s.sd_then = -1;
                    s.need = true; s.ent = a; s.policy = P_GUNNER; s.net = s.net_of[m.game.ents[a].team]; s.dec_greedy = false;
                    return;
                }
                s.pos++; continue;
            }
            const int p = policy_of_type(type);
            if (p < 0) { s.pos++; continue; }
            CPT(t0);
            m.observe(a);                              // memory updates every turn, as deployed
            CPA(s, CP_OBSERVE, t0); CPT(t1);
            // encode first: the conveyor planner mask (path channel) is part of has_choice, as in the bot
            const long oob = m.encode_compact(a, s.in_sp, s.in_sc);
            {
                static const bool rh = std::getenv("ROW_HASH") != nullptr;
                if (rh) {
                    uint64_t h = s.row_hash ^ (uint64_t(a) << 32 | uint64_t(m.game.round));
                    const uint8_t* q = s.in_sp;
                    for (int i = 0; i + 8 <= fe::ACTOR_SPATIAL; i += 8) { uint64_t w; std::memcpy(&w, q + i, 8); h = (h ^ w) * 0x100000001B3ull; }
                    for (int i = fe::ACTOR_SPATIAL / 8 * 8; i < fe::ACTOR_SPATIAL; i++) h = (h ^ q[i]) * 0x100000001B3ull;
                    for (int i = 0; i < fe::ACTOR_SCALARS; i++) h = (h ^ uint64_t(uint16_t(s.in_sc[i]))) * 0x100000001B3ull;
                    s.row_hash = h;
                }
            }
            CPA(s, CP_ENCODE, t1); CPT(t2);
            plan4_from_obs(s.in_sp, s.plan4);
            targets_and_launchers(m.memories.at(a), s.tg, s.own_launchers);
            CPA(s, CP_TARGETS, t2); CPT(t3);
            const bool choice = has_choice(m.game, a, s.plan4, s.own_launchers, &s.tg);
            CPA(s, CP_CHOICE, t3);
            // only wait: no forward, unless it is the builder's intention turn
            s.msg_only = false;
            const bool sd = p == P_LAUNCHER && destruct_turn(m.game, a, false);   // a launcher's self-destruct turn
            if (!choice && !sd) {
                if (!needs_forward(m.game, a, false)) { s.pos++; continue; }
                s.msg_only = true;
            }
            s.oob += oob;
            CPT(t4);
            if (s.pk) s.pk_n = pack_actor_row(s.in_sp, fe::ACTOR_SPATIAL, s.pk);   // fused rollout: only the nonzero bytes cross PCIe
            CPA(s, CP_PACK, t4);
            s.need = true; s.ent = a; s.policy = p; s.net = s.net_of[m.game.ents[a].team];
            s.dec_greedy = false; s.bnet = s.net;
            if (g_slot_mode && p == P_BUILDER) {
                // spawn-order slots (the core's announcement on the team bus, ObsMemory::my_slot):
                // a builder without its slot yet waits; the learning slot's builders sample and
                // are recorded, the others play their own slot model greedily
                const int sl = m.memories.at(a).my_slot, tm = m.game.ents[a].team;
                if (sl < 0) { s.need = false; s.pos++; continue; }
                s.bnet = s.net = (s.net_of[tm] == 0 ? 2 : 2 + N_SLOTS) + sl;
                s.dec_greedy = sl != g_active_slot;
            }
            // sentinel gate: a builder that can build an aimed sentinel asks the gate
            // network (P_SENTINEL, on this builder's input) first; "no": a second
            // forward, the builder network, on the same input (play_decision)
            CPT(t5);
            s.gate = !s.msg_only && p == P_BUILDER && sentinel_gate(m.game, a, s.plan4, s.own_launchers, &s.tg, s.gate_build);
            CPA(s, CP_GATE, t5);
            if (s.gate) { s.policy = P_SENTINEL; s.net = s.net_of[m.game.ents[a].team]; }   // the gate: the base model
            s.sd = sd; s.sd_then = choice ? p : -1;
            if (sd) s.policy = P_GUNNER;
            return;
        }
        CPT(te0);
        m.game.end_round();
        CPA(s, CP_ENDROUND, te0);
        s.played++;
        s.in_round = false;
        if (train) {
            RoundE& re = s.segs.back().rounds.back();
            re.terminal = m.game.over;
            // a coin-flip finish is a draw in training: reward 0 for both teams
            if (m.game.over && m.game.win_condition != "coinflip") re.reward = float(m.terminal_reward(0));
            if (S.K->ti_shaping > 0.f) {                     // Ti reward: this round's (Ti collected by A - by B) / 1000, kept (no take-back)
                const auto& T = m.game.teams;
                const float phi = float(T[0].ti_collected - T[1].ti_collected) / 1000.f;
                re.reward += S.K->ti_shaping * (phi - s.phi_prev);
            }
            if (s.snap_ok && S.K->snap_event > 0.f && !m.game.over) check_events(s);
        }
    }
}

// Pinned host memory when the device is CUDA (fast, asynchronous uploads).
static torch::TensorOptions host_opts(torch::ScalarType t, bool cuda) { return torch::TensorOptions().dtype(t).pinned_memory(cuda); }

// Compact uploads: the critic's one-hot board as uint8, its scalars as int32;
// the float conversion happens on the device (Teacher::value_split). The rows
// are packed in parallel into pinned memory and uploaded asynchronously (the
// caller keeps the host tensors alive until the copy has run).
// The rows' packed entries concatenated (pinned), their offsets [n + 1], and
// the scalars; the board is expanded on the device (unpack_rows) or here (CPU).
static void critic_pack(const std::vector<const std::vector<uint32_t>*>& pks, const std::vector<const std::vector<int32_t>*>& scs,
                        bool cuda, torch::Tensor& hpk, torch::Tensor& hoff, torch::Tensor& hsc) {
    const long n = long(pks.size());
    hoff = torch::empty({n + 1}, host_opts(torch::kLong, cuda));
    long* off = hoff.data_ptr<long>();
    off[0] = 0;
    for (long i = 0; i < n; i++) off[i + 1] = off[i] + long(pks[i]->size());
    hpk = torch::empty({std::max(1L, off[n])}, host_opts(torch::kInt32, cuda));
    hsc = torch::empty({n, fe::CRITIC_SCALARS}, host_opts(torch::kInt32, cuda));
    uint32_t* a = reinterpret_cast<uint32_t*>(hpk.data_ptr<int32_t>()); int32_t* b = hsc.data_ptr<int32_t>();
    for (long i = 0; i < n; i++) {
        std::memcpy(a + off[i], pks[i]->data(), sizeof(uint32_t) * pks[i]->size());
        std::memcpy(b + i * fe::CRITIC_SCALARS, scs[i]->data(), sizeof(int32_t) * fe::CRITIC_SCALARS);
    }
}
static torch::Tensor critic_unpack(const torch::Tensor& pk, const torch::Tensor& off, long n, torch::Device dev) {
    auto out = torch::zeros({n, fe::CRITIC_SPATIAL}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
    if (dev.is_cuda()) {
        TORCH_CHECK(unpack_rows(pk, off, n, out), "critic_unpack: CUDA kernels not built");
        return out;
    }
    const uint32_t* e = reinterpret_cast<const uint32_t*>(pk.data_ptr<int32_t>()); const long* o = off.data_ptr<long>();
    uint8_t* d = out.data_ptr<uint8_t>();
    for (long i = 0; i < n; i++) for (long k = o[i]; k < o[i + 1]; k++) d[i * fe::CRITIC_SPATIAL + (e[k] >> 8)] = uint8_t(e[k] & 255u);
    return out;
}

static int sample_masked(const float* l, const std::vector<uint8_t>& mask, std::mt19937_64& rng, float& lp) {
    double mx = -1e30;
    for (size_t i = 0; i < mask.size(); i++) if (mask[i]) mx = std::max(mx, double(l[i]));
    std::vector<double> w(mask.size(), 0.0); double z = 0;
    for (size_t i = 0; i < mask.size(); i++) if (mask[i]) { w[i] = std::exp(double(l[i]) - mx); z += w[i]; }
    double u = std::uniform_real_distribution<double>(0.0, z)(rng), c = 0;
    int pick = -1;
    for (size_t i = 0; i < mask.size(); i++) if (mask[i]) { pick = int(i); c += w[i]; if (u <= c) break; }
    lp = masked_logp(l, mask, pick);
    return pick;
}

// Play the forward's result for the waiting unit. A recorded decision's input
// is copied to the sample store afterwards (store_recorded).
static void play_decision(Slot& s, const Setup& S, bool train) {
    Match& m = s.m;
    const int a = s.ent;
    const bool gate = s.gate;
    auto chooser = [&](int, const float* l, const std::vector<uint8_t>& mk, float& lp) {
        const bool g = s.greedy || (s.dec_greedy && s.policy == P_BUILDER);
        return g ? argmax_choice(l, mk, lp) : sample_masked(l, mk, s.rng, lp);
    };
    CPT(td0);
    // decide_turn: the builder's intention too on its intention turns (recorded with
    // this decision; a sentinel placed by the gate skips it)
    Decision d = s.sd ? decide_destruct(s.lg, chooser)
               : gate ? decide_gate(s.lg + head_offset(P_SENTINEL, HS_MODE), chooser, s.gate_build)
                      : decide_turn(m.game, a, s.lg, chooser, s.plan4, s.own_launchers, &s.tg, &m.memories.at(a), s.msg_only);
    CPA(s, CP_DECIDE, td0); CPT(ta0);
    for (auto& c : d.actions) {
        const int k = int(c.kind);
        s.tried[k]++;
        if (m.act(a, c) != fe::OK) { s.refused[k]++; continue; }
        if (s.log) s.log->push_back({m.game.round, m.game.ents[a].id, c});
    }
    CPA(s, CP_ACT, ta0); CPT(tr0);
    s.decisions++;
    s.recorded = false;
    // only heads with a real choice (2+ legal options) are recorded: a single
    // legal option has log-prob 0 and entropy 0 whatever the weights, so it
    // gives no gradient and would only dilute the loss and the logs. A
    // decision with no such head is not recorded.
    int real = 0;
    for (auto& hr : d.records) { int n = 0; for (uint8_t v : hr.mask) n += v != 0; real += n >= 2; }
    const bool rec = train && s.record && !(s.dec_greedy && s.policy == P_BUILDER) && real > 0 && std::uniform_real_distribution<float>(0.f, 1.f)(s.rng) < S.record_p;
    if (rec && s.pk && s.store_row < 0) s.store_skipped++;   // fused rollout, store full: played, not recorded
    else if (rec) {
        Sample smp;
        smp.policy = s.policy; smp.team = m.game.ents[a].team; smp.utype = int8_t(m.game.ents[a].type);
        smp.seg = int(s.segs.size()) - 1; smp.rnd = int(s.segs.back().rounds.size()) - 1;
        for (auto& hr : d.records) {
            int n = 0; for (uint8_t v : hr.mask) n += v != 0;
            if (n >= 2) smp.recs.push_back({hr.head, hr.choice, std::move(hr.mask), hr.logp});
        }
        if (s.pk) smp.row = s.store_row;             // fused rollout: the kernel already wrote its input there
        s.samples.push_back(std::move(smp));
        s.recorded = s.pk == nullptr;                // else: copied to the store by the GPU thread (drain_records)
    }
    CPA(s, CP_RECORD, tr0);
    if (s.sd) {                                      // turret self-destruct decision
        s.sd = false;
        if (d.actions.empty() && s.sd_then >= 0) { s.policy = s.sd_then; return; }   // kept: its own network next, same input
        s.need = false; s.pos++;
        return;
    }
    if (gate && d.actions.empty()) {                 // gate said no: the builder network decides, same input
        s.gate = false; s.policy = P_BUILDER; s.net = s.bnet;
        return;                                      // still waiting (need stays true)
    }
    s.gate = false;
    s.need = false; s.pos++;
}

// ===========================================================================
// ROLLOUT I/O
// ===========================================================================
// Every step of a rollout: each waiting game writes its unit's compact input
// straight into its row of a pinned stage (in the parallel advance), the
// stage goes up in ONE copy, each (net, policy) group gathers its rows on the
// device, runs its forward and scatters its logits into one device logits
// table, which comes back in ONE copy. Recorded decisions' inputs are then
// copied device-to-device into the sample store, which PPO trains from: the
// rollout's inputs never go back through host memory.
static int max_logits() { int m = 0; for (int p = 0; p < NUM_POLICIES; p++) m = std::max(m, policy_logit_count(p)); return m; }

struct RollIO {
    long cap = 0;
    torch::Tensor h_sp, h_sc, d_sp, d_sc;          // [cap, ACTOR_SPATIAL] uint8, [cap, ACTOR_SCALARS] int16
    torch::Tensor h_lg, d_lg;                      // [cap, max_logits()] float
    torch::Tensor h_idx;                           // pinned int64 scratch for index uploads
    long idx_cap = 0;
    void ensure(long G, torch::Device dev) {
        const bool cuda = dev.is_cuda();
        if (G > cap) {
            cap = G;
            h_sp = torch::zeros({G, fe::ACTOR_SPATIAL}, host_opts(torch::kUInt8, cuda));
            h_sc = torch::zeros({G, fe::ACTOR_SCALARS}, host_opts(torch::kInt16, cuda));
            h_lg = torch::zeros({G, max_logits()}, host_opts(torch::kFloat32, cuda));
            if (cuda) {
                auto o = torch::TensorOptions().device(dev);
                d_sp = torch::zeros({G, fe::ACTOR_SPATIAL}, o.dtype(torch::kUInt8));
                d_sc = torch::zeros({G, fe::ACTOR_SCALARS}, o.dtype(torch::kInt16));
                d_lg = torch::zeros({G, max_logits()}, o.dtype(torch::kFloat32));
            } else { d_sp = h_sp; d_sc = h_sc; d_lg = h_lg; }
        }
        // one region per (net, policy) group + one for the recorded rows (x2: slots and store rows)
        const long need = (2 * NUM_POLICIES + 2) * G;
        if (need > idx_cap) { idx_cap = need; h_idx = torch::zeros({need}, host_opts(torch::kLong, cuda)); }
    }
    // upload v (int64) through the pinned scratch at offset `off` (asynchronous on CUDA)
    torch::Tensor upload_idx(const std::vector<long>& v, long off, torch::Device dev) {
        long* p = h_idx.data_ptr<long>() + off;
        std::memcpy(p, v.data(), sizeof(long) * v.size());
        auto t = h_idx.narrow(0, off, long(v.size()));
        return dev.is_cuda() ? t.to(dev, /*non_blocking=*/true) : t.clone();
    }
};
static RollIO g_io;
#ifdef FLORENT_CUDA_GRAPHS
static std::vector<c10::cuda::CUDAStream> g_group_streams;   // one per (net, policy) group of a step
#endif

// Decision inputs kept for PPO, on the device, reused across iterations.
// Memory: sized before each rollout (prepare: the previous rollout's count +
// 10%, or an estimate), with the old buffer released first, so a full store is
// never copied into a bigger one in the middle of a rollout. If it must still
// grow and the device is out of memory (or past STORE_GB), the store stays
// full: further decisions of that rollout are played but not recorded.
constexpr long SP_STRIDE = (fe::ACTOR_SPATIAL + 15) / 16 * 16;               // bytes per stage / store row
constexpr long SC_STRIDE = (fe::ACTOR_SCALARS * 2 + 15) / 16 * 16;
struct SampleStore {
    torch::Tensor sp, sc;              // [cap, ACTOR_SPATIAL] uint8 / [cap, ACTOR_SCALARS] int16 views of the padded rows
    torch::Tensor sp_pad, sc_pad;      // [cap, SP_STRIDE] / [cap, SC_STRIDE / 2]: 16-byte rows (the fused rollout writes them)
    long n = 0, cap = 0, limit = -1;   // limit: max rows (STORE_GB), -1 none
    bool full = false;
    long skipped = 0;
    static constexpr long ROW = fe::ACTOR_SPATIAL + 2 * fe::ACTOR_SCALARS;
    bool alloc(long nc, torch::Device dev, bool keep) {
        if (limit >= 0) nc = std::min(nc, limit);
        if (nc <= cap) return false;
        auto o = torch::TensorOptions().device(dev);
        try {
            if (!keep) { sp = torch::Tensor(); sc = torch::Tensor(); sp_pad = torch::Tensor(); sc_pad = torch::Tensor(); cap = 0;
#ifdef FLORENT_CUDA_GRAPHS
                if (dev.is_cuda()) c10::cuda::CUDACachingAllocator::emptyCache();
#endif
            }
            auto psp = torch::empty({nc, SP_STRIDE}, o.dtype(torch::kUInt8));
            auto psc = torch::empty({nc, SC_STRIDE / 2}, o.dtype(torch::kInt16));
            auto nsp = psp.narrow(1, 0, fe::ACTOR_SPATIAL), nsc = psc.narrow(1, 0, fe::ACTOR_SCALARS);
            if (keep && n > 0) { nsp.narrow(0, 0, n).copy_(sp.narrow(0, 0, n)); nsc.narrow(0, 0, n).copy_(sc.narrow(0, 0, n)); }
            sp = nsp; sc = nsc; sp_pad = psp; sc_pad = psc; cap = nc;
            return true;
        } catch (const c10::Error&) {
            return false;                  // out of memory: keep what we have
        }
    }
    // before a rollout: empty, sized for `expect` rows
    void prepare(long expect, torch::Device dev) {
        n = 0; full = false; skipped = 0;
        if (expect > cap) alloc(expect, dev, /*keep=*/false);
    }
    // room for `need` rows? (grows if it can; else the store is full)
    bool reserve(long need, torch::Device dev) {
        if (need <= cap) return true;
        if (full) return false;
        if (!alloc(std::max(need, cap + cap / 4 + 4096), dev, /*keep=*/true)) { full = true; return need <= cap; }
        return true;
    }
};
static SampleStore g_store;
static long g_store_last = 0;          // rows the previous rollout wanted (recorded + skipped)

// ===========================================================================
// ROLLOUT FORWARD, with CUDA graphs
// ===========================================================================
// A rollout runs thousands of small forwards (one per policy per step), so on
// a GPU the time goes to launching kernels, not to computing. A CUDA graph
// records one forward's kernels once and replays them with a single launch.
// One graph per (net, policy, batch bucket): the batch is padded up to a
// power of two (>= 8); the padded rows' outputs are ignored. The weights are
// updated in place (optimizer, copy_model), so a graph stays valid all run.
// Each new graph is checked once against the plain forward; a mismatch turns
// graphs off (CUDA_GRAPHS=0 turns them off from the start).
struct FwdGraphs {
    bool enabled = false;
#ifdef FLORENT_CUDA_GRAPHS
    struct Entry { std::unique_ptr<at::cuda::CUDAGraph> g; torch::Tensor sp, sc, out; };
    std::map<std::tuple<const void*, int, long>, Entry> m;
#endif
};
static FwdGraphs g_graphs;

// Forward of policy p on rows `idx` (device int64, n rows) of the device
// inputs sp / sc. Returns the device logits [n, L] (valid until the next
// forward of the same graph).
static torch::Tensor policy_forward(Teacher& net, int p, const torch::Tensor& sp, const torch::Tensor& sc,
                                    const torch::Tensor& idx, long n, torch::Device dev) {
#ifdef FLORENT_CUDA_GRAPHS
    if (g_graphs.enabled && dev.is_cuda()) {
        long B = 8; while (B < n) B *= 2;
        const auto key = std::make_tuple((const void*)net.get(), p, B);
        auto it = g_graphs.m.find(key);
        if (it == g_graphs.m.end()) {
            FwdGraphs::Entry e;
            auto opt = torch::TensorOptions().device(dev);
            e.sp = torch::zeros({B, fe::ACTOR_SPATIAL}, opt.dtype(torch::kUInt8));
            e.sc = torch::zeros({B, fe::ACTOR_SCALARS}, opt.dtype(torch::kInt16));
            {
                auto st = c10::cuda::getStreamFromPool();
                c10::cuda::getCurrentCUDAStream().synchronize();
                c10::cuda::CUDAStreamGuard guard(st);
                for (int w = 0; w < 3; w++) net->logits_split(p, e.sp, e.sc);     // warm-up before capture
                st.synchronize();
                e.g = std::make_unique<at::cuda::CUDAGraph>();
                e.g->capture_begin();
                e.out = net->logits_split(p, e.sp, e.sc);
                e.g->capture_end();
                st.synchronize();
            }
            // check the graph against the plain forward on this batch
            auto xs = sp.index_select(0, idx), xc = sc.index_select(0, idx);
            e.sp.narrow(0, 0, n).copy_(xs); e.sc.narrow(0, 0, n).copy_(xc);
            e.g->replay();
            auto ref = net->logits_split(p, xs, xc);
            const double diff = (e.out.narrow(0, 0, n) - ref).abs().max().item<double>();
            std::cout << "  cuda graph  captured: policy " << p << " batch " << B << ", check max diff " << diff << std::endl;
            if (!(diff < 1e-3)) {
                std::cout << "  cuda graph  mismatch: graphs off for the rest of the run" << std::endl;
                g_graphs.enabled = false;
                return ref;
            }
            it = g_graphs.m.emplace(key, std::move(e)).first;
            return it->second.out.narrow(0, 0, n);
        }
        FwdGraphs::Entry& e = it->second;
        net->inference_flat(p);                          // weights changed since the capture: refresh in place
        auto osp = e.sp.narrow(0, 0, n), osc = e.sc.narrow(0, 0, n);
        torch::index_select_out(osp, sp, 0, idx);
        torch::index_select_out(osc, sc, 0, idx);
        e.g->replay();
        return e.out.narrow(0, 0, n);
    }
#endif
    return net->logits_split(p, sp.index_select(0, idx), sc.index_select(0, idx));
}

struct PlayStats {
    long steps = 0; double t_encode = 0, t_forward = 0, t_act = 0, t_critic = 0; long critic_rows = 0;
    // async rollout: wall time, worker busy thread-seconds, workers, GPU batches and rows
    bool async = false; double t_wall = 0, t_busy = 0; int workers = 0; long batches = 0, rows = 0;
};

// Kept value rows (for the value loss): the row of the device critic store
// and the return.
struct ValueRow { long row = -1; float ret = 0; int slot, seg, rnd; };
struct CriticStore {
    std::vector<torch::Tensor> sp_parts, sc_parts;   // kept rows, flush by flush
    torch::Tensor sp, sc;                            // concatenated at the end of the rollout
    long n = 0;
};

// Critic inference runs on its own CUDA stream, overlapped with the rollout:
// queued rows are evaluated in batches as soon as CRITIC_FLUSH of them are
// waiting (the weights do not change during a rollout); the values are read
// back once at the end.
struct CriticPending {
    torch::Tensor hsp, hoff, hsc, v, keep_h;         // pinned inputs (packed board entries, offsets, scalars; alive until uploaded), device values
    std::vector<std::pair<int, CriticRow>> rows;     // (slot, row metadata; inputs already freed)
};
struct CriticRun {
    std::vector<CriticPending> pend;
#ifdef FLORENT_CUDA_GRAPHS
    std::optional<c10::cuda::CUDAStream> stream;
#endif
};
static int CRITIC_FLUSH = 2000;

// Launch the critic on every queued row (asynchronously on CUDA); rows marked
// to keep are also copied into the critic store.
// The rows' slots are not touched (the async rollout's workers own them): a
// kept row's index in the critic store travels in the row (keep_idx) and is
// written back by finish_critic.
static void launch_critic(std::vector<std::pair<int, CriticRow>>& rows, Teacher& net, torch::Device dev, CriticStore& cs, CriticRun& run, PlayStats& st) {
    auto c0 = std::chrono::steady_clock::now();
    std::vector<std::pair<int, CriticRow*>> all;
    for (auto& [i, cr] : rows) all.push_back({i, &cr});
    const bool cuda = dev.is_cuda();
#ifdef FLORENT_CUDA_GRAPHS
    std::optional<c10::cuda::CUDAStreamGuard> sg;
    if (cuda) {
        if (!run.stream) run.stream = c10::cuda::getStreamFromPool();
        at::cuda::CUDAEvent ready;                      // the critic stream starts after the main stream's work
        ready.record(c10::cuda::getCurrentCUDAStream());
        ready.block(*run.stream);
        sg.emplace(*run.stream);
    }
#endif
    for (size_t lo = 0; lo < all.size(); lo += CRITIC_BATCH) {
        const size_t hi = std::min(all.size(), lo + CRITIC_BATCH);
        std::vector<const std::vector<uint32_t>*> pks; std::vector<const std::vector<int32_t>*> scs;
        for (size_t k = lo; k < hi; k++) { pks.push_back(&all[k].second->pk); scs.push_back(&all[k].second->sc); }
        CriticPending pd;
        critic_pack(pks, scs, cuda, pd.hsp, pd.hoff, pd.hsc);
        auto tpk = cuda ? pd.hsp.to(dev, true) : pd.hsp, toff = cuda ? pd.hoff.to(dev, true) : pd.hoff;
        auto tsp = critic_unpack(tpk, toff, long(hi - lo), dev);
        auto tsc = cuda ? pd.hsc.to(dev, true) : pd.hsc;
        {
            c10::InferenceMode im;
            pd.v = net->value_split(tsp, tsc);
        }
        std::vector<long> keep;
        for (size_t k = lo; k < hi; k++) {
            CriticRow& cr = *all[k].second;
            if (!cr.boot && cr.keep) {
                cr.keep_idx = cs.n + long(keep.size());
                keep.push_back(long(k - lo));
            }
        }
        if (!keep.empty()) {
            c10::InferenceMode off(false);           // normal tensors: PPO trains on them later
            torch::NoGradGuard ng;
            // pinned + asynchronous: a pageable upload would wait for this batch's forward
            auto kh = torch::empty({long(keep.size())}, host_opts(torch::kLong, cuda));
            std::memcpy(kh.data_ptr<long>(), keep.data(), sizeof(long) * keep.size());
            auto ki = cuda ? kh.to(dev, /*non_blocking=*/true) : kh;
            pd.keep_h = kh;
            cs.sp_parts.push_back(tsp.index_select(0, ki));
            cs.sc_parts.push_back(tsc.index_select(0, ki));
            cs.n += long(keep.size());
        }
        for (size_t k = lo; k < hi; k++) {
            CriticRow& cr = *all[k].second;
            std::vector<uint32_t>().swap(cr.pk); std::vector<int32_t>().swap(cr.sc);
            pd.rows.push_back({all[k].first, std::move(cr)});
        }
        st.critic_rows += long(hi - lo);
        run.pend.push_back(std::move(pd));
    }
    rows.clear();
    st.t_critic += std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();
}

static std::vector<std::pair<int, CriticRow>> take_critic_rows(std::vector<Slot>& slots) {
    std::vector<std::pair<int, CriticRow>> rows;
    for (int i = 0; i < int(slots.size()); i++) { for (auto& cr : slots[i].crit) rows.push_back({i, std::move(cr)}); slots[i].crit.clear(); }
    return rows;
}

// Wait for every launched critic batch and write its values back.
static void finish_critic(std::vector<Slot>& slots, std::vector<ValueRow>& kept, CriticStore& cs, CriticRun& run, PlayStats& st) {
    auto c0 = std::chrono::steady_clock::now();
#ifdef FLORENT_CUDA_GRAPHS
    if (run.stream) run.stream->synchronize();               // every batch's values are computed
#endif
    for (auto& pd : run.pend) {
        auto v = pd.v.to(torch::kCPU).contiguous();
        const float* vp = v.data_ptr<float>();
        for (size_t k = 0; k < pd.rows.size(); k++) {
            const CriticRow& cr = pd.rows[k].second;
            Slot& s = slots[pd.rows[k].first];
            if (cr.boot) { s.segs[cr.seg].boot = vp[k]; continue; }
            RoundE& re = s.segs[cr.seg].rounds[cr.rnd];
            re.value = vp[k];
            if (cr.keep_idx >= 0) re.keep = int(cr.keep_idx);
            if (re.keep >= 0) kept.push_back({long(re.keep), 0.f, pd.rows[k].first, cr.seg, cr.rnd});
        }
    }
    run.pend.clear();
    if (!cs.sp_parts.empty()) {
        c10::InferenceMode off(false);
        torch::NoGradGuard ng;
        cs.sp = cs.sp_parts.size() == 1 ? cs.sp_parts[0] : torch::cat(cs.sp_parts, 0);
        cs.sc = cs.sc_parts.size() == 1 ? cs.sc_parts[0] : torch::cat(cs.sc_parts, 0);
        cs.sp_parts.clear(); cs.sc_parts.clear();
    }
    // kept rows in critic-store order
    std::sort(kept.begin(), kept.end(), [](const ValueRow& a, const ValueRow& b) { return a.row < b.row; });
    st.t_critic += std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();
}

static PlayStats play_async(std::vector<Slot>& slots, const Setup& S, const std::vector<Teacher*>& nets, torch::Device dev,
                            int stretch, bool restart, bool train, std::vector<ValueRow>* kept, CriticStore* cstore);
static bool async_ok(torch::Device dev);

// Run all slots until each is paused or done. nets[k] plays net index k.
static PlayStats play(std::vector<Slot>& slots, const Setup& S, const std::vector<Teacher*>& nets, torch::Device dev,
                      int stretch, bool restart, bool train, std::vector<ValueRow>* kept, CriticStore* cstore) {
    if (async_ok(dev)) return play_async(slots, S, nets, dev, stretch, restart, train, kept, cstore);
    using clk = std::chrono::steady_clock;
    auto secs = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double>(b - a).count(); };
    PlayStats st;
    const int G = int(slots.size());
    const bool cuda = dev.is_cuda();
    g_io.ensure(G, dev);
    const long LW = g_io.h_lg.size(1);
    for (int i = 0; i < G; i++) {
        Slot& s = slots[i];
        s.paused = false; s.played = 0;
        s.in_sp = g_io.h_sp.data_ptr<uint8_t>() + long(i) * fe::ACTOR_SPATIAL;
        s.in_sc = g_io.h_sc.data_ptr<int16_t>() + long(i) * fe::ACTOR_SCALARS;
        s.lg = g_io.h_lg.data_ptr<float>() + long(i) * LW;
    }
    const bool store = train && kept;
    if (store) {
        // the previous rollout's count + 10%, or ~16 recorded decisions per game-round
        const long expect = g_store_last > 0 ? g_store_last + g_store_last / 10
                                             : long(double(G) * std::max(1, stretch) * 16 * S.record_p);
        g_store.prepare(expect, dev);
    }
    CriticRun crun;
    c10::InferenceMode im;
    for (;;) {
        auto t0 = clk::now();
        #pragma omp parallel for schedule(static, 1)
        for (int i = 0; i < G; i++) {
            Slot& s = slots[i];
            if (!s.need && !s.done && !s.paused) advance(s, S, stretch, restart, train);
        }
        auto t1 = clk::now();
        st.t_encode += secs(t0, t1);
        // one upload of every waiting input, then one forward per (net, policy)
        int hi_row = -1;
        for (int i = 0; i < G; i++) if (slots[i].need) hi_row = i;
        if (hi_row < 0) break;
        if (cuda) {
            g_io.d_sp.narrow(0, 0, hi_row + 1).copy_(g_io.h_sp.narrow(0, 0, hi_row + 1), true);
            g_io.d_sc.narrow(0, 0, hi_row + 1).copy_(g_io.h_sc.narrow(0, 0, hi_row + 1), true);
        }
        long region = 0;
#ifdef FLORENT_CUDA_GRAPHS
        // each (net, policy) group on its own stream: the groups' forwards overlap
        std::optional<at::cuda::CUDAEvent> up;
        if (cuda) { up.emplace(); up->record(c10::cuda::getCurrentCUDAStream()); }
        std::vector<at::cuda::CUDAEvent> done;
        done.reserve(nets.size() * NUM_POLICIES);
#endif
        for (int k = 0; k < int(nets.size()); k++)
            for (int p = 0; p < NUM_POLICIES; p++) {
                std::vector<long> idx;
                for (int i = 0; i < G; i++) if (slots[i].need && slots[i].net == k && slots[i].policy == p) idx.push_back(i);
                if (idx.empty()) continue;
                const long n = long(idx.size());
#ifdef FLORENT_CUDA_GRAPHS
                std::optional<c10::cuda::CUDAStreamGuard> sg;
                if (cuda) {
                    if (g_group_streams.size() < size_t(region + 1)) g_group_streams.push_back(c10::cuda::getStreamFromPool(true));
                    sg.emplace(g_group_streams[region]);
                    up->block(g_group_streams[region]);
                }
#endif
                auto d_idx = g_io.upload_idx(idx, region * G, dev);
                region++;
                auto l = policy_forward(*nets[k], p, g_io.d_sp, g_io.d_sc, d_idx, n, dev);
                g_io.d_lg.narrow(1, 0, l.size(1)).index_copy_(0, d_idx, l);
#ifdef FLORENT_CUDA_GRAPHS
                if (cuda) { done.emplace_back(); done.back().record(c10::cuda::getCurrentCUDAStream()); }
#endif
                st.steps++;
            }
#ifdef FLORENT_CUDA_GRAPHS
        for (auto& e : done) e.block(c10::cuda::getCurrentCUDAStream());
#endif
        if (cuda) g_io.h_lg.copy_(g_io.d_lg);                // one read-back (waits for the forwards)
        auto t2 = clk::now();
        st.t_forward += secs(t1, t2);
        #pragma omp parallel for schedule(static, 1)
        for (int i = 0; i < G; i++) if (slots[i].need) play_decision(slots[i], S, train);
        if (store) {                                          // recorded inputs -> sample store, on the device
            std::vector<long> from, to;
            for (int i = 0; i < G; i++)
                if (slots[i].recorded) { slots[i].recorded = false; slots[i].samples.back().row = g_store.n + long(from.size()); from.push_back(i); }
            if (!from.empty() && !g_store.reserve(g_store.n + long(from.size()), dev)) {
                // store full: these decisions stay played but are not recorded
                for (int i : from) slots[i].samples.pop_back();
                g_store.skipped += long(from.size());
                from.clear();
            }
            if (!from.empty()) {
                for (size_t j = 0; j < from.size(); j++) to.push_back(g_store.n + long(j));
                auto df = g_io.upload_idx(from, 2 * NUM_POLICIES * G, dev), dt = g_io.upload_idx(to, (2 * NUM_POLICIES + 1) * G, dev);
                g_store.sp.index_copy_(0, dt, g_io.d_sp.index_select(0, df));
                g_store.sc.index_copy_(0, dt, g_io.d_sc.index_select(0, df));
                g_store.n += long(from.size());
            }
        }
        st.t_act += secs(t2, clk::now());
        if (train && kept) {
            size_t q = 0; for (auto& s : slots) q += s.crit.size();
            if (q >= size_t(CRITIC_FLUSH)) { auto rows = take_critic_rows(slots); launch_critic(rows, *nets[0], dev, *cstore, crun, st); }
        }
    }
    if (train && kept) {
        // bootstrap rows for the segments cut by the stretch
        for (int i = 0; i < G; i++) {
            Slot& s = slots[i];
            if (s.done || s.segs.empty() || s.segs.back().terminal || s.segs.back().rounds.empty()) continue;
            CriticRow cr; s.m.round_critic_packed(cr.pk); cr.sc = s.m.critic_scalars;
            cr.seg = int(s.segs.size()) - 1; cr.rnd = -1; cr.boot = true;
            s.crit.push_back(std::move(cr));
        }
        { auto rows = take_critic_rows(slots); launch_critic(rows, *nets[0], dev, *cstore, crun, st); }
        finish_critic(slots, *kept, *cstore, crun, st);
    }
    for (auto& sl : slots) { g_store.skipped += sl.store_skipped; sl.store_skipped = 0; }
    if (store) g_store_last = g_store.n + g_store.skipped;
    return st;
}


// ===========================================================================
// ASYNC ROLLOUT (CUDA)
// ===========================================================================
// The lockstep loop above makes every game wait for the slowest one at each
// step and leaves the CPU idle during the forwards. Here thread 0 drives the
// GPU and the other threads are workers, each owning the slots i with
// i % workers == its index. A worker plays and advances its slots on its own:
// a slot whose unit needs a forward writes its input to its row of a mapped
// (zero-copy) pinned stage and is handed to the GPU thread; meanwhile the
// worker moves on to its other slots. The GPU thread repeatedly takes every
// slot that is ready, gathers just those rows to the device (one copy kernel
// reading the mapped rows), runs one forward per (net, policy) group (CUDA
// graphs) and writes the logits straight into the slots' mapped host rows.
// Recorded decisions' inputs are copied device to device into the sample
// store at the GPU thread's next batch (before the row can change). Critic
// rows queue up and are evaluated in the background as before. Same decisions
// as the lockstep loop for the same logits; only the interleaving differs.
enum : int { ST_CPU = 0, ST_READY, ST_GPU, ST_LOGITS, ST_DONE, ST_WORK };   // ST_WORK: claimed by a worker

struct MappedBuf {                      // cudaHostAllocMapped: host pointer, usable on the device (UVA)
    void* p = nullptr; size_t bytes = 0;
    ~MappedBuf() {
#ifdef FLORENT_CUDA_GRAPHS
        if (p) cudaFreeHost(p);
#endif
    }
    bool ensure(size_t b) {
#ifdef FLORENT_CUDA_GRAPHS
        if (b <= bytes) return true;
        if (p) cudaFreeHost(p);
        p = nullptr; bytes = 0;
        if (cudaHostAlloc(&p, b, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) { p = nullptr; cudaGetLastError(); return false; }
        std::memset(p, 0, b);
        bytes = b;
        return true;
#else
        (void)b; return false;
#endif
    }
};
static long round16(long b) { return (b + 15) / 16 * 16; }
constexpr long PK_STRIDE = long(fe::ACTOR_SPATIAL) * 4;                        // packed row: up to one uint32 entry per byte
struct AsyncIO {
    long cap = 0, lw = 0, lw_bytes = 0;
    MappedBuf h_sp, h_sc, h_lg;                    // [cap] rows: inputs (workers write), logits (GPU writes)
    MappedBuf h_pk;                                // fused rollout: packed input rows (workers write)
    uint8_t* scratch = nullptr; long scratch_cap = 0;   // fused rollout: the workers' raw rows (private, not mapped)
    torch::Tensor d_sp, d_sc, d_lg;                // device copies, same row strides
    torch::Tensor sp_view, sc_view;                // [cap, ACTOR_SPATIAL] uint8 / [cap, ACTOR_SCALARS] int16 views of d_sp / d_sc
    torch::Tensor h_idx; long idx_cap = 0;          // pinned int64 scratch for index uploads
    bool ok = true;
    void ensure(long G, torch::Device dev) {
        if (G <= cap) return;
        cap = G;
        lw = max_logits(); lw_bytes = round16(lw * 4);
        ok = h_sp.ensure(size_t(G) * SP_STRIDE) && h_sc.ensure(size_t(G) * SC_STRIDE) && h_lg.ensure(size_t(G) * lw_bytes)
             && h_pk.ensure(size_t(G) * PK_STRIDE);
        std::free(scratch); scratch = static_cast<uint8_t*>(std::aligned_alloc(64, size_t(G) * SP_STRIDE)); scratch_cap = G;
        auto o = torch::TensorOptions().device(dev);
        d_sp = torch::zeros({G, SP_STRIDE}, o.dtype(torch::kUInt8));
        d_sc = torch::zeros({G, SC_STRIDE / 2}, o.dtype(torch::kInt16));
        d_lg = torch::zeros({G, lw_bytes / 4}, o.dtype(torch::kFloat32));
        sp_view = d_sp.narrow(1, 0, fe::ACTOR_SPATIAL);
        sc_view = d_sc.narrow(1, 0, fe::ACTOR_SCALARS);
        const long need = (2 * NUM_POLICIES + 6) * G;
        if (need > idx_cap) { idx_cap = need; h_idx = torch::zeros({need}, host_opts(torch::kLong, true)); }
    }
    uint8_t* sp_row(int i) { return static_cast<uint8_t*>(h_sp.p) + long(i) * SP_STRIDE; }
    uint8_t* scratch_row(int i) { return scratch + long(i) * SP_STRIDE; }
    uint32_t* pk_row(int i) { return reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(h_pk.p) + long(i) * PK_STRIDE); }
    int16_t* sc_row(int i) { return reinterpret_cast<int16_t*>(static_cast<uint8_t*>(h_sc.p) + long(i) * SC_STRIDE); }
    const float* lg_row(int i) { return reinterpret_cast<const float*>(static_cast<uint8_t*>(h_lg.p) + long(i) * lw_bytes); }
    torch::Tensor upload_idx(const std::vector<long>& v, long off, torch::Device dev) {
        long* p = h_idx.data_ptr<long>() + off;
        std::memcpy(p, v.data(), sizeof(long) * v.size());
        return h_idx.narrow(0, off, long(v.size())).to(dev, /*non_blocking=*/true);
    }
};
static AsyncIO g_aio;

static int g_rollout_threads = 0;       // set in main before any torch op
static bool async_ok(torch::Device dev) {
#ifdef FLORENT_CUDA_GRAPHS
    static const bool on = env_int("ASYNC_ROLLOUT", 1) != 0 && fused_trunk_built();
    return on && dev.is_cuda() && omp_get_max_threads() >= 2;
#else
    (void)dev; return false;
#endif
}

static inline long long now_ns() { return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
}

static PlayStats play_async(std::vector<Slot>& slots, const Setup& S, const std::vector<Teacher*>& nets, torch::Device dev,
                            int stretch, bool restart, bool train, std::vector<ValueRow>* kept, CriticStore* cstore) {
    using clk = std::chrono::steady_clock;
    auto secs = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double>(b - a).count(); };
    const auto t_start = clk::now();
    PlayStats st; st.async = true;
    const int G = int(slots.size());
    g_aio.ensure(G, dev);
    TORCH_CHECK(g_aio.ok, "async rollout: mapped pinned memory unavailable (set ASYNC_ROLLOUT=0)");
    // Fused rollout forward (trunk_kernels.cu rollout_kernel): ONE launch a
    // batch for every (net, policy); the workers send packed rows, the kernel
    // writes the logits straight into the slots' mapped rows. ROLLOUT_FUSED=0:
    // the per-group path below (gather, CUDA graph per group, scatter).
    static const bool fused_env = env_int("ROLLOUT_FUSED", 1) != 0;
    bool fused = fused_env;
    std::vector<int> job_checked;
    if (fused) {
        std::vector<RolloutJobPtrs> jobs;
        for (auto* n : nets) for (int p = 0; p < NUM_POLICIES; p++) jobs.push_back((*n)->rollout_job(p));
        std::vector<int> fidx, fclamp; std::vector<float> fmul;
        (*nets[0])->rollout_feature_map(fidx, fmul, fclamp);
        fused = rollout_setup(jobs, ACTOR_HIDDEN, fidx, fmul, fclamp, SCALAR_CLIP, fe::ACTOR_SCALARS);
        if (!fused) std::cout << "  rollout     fused forward unavailable: per-group path" << std::endl;
        job_checked.assign(jobs.size(), 0);
    }
    for (int i = 0; i < G; i++) {
        Slot& s = slots[i];
        s.paused = false; s.played = 0;
        if (fused && s.in_sp != g_aio.scratch_row(i) && s.need) std::memcpy(g_aio.scratch_row(i), s.in_sp, fe::ACTOR_SPATIAL);
        if (!fused && s.in_sp == g_aio.scratch_row(i) && s.need) std::memcpy(g_aio.sp_row(i), s.in_sp, fe::ACTOR_SPATIAL);
        s.in_sp = fused ? g_aio.scratch_row(i) : g_aio.sp_row(i);
        s.pk = fused ? g_aio.pk_row(i) : nullptr;
        if (fused && s.need) s.pk_n = pack_actor_row(s.in_sp, fe::ACTOR_SPATIAL, s.pk);   // a unit left waiting by the last stretch
        s.in_sc = g_aio.sc_row(i); s.lg = g_aio.lg_row(i);
    }
    const bool store = train && kept;
    if (store) {
        const long expect = g_store_last > 0 ? g_store_last + g_store_last / 10
                                             : long(double(G) * std::max(1, stretch) * 16 * S.record_p);
        g_store.prepare(expect, dev);
    }
    std::unique_ptr<std::atomic<int>[]> state(new std::atomic<int>[G]);
    std::unique_ptr<std::atomic<long>[]> pend_rec(new std::atomic<long>[G]);   // recorded sample index awaiting its store copy, -1 none
    static const bool prof = std::getenv("PROF_GPU") != nullptr;
    for (auto& sl : slots) sl.t_mark = now_ns();
    std::unique_ptr<std::atomic<int>[]> progress(new std::atomic<int>[G]);    // rounds each slot has played this stretch (scheduling)
    for (int i = 0; i < G; i++) progress[i].store(0);
    for (int i = 0; i < G; i++) {
        state[i].store(slots[i].need ? ST_READY : (slots[i].done ? ST_DONE : ST_CPU));
        pend_rec[i].store(-1);
    }
    // critic rows from the workers (once per game-round): a mutex queue
    std::mutex crit_mu;
    std::vector<std::pair<int, CriticRow>> crit_q;
    size_t crit_n = 0;                                   // rows in crit_q (read by the GPU thread without the lock: a hint)
    std::atomic<size_t> crit_hint{0};
    CriticRun crun;
    // store-row fixups, applied when every worker is done: (slot, sample, row); row -1: not stored (store full)
    struct Fix { int slot; long sample; long row; };
    std::vector<Fix> fixes;
    // the thread count seen at startup: libtorch lowers OpenMP's default (to the
    // physical cores) on its first CPU op, which would halve the workers
    const int T = g_rollout_threads > 0 ? g_rollout_threads : omp_get_max_threads(), NWK = T - 1;
    std::vector<double> busy(T, 0.0);
    std::atomic<int> workers_left{NWK};
    std::exception_ptr err;
    std::mutex err_mu;
    (void)crit_n;

    // Critic rows are uploaded and evaluated by their own thread (own CUDA stream,
    // see launch_critic), off the GPU thread that serves the actor batches.
    std::atomic<bool> crit_stop{false};
    std::thread crit_thr;
    const bool crit_async = train && kept && env_int("CRITIC_THREAD", 1) != 0;
    if (crit_async) {
        critic_forward_ctas(env_int("CRITIC_ROLLOUT_CTAS", 48));
        crit_thr = std::thread([&] {
            try {
                c10::InferenceMode im;
                for (;;) {
                    const bool stop = crit_stop.load(std::memory_order_acquire);
                    if (!stop && crit_hint.load(std::memory_order_relaxed) < size_t(CRITIC_FLUSH)) { std::this_thread::sleep_for(std::chrono::microseconds(200)); continue; }
                    std::vector<std::pair<int, CriticRow>> rows;
                    { std::lock_guard<std::mutex> lk(crit_mu); rows.swap(crit_q); crit_hint.store(0, std::memory_order_relaxed); }
                    if (!rows.empty()) launch_critic(rows, *nets[0], dev, *cstore, crun, st);
                    if (stop) break;
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!err) err = std::current_exception();
            }
        });
    }
    #pragma omp parallel num_threads(T)
    {
        const int tid = omp_get_thread_num();
        if (tid == 0) {
            // ---------------- GPU thread
            try {
                c10::InferenceMode im;
                const long LWB = g_aio.lw_bytes;
                std::vector<long> sel, from, to;
                std::vector<int> f_sel, f_job, f_cnt, f_dst;
                auto drain_records = [&] {
                    from.clear(); to.clear();
                    std::vector<std::pair<int, long>> got;
                    for (int i = 0; i < G; i++) {
                        const long r = pend_rec[i].exchange(-1, std::memory_order_acq_rel);
                        if (r >= 0) got.push_back({i, r});
                    }
                    if (got.empty()) return;
                    const long n = long(got.size());
                    if (!g_store.reserve(g_store.n + n, dev)) {
                        for (auto& [i, r] : got) fixes.push_back({i, r, -1});
                        g_store.skipped += n;
                        return;
                    }
                    for (long j = 0; j < n; j++) { from.push_back(got[j].first); to.push_back(g_store.n + j); fixes.push_back({got[j].first, got[j].second, g_store.n + j}); }
                    auto df = g_aio.upload_idx(from, 2 * NUM_POLICIES * G, dev), dt = g_aio.upload_idx(to, (2 * NUM_POLICIES + 1) * G, dev);
                    g_store.sp.index_copy_(0, dt, g_aio.sp_view.index_select(0, df));
                    g_store.sc.index_copy_(0, dt, g_aio.sc_view.index_select(0, df));
                    g_store.n += n;
                };
                auto flush_critic = [&](bool force) {
                    if (!(train && kept) || crit_async) return;     // the critic thread does it
                    if (!force && crit_hint.load(std::memory_order_relaxed) < size_t(CRITIC_FLUSH)) return;
                    std::vector<std::pair<int, CriticRow>> rows;
                    { std::lock_guard<std::mutex> lk(crit_mu); rows.swap(crit_q); crit_hint.store(0, std::memory_order_relaxed); }
                    if (!rows.empty()) launch_critic(rows, *nets[0], dev, *cstore, crun, st);
                };
                double tl = 0, ts = 0, tidle = 0; long nb = 0; auto tprev = clk::now(); std::vector<int> act_hist(11, 0);
                // ---- fused: up to ROLLOUT_INFLIGHT batches in flight, each one launch on its own stream.
                // Rows that become ready while batches run go out at once in the next batch
                // (a batch of ~20 rows uses ~20 of the SMs), instead of waiting for the GPU.
                // Recorded rows are copied to the sample store on the main stream, before
                // the next launch (whose stream waits for that copy) can rewrite them.
                if (fused) {
                    struct Flight { c10::cuda::CUDAStream s = c10::cuda::getStreamFromPool(true); cudaEvent_t ev = nullptr; std::vector<long> rows; bool busy = false; };
                    static std::vector<std::unique_ptr<Flight>> fl;
                    const int K = std::max(1, env_int("ROLLOUT_INFLIGHT", 4));
                    while (int(fl.size()) < K) { fl.emplace_back(new Flight()); cudaEventCreateWithFlags(&fl.back()->ev, cudaEventDisableTiming); }
                    int inflight = 0;
                    auto t_busy0 = clk::now();
                    for (;;) {
                        // finished batches: their logits are in the slots' mapped rows
                        for (int b = 0; b < K; b++) {
                            Flight& F = *fl[b];
                            if (!F.busy || cudaEventQuery(F.ev) != cudaSuccess) continue;
                            { const long long t = now_ns(); for (long i : F.rows) { if (prof) slots[i].w_gpu += (t - slots[i].t_mark) * 1e-9; slots[i].t_mark = t; } }
                            for (long i : F.rows) state[i].store(ST_LOGITS, std::memory_order_release);
                            F.busy = false;
                            if (--inflight == 0) st.t_forward += secs(t_busy0, clk::now());
                        }
                        int free_b = -1;
                        for (int b = 0; b < K && free_b < 0; b++) if (!fl[b]->busy) free_b = b;
                        sel.clear();
                        int done = 0;
                        for (int i = 0; i < G; i++) {
                            const int v = state[i].load(std::memory_order_acquire);
                            if (v == ST_READY && free_b >= 0) {
                                state[i].store(ST_GPU, std::memory_order_relaxed); sel.push_back(i);
                                if (prof) { const long long t = now_ns(); slots[i].w_pick += (t - slots[i].t_mark) * 1e-9; slots[i].t_mark = t; }
                            }
                            else if (v == ST_DONE) done++;
                        }
                        if (sel.empty()) {
                            if (inflight == 0 && done == G && workers_left.load(std::memory_order_acquire) == 0) break;
                            flush_critic(false);
                            cpu_relax();
                            continue;
                        }
                        const long n = long(sel.size());
                        f_sel.resize(n); f_job.resize(n); f_cnt.resize(n); f_dst.resize(n);
                        uint32_t groups = 0;
                        for (long k = 0; k < n; k++) {
                            const Slot& s = slots[sel[k]];
                            f_sel[k] = int(sel[k]); f_job[k] = s.net * NUM_POLICIES + s.policy; f_cnt[k] = s.pk_n;
                            groups |= 1u << f_job[k];
                        }
                        // each row's input goes straight to a fresh sample-store row (training), else to the slot's device row
                        bool to_store = store;
                        if (store) {
                            if (g_store.n + n > g_store.cap && !g_store.full) {
                                for (auto& f2 : fl) if (f2->busy) cudaEventSynchronize(f2->ev);   // nothing may write the old store while it is copied
                                g_store.reserve(g_store.n + n, dev);
                                c10::cuda::getCurrentCUDAStream().synchronize();
                            }
                            to_store = g_store.n + n <= g_store.cap;
                        }
                        for (long k = 0; k < n; k++) {
                            f_dst[k] = to_store ? int(g_store.n + k) : (store ? -1 : int(sel[k]));
                            slots[sel[k]].store_row = store ? f_dst[k] : -1;
                        }
                        if (to_store) g_store.n += n;
                        uint8_t* dsp = store ? (to_store ? static_cast<uint8_t*>(g_store.sp_pad.data_ptr()) : nullptr) : static_cast<uint8_t*>(g_aio.d_sp.data_ptr());
                        uint8_t* dsc = store ? (to_store ? static_cast<uint8_t*>(g_store.sc_pad.data_ptr()) : nullptr) : static_cast<uint8_t*>(g_aio.d_sc.data_ptr());
                        Flight& F = *fl[free_b];
                        const auto f0 = clk::now();
                        {
                            c10::cuda::CUDAStreamGuard g(F.s);
                            rollout_launch(f_sel.data(), f_job.data(), f_cnt.data(), f_dst.data(), n, g_aio.h_pk.p, PK_STRIDE, g_aio.h_sc.p, SC_STRIDE,
                                           dsp, SP_STRIDE, dsc, SC_STRIDE, static_cast<float*>(g_aio.h_lg.p), LWB / 4);
                        }
                        cudaEventRecord(F.ev, F.s.stream());
                        tl += secs(f0, clk::now()); nb++; act_hist[std::min(10, (G - done) * 10 / G)]++;
                        if (inflight++ == 0) t_busy0 = f0;
                        F.rows.assign(sel.begin(), sel.end()); F.busy = true;
                        st.batches++; st.rows += n; st.steps += __builtin_popcount(groups);
                        // once per rollout and job: the fused logits against the reference forward on the same rows
                        for (size_t jb = 0; jb < job_checked.size(); jb++) {
                            if (job_checked[jb] || !(groups >> jb & 1u)) continue;
                            job_checked[jb] = 1;
                            cudaEventSynchronize(F.ev);
                            std::vector<long> rows, at;
                            for (long k = 0; k < n; k++) if (f_job[k] == int(jb) && f_dst[k] >= 0) { rows.push_back(sel[k]); at.push_back(f_dst[k]); }
                            if (rows.empty()) { job_checked[jb] = 0; continue; }
                            const int k_net = int(jb) / NUM_POLICIES, p = int(jb) % NUM_POLICIES, L = policy_logit_count(p);
                            auto d_idx = g_aio.upload_idx(at, 0, dev);
                            const torch::Tensor& isp = store ? g_store.sp : g_aio.sp_view;
                            const torch::Tensor& isc = store ? g_store.sc : g_aio.sc_view;
                            auto ref = (*nets[k_net])->logits_split(p, isp.index_select(0, d_idx), isc.index_select(0, d_idx)).cpu();
                            double mx = 0, mag = 0;
                            for (size_t r = 0; r < rows.size(); r++)
                                for (int o = 0; o < L; o++) {
                                    const double a = slots[rows[r]].lg[o], b = ref[long(r)][o].item<float>();
                                    mx = std::max(mx, std::fabs(a - b)); mag = std::max(mag, std::fabs(b));
                                }
                            static int printed = 0;
                            if (printed < 2 * NUM_POLICIES) { printed++;
                                std::cout << "  fused fwd   check: net " << k_net << " policy " << p << " rows " << rows.size() << ", max diff " << mx << std::endl; }
                            TORCH_CHECK(mx <= 1e-3 * std::max(1.0, mag), "fused rollout forward: logits differ from the reference by ", mx,
                                        " (net ", k_net, " policy ", p, "); run with ROLLOUT_FUSED=0");
                        }
                        flush_critic(false);
                    }
                    if (getenv("PROF_GPU")) { std::cout << "gpu launch " << tl << " batches " << nb << " act_hist"; for (int h : act_hist) std::cout << " " << h; std::cout << std::endl; }
                }
                for (; !fused;) {
                    sel.clear();
                    int done = 0;
                    for (int i = 0; i < G; i++) {
                        const int v = state[i].load(std::memory_order_acquire);
                        if (v == ST_READY) { state[i].store(ST_GPU, std::memory_order_relaxed); sel.push_back(i); }
                        else if (v == ST_DONE) done++;
                    }
                    if (store) drain_records();          // before any of these rows is gathered again
                    if (sel.empty()) {
                        if (done == G && workers_left.load(std::memory_order_acquire) == 0) { if (getenv("PROF_GPU")) { std::cout << "gpu launch " << tl << " sync " << ts << " batches " << nb << " act_hist(time-weighted by batch)"; for (int h : act_hist) std::cout << " " << h; std::cout << std::endl; } break; }
                        flush_critic(false);
                        cpu_relax();
                        continue;
                    }
                    const auto f0 = clk::now();
                    const long n = long(sel.size());
                    auto d_sel = g_aio.upload_idx(sel, 0, dev);
                    // the ready rows: mapped host stage -> device rows (only these rows cross PCIe)
                    copy_rows(g_aio.h_sp.p, SP_STRIDE, d_sel, g_aio.d_sp.data_ptr(), SP_STRIDE, d_sel, SP_STRIDE);
                    copy_rows(g_aio.h_sc.p, SC_STRIDE, d_sel, g_aio.d_sc.data_ptr(), SC_STRIDE, d_sel, SC_STRIDE);
                    long region = 1;
                    std::optional<at::cuda::CUDAEvent> up; up.emplace(); up->record(c10::cuda::getCurrentCUDAStream());
                    std::vector<at::cuda::CUDAEvent> evs; evs.reserve(nets.size() * NUM_POLICIES);
                    for (int k = 0; k < int(nets.size()); k++)
                        for (int p = 0; p < NUM_POLICIES; p++) {
                            std::vector<long> idx;
                            for (long i : sel) if (slots[i].net == k && slots[i].policy == p) idx.push_back(i);
                            if (idx.empty()) continue;
                            std::optional<c10::cuda::CUDAStreamGuard> sg;
                            if (g_group_streams.size() < size_t(region)) g_group_streams.push_back(c10::cuda::getStreamFromPool(true));
                            sg.emplace(g_group_streams[region - 1]);
                            up->block(g_group_streams[region - 1]);
                            auto d_idx = g_aio.upload_idx(idx, region * G, dev);
                            region++;
                            auto l = policy_forward(*nets[k], p, g_aio.sp_view, g_aio.sc_view, d_idx, long(idx.size()), dev);
                            g_aio.d_lg.narrow(1, 0, l.size(1)).index_copy_(0, d_idx, l);
                            evs.emplace_back(); evs.back().record(c10::cuda::getCurrentCUDAStream());
                            st.steps++;
                        }
                    for (auto& e : evs) e.block(c10::cuda::getCurrentCUDAStream());
                    // logits -> the slots' mapped host rows, then wait
                    copy_rows(g_aio.d_lg.data_ptr(), LWB, d_sel, g_aio.h_lg.p, LWB, d_sel, LWB);
                    auto tq = clk::now(); tl += secs(f0, tq);
                    c10::cuda::getCurrentCUDAStream().synchronize();
                    ts += secs(tq, clk::now()); nb++; act_hist[std::min(10, (G - done) * 10 / G)]++;
                    for (long i : sel) state[i].store(ST_LOGITS, std::memory_order_release);
                    st.t_forward += secs(f0, clk::now());
                    st.batches++; st.rows += n;
                    flush_critic(false);
                }
                if (store) drain_records();
                flush_critic(true);
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!err) err = std::current_exception();
                for (int i = 0; i < G; i++) state[i].store(ST_DONE);   // let the workers finish
            }
        } else {
            // ---------------- worker tid - 1
            // Any worker plays any slot (claimed with a CAS), the slot whose game is
            // furthest behind first: the rollout lasts as long as its longest game,
            // so that game's next turn must not wait behind others. Ties: the
            // worker's own slots (i % workers == w), whose game state is in its cache.
            const int w = tid - 1;
            double my_busy = 0;
            // ROLLOUT_STEAL_US: another worker's slot is taken only once its logits have
            // waited that long (its owner is busy); -1: never
            static const long long steal_ns = 1000LL * env_int("ROLLOUT_STEAL_US", 150);
            try {
                for (;;) {
                    bool active = false;
                    int pick = -1, pick_v = 0; long best = LONG_MAX;
                    for (int i = 0; i < G; i++) {
                        const int v = state[i].load(std::memory_order_acquire);
                        if (v == ST_DONE) continue;
                        active = true;
                        if (v != ST_CPU && v != ST_LOGITS) continue;
                        const bool own = i % NWK == w;
                        if (!own && (steal_ns < 0 || v != ST_LOGITS || now_ns() - slots[i].t_mark < steal_ns)) continue;
                        const long key = 2L * progress[i].load(std::memory_order_relaxed) + (own ? 0 : 1);
                        if (key < best) { best = key; pick = i; pick_v = v; }
                    }
                    if (!active) break;
                    if (pick < 0) { cpu_relax(); continue; }
                    int expect = pick_v;
                    if (!state[pick].compare_exchange_strong(expect, ST_WORK, std::memory_order_acq_rel)) continue;
                    const int i = pick, v = pick_v;
                    const auto b0 = clk::now();
                    Slot& s = slots[i];
                    if (prof && v == ST_LOGITS) s.w_worker += (now_ns() - s.t_mark) * 1e-9;
                    if (v == ST_LOGITS) {
                        play_decision(s, S, train);
                        if (s.recorded) { s.recorded = false; pend_rec[i].store(long(s.samples.size()) - 1, std::memory_order_release); }
                        if (s.need) {                  // gate said no: the builder network, same input
                            { const double dt = secs(b0, clk::now()); my_busy += dt; s.cpu_s += dt; }
                            if (prof) s.t_mark = now_ns();
                            state[i].store(ST_READY, std::memory_order_release);
                            continue;
                        }
                    }
                    if (!s.done && !s.paused) advance(s, S, stretch, restart, train);
                    if (!s.crit.empty()) {
                        std::lock_guard<std::mutex> lk(crit_mu);
                        for (auto& cr : s.crit) crit_q.push_back({i, std::move(cr)});
                        crit_hint.store(crit_q.size(), std::memory_order_relaxed);
                        s.crit.clear();
                    }
                    progress[i].store(s.played, std::memory_order_relaxed);
                    { const double dt = secs(b0, clk::now()); my_busy += dt; s.cpu_s += dt; }
                    if (prof) s.t_mark = now_ns();
                    state[i].store(s.need ? ST_READY : ST_DONE, std::memory_order_release);
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!err) err = std::current_exception();
                for (int i = 0; i < G; i++) state[i].store(ST_DONE, std::memory_order_release);
            }
            busy[tid] = my_busy;
            workers_left.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
    if (crit_async) { crit_stop.store(true, std::memory_order_release); crit_thr.join(); critic_forward_ctas(0); }
    if (err) std::rethrow_exception(err);
    // recorded samples -> their store rows (or dropped: store full)
    {
        std::vector<std::vector<char>> drop(G);
        for (auto& f : fixes) {
            if (f.row >= 0) slots[f.slot].samples[f.sample].row = f.row;
            else { if (drop[f.slot].empty()) drop[f.slot].assign(slots[f.slot].samples.size(), 0); drop[f.slot][f.sample] = 1; }
        }
        for (int i = 0; i < G; i++) {
            if (drop[i].empty()) continue;
            std::vector<Sample> keep_s;
            for (size_t k = 0; k < slots[i].samples.size(); k++) if (!drop[i][k]) keep_s.push_back(std::move(slots[i].samples[k]));
            slots[i].samples.swap(keep_s);
        }
    }
    if (train && kept) {
        {
            c10::InferenceMode im;
            // bootstrap rows for the segments cut by the stretch
            std::vector<std::pair<int, CriticRow>> rows;
            for (int i = 0; i < G; i++) {
                Slot& s = slots[i];
                if (s.done || s.segs.empty() || s.segs.back().terminal || s.segs.back().rounds.empty()) continue;
                CriticRow cr; s.m.round_critic_packed(cr.pk); cr.sc = s.m.critic_scalars;
                cr.seg = int(s.segs.size()) - 1; cr.rnd = -1; cr.boot = true;
                rows.push_back({i, std::move(cr)});
            }
            launch_critic(rows, *nets[0], dev, *cstore, crun, st);
        }
        finish_critic(slots, *kept, *cstore, crun, st);
    }
    for (auto& sl : slots) { g_store.skipped += sl.store_skipped; sl.store_skipped = 0; }
    if (store) g_store_last = g_store.n + g_store.skipped;
#ifdef CPU_PROF
    {
        unsigned long long tot[CP_N] = {}, all = 0;
        for (auto& sl : slots) for (int k = 0; k < CP_N; k++) { tot[k] += sl.cp[k]; sl.cp[k] = 0; }
        for (int k = 0; k < CP_N; k++) all += tot[k];
        std::cout << "  cpu prof   (Gcycles, all slots)";
        for (int k = 0; k < CP_N; k++) std::cout << "  " << CP_NAMES[k] << " " << std::setprecision(2) << std::fixed << tot[k] / 1e9;
        std::cout << "  | total " << all / 1e9 << std::endl;
    }
#endif
#ifdef OBS_PROF
    fe::obs_prof_dump();
#endif
    for (int t = 1; t < T; t++) st.t_busy += busy[t];
    st.workers = NWK;
    if (getenv("PROF_GPU")) {
        int li = 0; for (int i = 0; i < G; i++) if (slots[i].decisions > slots[li].decisions) li = i;
        const Slot& L = slots[li];
        std::cout << "  longest     slot " << li << ": " << L.decisions << " decisions, wall " << std::setprecision(3) << secs(t_start, clk::now())
                  << " s = cpu " << L.cpu_s << " + wait for pick " << L.w_pick << " + gpu " << L.w_gpu << " + wait for a worker " << L.w_worker
                  << "   (per decision: cpu " << std::setprecision(1) << 1e6 * L.cpu_s / std::max(1L, L.decisions) << " us, gpu "
                  << 1e6 * L.w_gpu / std::max(1L, L.decisions) << " us)" << std::endl;
        for (auto& sl : slots) { sl.cpu_s = 0; sl.w_pick = sl.w_gpu = sl.w_worker = 0; }
        std::vector<long> d; for (auto& sl : slots) d.push_back(sl.decisions);
        std::sort(d.begin(), d.end());
        std::cout << "  chains      decisions per game: min " << d.front() << " median " << d[d.size() / 2] << " p90 " << d[d.size() * 9 / 10]
                  << " max " << d.back() << "   wall per decision of the longest game " << std::setprecision(1) << std::fixed
                  << 1e6 * secs(t_start, clk::now()) / std::max(1L, d.back()) << " us" << std::endl;
    }
    st.t_wall = secs(t_start, clk::now());
    return st;
}

static void copy_model(Teacher& from, Teacher& to) {
    torch::NoGradGuard ng;
    auto src = from->named_parameters(), dst = to->named_parameters();
    for (auto& kv : src) dst[kv.key()].copy_(kv.value());
    auto sb = from->named_buffers(), db = to->named_buffers();
    for (auto& kv : sb) db[kv.key()].copy_(kv.value());
}

// ===========================================================================
// MAIN
// ===========================================================================
int main(int argc, char** argv) {
    if (argc < 4) { std::cerr << "usage: neural_train ITERATIONS OUT.pt MAP [MAP...]\n"; return 2; }
    const int iterations = std::atoi(argv[1]);
    const std::string out = argv[2];
    Setup S;
    S.maps.assign(argv + 3, argv + argc);
    const int G = env_int("GAMES", 250), R = env_int("ROUNDS", 100);
    const int N_MINI = env_int("N_MINI", 10);      // minibatches per pass (reference pipeline: 15)
    // Full-batch learner: do not split PPO minibatches into MICRO chunks.
    MICRO = env_int("MICRO", 65536);  // default: no split (the fused trunk keeps no activations, so memory allows it)
    // STORE_GB: cap on the device sample store (GB); default: as much as fits
    if (const char* sg = std::getenv("STORE_GB")) g_store.limit = long(std::atof(sg) * 1e9 / double(SampleStore::ROW));
    CRITIC_BATCH = std::max(1, env_int("CRITIC_BATCH", 4000));
    S.value_keep = env_float("VALUE_KEEP", 1.0f);
    S.record_p = env_float("RECORD_P", 1.0f);
    const int start_iter = env_int("START_ITER", 0);
    if (std::getenv("THREADS")) { omp_set_num_threads(env_int("THREADS", 1)); torch::set_num_threads(env_int("THREADS", 1)); }
    const int T = omp_get_max_threads();
    g_rollout_threads = T;

    torch::Device dev(torch::kCPU);
    {
        const char* d = std::getenv("DEVICE");
        if ((!d || std::string(d) == "cuda") && torch::cuda::is_available()) dev = torch::Device(torch::kCUDA);
    }
    torch::manual_seed(7);
#ifdef FLORENT_CUDA_GRAPHS
    g_graphs.enabled = dev.is_cuda() && env_int("CUDA_GRAPHS", 1) != 0;
#endif

    const std::string KNOB_PATH = std::getenv("ENTROPY_FILE") ? std::getenv("ENTROPY_FILE") : "entropy_file";
    Knobs K;
    K.actor_lr = INITIAL_LR;
    K.critic_lr = INITIAL_LR; K.epochs = 1;
    for (auto& e : K.head_entropy) e = 0.008f;
    if (!read_entropy_file(KNOB_PATH, K)) std::cout << "train: no " << KNOB_PATH << ", defaults" << std::endl;
    S.K = &K;

    const fs::path run_dir = fs::path(out).parent_path().empty() ? fs::path(".") : fs::path(out).parent_path();
    Teacher net, frozen;
    if (const char* init = std::getenv("INIT")) { torch::load(net, init, torch::Device(torch::kCPU)); std::cout << "train: loaded " << init << std::endl; }
    if (std::getenv("RESET_TURRET") && std::atoi(std::getenv("RESET_TURRET")) != 0) {
        // the turret self-destruct network (P_GUNNER) back to fresh weights; nothing else uses it
        Teacher fresh;
        torch::NoGradGuard ng;
        auto dst = net->actors[P_GUNNER]->parameters(), src = fresh->actors[P_GUNNER]->parameters();
        for (size_t i = 0; i < dst.size(); i++) dst[i].copy_(src[i]);
        std::cout << "train: turret network (P_GUNNER) reset to fresh weights" << std::endl;
    }
    copy_model(net, frozen);
    {
        const std::string fp = std::getenv("FROZEN") ? std::getenv("FROZEN") : (run_dir / "frozen.pt").string();
        if ((std::getenv("FROZEN") || start_iter > 0) && fs::exists(fp)) { torch::load(frozen, fp, torch::Device(torch::kCPU)); std::cout << "train: frozen net from " << fp << std::endl; }
    }
    net->to(dev); frozen->to(dev); frozen->eval();
    torch::save(frozen, (run_dir / "frozen.pt").string());
    // builder slots: 8 builder models (fresh, or INIT / FROZEN with _slotK), frozen copies
    g_slot_mode = K.builder_slots;                       // entropy_file builder_slots (at the start of the run)
    auto slot_path = [](const std::string& base, int k) {
        const std::string b = base.size() > 3 && base.compare(base.size() - 3, 3, ".pt") == 0 ? base.substr(0, base.size() - 3) : base;
        return b + "_slot" + std::to_string(k) + ".pt";
    };
    std::vector<Teacher> slot_net, slot_frozen;
    std::vector<Teacher*> all_nets = {&net, &frozen};
    if (g_slot_mode) {
        for (int k = 0; k < N_SLOTS; k++) {
            slot_net.push_back(Teacher()); slot_frozen.push_back(Teacher());
            if (const char* init = std::getenv("INIT")) {
                const std::string sp = slot_path(init, k);
                if (fs::exists(sp)) torch::load(slot_net[k], sp, torch::Device(torch::kCPU));
            }
            copy_model(slot_net[k], slot_frozen[k]);
            const std::string fp = slot_path(std::getenv("FROZEN") ? std::getenv("FROZEN") : (run_dir / "frozen.pt").string(), k);
            if ((std::getenv("FROZEN") || start_iter > 0) && fs::exists(fp)) torch::load(slot_frozen[k], fp, torch::Device(torch::kCPU));
            slot_net[k]->to(dev); slot_frozen[k]->to(dev); slot_frozen[k]->eval();
            torch::save(slot_frozen[k], slot_path((run_dir / "frozen.pt").string(), k));
        }
        for (int k = 0; k < N_SLOTS; k++) all_nets.push_back(&slot_net[k]);
        for (int k = 0; k < N_SLOTS; k++) all_nets.push_back(&slot_frozen[k]);
        std::cout << "train: builder slots on: 8 builder models (slot = spawn order % 8, announced by the core), one learns per phase of " << K.slot_phase << " counted iterations (entropy_file slot_phase)" << std::endl;
    }
    std::unique_ptr<FusedAdam> opt_slot; int opt_slot_k = -1;
    int slot_phase_k = 0, slot_phase_done = 0;           // the learning slot, its counted iterations
    const fs::path slot_phase_file = run_dir / "slot_phase.txt";
    if (g_slot_mode && start_iter > 0 && fs::exists(slot_phase_file)) {
        std::ifstream f(slot_phase_file); f >> slot_phase_k >> slot_phase_done;
        std::cout << "train: slot phase resumed: slot " << slot_phase_k << ", " << slot_phase_done << " iterations done" << std::endl;
    }
    std::vector<torch::Tensor> slot_params;

    std::vector<torch::Tensor> pol_params, val_params;
    for (auto& kv : net->named_parameters()) (kv.key().rfind("critic", 0) == 0 ? val_params : pol_params).push_back(kv.value());
    FusedAdam opt_pol(pol_params, K.actor_lr);
    FusedAdam opt_val(val_params, K.critic_lr);

    // logs
    const bool resumed = start_iter > 0;
    std::string ppo_header = "iter,samples,head_records,ended,a_wins,mean_rounds,policy_loss,value_loss,entropy,kl,kl_stop,"
                             "explained_var,adv_mean,adv_std,adv_min,adv_max,clipped_pct,actor_lr,critic_lr,epochs,game_rounds,ore_radius,rollout_s,update_s";
    for (int h = 0; h < NUM_HEAD_IDS; h++) ppo_header += std::string(",H_") + HEAD_NAMES[h];
    std::ofstream ppo_log = open_log(run_dir / "ppo_logs.csv", ppo_header, resumed);
    std::ofstream games_log = open_log(run_dir / "games.csv",
        "iter,map_kind,rounds,winner,condition,ti_collected_a,ti_collected_b,vo_collected_a,vo_collected_b,harvesters_a,harvesters_b,units_a,units_b", resumed);
    std::ofstream grad_log = open_log(run_dir / "grad_norms.csv", "iter,pol_steps,pol_mean,pol_max,pol_clipped,val_steps,val_mean,val_max,val_clipped", resumed);
    std::string ref_header = "iter";
    for (int k = 1; k < NUM_KINDS; k++) ref_header += std::string(",") + KIND_NAMES[k] + "_tried," + KIND_NAMES[k] + "_refused";
    std::ofstream refusal_log = open_log(run_dir / "refusal_logs.csv", ref_header, resumed);
    std::ofstream winrate_log = open_log(run_dir / "winrate_logs.csv", "iter,mode,live_wins,games,winrate,mean_rounds,promoted", resumed);

    {
        long np = 0, nv = 0;
        for (auto& t : pol_params) np += t.numel();
        for (auto& t : val_params) nv += t.numel();
        std::cout << "train: " << S.maps.size() << " maps, " << G << " games x " << R << " rounds an iteration, " << N_MINI << " minibatches a pass, micro-batch " << MICRO << ", critic batch " << CRITIC_BATCH
                  << ", device " << (dev.is_cuda() ? "cuda" : "cpu") << (g_graphs.enabled ? " (rollout cuda graphs)" : "") << ", " << T << " threads\n"
                  << "train: params policy " << np << ", value " << nv << ", value rows kept " << S.value_keep
                  << ", decisions recorded " << S.record_p << "\n"
                  << "train: lr " << INITIAL_LR << " -> " << FINAL_LR << " over " << iterations << " iterations (actor_lr / critic_lr / lr in "
                  << KNOB_PATH << " override), gamma " << GAMMA << ", lambda " << LAMBDA << ", clip " << CLIP_EPS
                  << ", adv clip " << ADV_CLIP << ", kl stop " << KL_STOP << "\n"
                  << "train: logs in " << run_dir.string() << " (ppo_logs, games, grad_norms, refusal_logs, winrate_logs .csv)" << std::endl;
        if (start_iter > 0) std::cout << "train: continuing from iteration " << start_iter << std::endl;
    }

    std::vector<Slot> slots(G);
    for (int i = 0; i < G; i++) slots[i].rng.seed(0x5EED0000ull + uint64_t(i) * 7919ull + uint64_t(start_iter) * 104729ull);
    for (int i = 0; i < G; i++) slots[i].uid = uint64_t(i + 1) << 40;
    long finished = 0, a_wins_all = 0;

    for (int it = start_iter + 1; it <= iterations; it++) {
        const auto t_start = std::chrono::steady_clock::now();
        const double progress = double(it) / std::max(1, iterations);
        const double sched_lr = INITIAL_LR + (FINAL_LR - INITIAL_LR) * progress;
        K.actor_lr = sched_lr;
        K.critic_lr = sched_lr;
        read_entropy_file(KNOB_PATH, K);
        g_slot_snap_share = K.slot_snap_share; g_slot_snap_p = K.slot_snap_p;   // live
        g_turret_destruct = K.turret_destruct;
        opt_pol.set_lr(K.actor_lr);
        opt_val.set_lr(K.critic_lr);
        if (g_slot_mode) {
            g_active_slot = slot_phase_k;
            if (opt_slot_k != g_active_slot) {                // a new phase: that slot's builder network, its own Adam
                slot_params = slot_net[g_active_slot]->actors[P_BUILDER]->parameters();
                opt_slot = std::make_unique<FusedAdam>(slot_params, K.actor_lr);
                opt_slot_k = g_active_slot;
                std::cout << "  slots       phase: builder slot " << g_active_slot << " learns (" << slot_phase_done << "/" << K.slot_phase << " iterations done)" << std::endl;
            }
            opt_slot->set_lr(K.actor_lr);
        }
        for (auto& s : slots) if (s.started) s.m.game.max_turns = s.m.win_start + K.game_rounds;   // running games too
        const int EPOCHS = K.epochs;

        // ---- rollout
        for (int i = 0; i < G; i++) {
            Slot& s = slots[i];
            s.segs.clear(); s.samples.clear(); s.crit.clear(); s.ended.clear();
            s.decisions = 0; s.oob = 0;
            std::fill(std::begin(s.tried), std::end(s.tried), 0L); std::fill(std::begin(s.refused), std::end(s.refused), 0L);
            s.greedy = false; s.record = true; s.log = nullptr; s.net_of[0] = s.net_of[1] = 0;
            s.snap_ok = true;
            s.fresh = i < int(std::lround(double(G) * K.fresh_share));
            if (K.full_games) {                     // a fresh game from round 0, played to its end
                s.start_round = 0;
                start_game(s, S);
            } else if (!s.started) {
                const int game_len = std::max(1, S.K->game_rounds);
                const int step = env_int("START_TURN_STEP", 10);
                s.start_round = ((i % game_len) * (step % game_len)) % game_len;
                start_game(s, S);
            }
            else s.segs.push_back(Segment());      // the running game continues in a new segment
        }
        net->eval();
        std::vector<ValueRow> kept;
        CriticStore cstore;
        // full games: no stretch limit, no restart (every segment ends terminal);
        // otherwise R more rounds of every running game, cut and bootstrapped
        const PlayStats ps = K.full_games
            ? play(slots, S, all_nets, dev, /*stretch=*/0, /*restart=*/false, /*train=*/true, &kept, &cstore)
            : play(slots, S, all_nets, dev, R, /*restart=*/true, /*train=*/true, &kept, &cstore);
        if (K.full_games) for (auto& s : slots) s.started = false;   // switching back: start staggered games
        if (std::getenv("ROW_HASH")) {
            uint64_t tot = 0; long dec = 0;
            for (auto& s : slots) { tot += s.row_hash * 0x9E3779B97F4A7C15ull + uint64_t(&s - &slots[0]); dec += s.decisions; }
            std::cout << "ROWHASH iter " << it << " " << std::hex << tot << std::dec << " decisions " << dec << std::endl;
        }
        // ---- start-state curriculum: new event states, then critic swings
        g_snaps.cap = size_t(K.snap_mb) << 20;
        g_snaps.repeat = K.snap_repeat;
        long snap_ev_new = 0, snap_sw_new = 0, snap_rd_new = 0, snap_slot_new = 0;
        for (auto& s : slots) {
            for (auto& sn : s.snap_new) { (sn.kind >= 3 ? snap_slot_new : sn.kind == 2 ? snap_rd_new : snap_ev_new)++; g_snaps.add(std::move(sn)); }
            s.snap_new.clear();
            if (K.snap_swing <= 0.f) { s.ring.clear(); continue; }
            for (auto& sg : s.segs)
                for (auto& re : sg.rounds) {
                    if (re.gr < 0) continue;
                    if (re.uid != s.vhist_uid) { s.vhist.clear(); s.vhist_uid = re.uid; s.swing_last = -1000; }
                    s.vhist.push_back({re.gr, re.value});
                    while (!s.vhist.empty() && s.vhist.front().first < re.gr - K.swing_window) s.vhist.pop_front();
                    const auto& old = s.vhist.front();
                    if (old.first > re.gr - K.swing_window || std::fabs(re.value - old.second) < K.swing_threshold) continue;
                    if (re.gr - s.swing_last < 50) continue;
                    // the kept state closest to (at or before) swing_lookback rounds before the swing
                    const int target = re.gr - K.swing_lookback;
                    const std::shared_ptr<const Match>* best = nullptr; int best_r = INT_MIN;
                    for (auto& e : s.ring)
                        if (e.first.first == re.uid && e.first.second <= target && e.first.second > best_r) { best = &e.second; best_r = e.first.second; }
                    if (!best || best_r < target - K.snap_every) continue;
                    s.swing_last = re.gr;
                    Snap sn; sn.m = *best; sn.kind = 1; sn.bytes = sn.m->approx_bytes();
                    sn.label = "r" + std::to_string(best_r) + "_dv" + std::to_string(int(std::lround(100 * (re.value - old.second)))); sn.base = s.base_kind;
                    g_snaps.add(std::move(sn)); snap_sw_new++;
                }
        }
        if (K.snap_event > 0.f || K.snap_swing > 0.f || K.snap_random_p > 0.f)
            std::cout << "  " << lfmt::label("snapshots") << "new " << snap_ev_new << " event / " << snap_sw_new << " swing / " << snap_rd_new
                      << " random   saved " << g_snaps.count(0) << " / " << g_snaps.count(1) << " / " << g_snaps.count(2) << " ("
                      << (g_snaps.bytes >> 20) << " of " << K.snap_mb << " MB)   started (all runs) "
                      << g_snaps.started[0] << " / " << g_snaps.started[1] << " / " << g_snaps.started[2] << "   dropped " << g_snaps.dropped << std::endl;
        if (g_slot_mode) {
            std::cout << "  " << lfmt::label("slot snaps") << "new " << snap_slot_new << "   saved per slot";
            for (int k = 0; k < N_SLOTS; k++) std::cout << " " << g_snaps.count(3 + k);
            std::cout << "   started (slot " << g_active_slot << ") " << g_snaps.started[3 + g_active_slot]
                      << "   memory " << (g_snaps.bytes >> 20) << " MB (" << K.snap_mb << " MB a slot)" << std::endl;
        }
        if (g_store.skipped > 0) {
            // the store filled up: record a smaller share from the next rollout on, so
            // what is recorded is spread over the whole rollout (not only its start)
            const double fit = double(g_store.cap) / double(g_store.n + g_store.skipped);
            S.record_p = float(std::max(0.01, S.record_p * fit * 0.95));
            std::cout << "  " << lfmt::label("store") << "full at " << g_store.cap << " rows: RECORD_P -> " << S.record_p << std::endl;
        }

        // ---- GAE per segment and team (team 1 sees -value)
        for (auto& s : slots)
            for (auto& sg : s.segs) {
                const size_t n = sg.rounds.size();
                if (!n) continue;
                for (int team = 0; team < 2; team++) {
                    const float sgn = team == 0 ? 1.f : -1.f;
                    std::vector<RoundValue> seq(n);
                    for (size_t i = 0; i < n; i++) {
                        seq[i].value = sgn * sg.rounds[i].value;
                        seq[i].reward = sgn * sg.rounds[i].reward;
                        seq[i].terminal = sg.rounds[i].terminal;
                        seq[i].next_value = i + 1 < n ? sgn * sg.rounds[i + 1].value : (sg.terminal ? 0.f : sgn * sg.boot);
                    }
                    std::vector<RoundValue*> ptr; for (auto& v : seq) ptr.push_back(&v);
                    finish_gae(ptr, GAMMA, LAMBDA, false);
                    for (size_t i = 0; i < n; i++) {
                        sg.rounds[i].adv[team] = seq[i].advantage;
                        if (team == 0) sg.rounds[i].ret0 = seq[i].ret;
                    }
                }
            }
        for (auto& v : kept) v.ret = slots[v.slot].segs[v.seg].rounds[v.rnd].ret0;
        // ---- gather the samples; advantages normalized, then clipped
        std::vector<Sample> samples;
        std::vector<EndStat> ended;
        long decisions = 0, oob = 0, tried[NUM_KINDS] = {}, refused[NUM_KINDS] = {};
        for (int i = 0; i < G; i++) {
            Slot& s = slots[i];
            for (auto& smp : s.samples) { smp.adv = s.segs[smp.seg].rounds[smp.rnd].adv[smp.team]; samples.push_back(std::move(smp)); }
            s.samples.clear();
            for (auto& e : s.ended) ended.push_back(e);
            decisions += s.decisions; oob += s.oob;
            for (int k = 0; k < NUM_KINDS; k++) { tried[k] += s.tried[k]; refused[k] += s.refused[k]; }
        }
        if (const char* dp = std::getenv("DUMP_INPUTS"); dp && it == start_iter + 1) {
            // benchmark rows (rl/tests/infer_bench.cpp): [int32 n][n x (int32 policy, uint8 sp[], int16 sc[])]
            std::vector<long> rows; std::vector<int32_t> pol;
            for (auto& x : samples) if (x.row >= 0 && rows.size() < 20000) { rows.push_back(x.row); pol.push_back(x.policy); }
            auto idx = torch::tensor(rows, torch::kLong).to(g_store.sp.device());
            auto hsp = g_store.sp.index_select(0, idx).to(torch::kCPU).contiguous(), hsc = g_store.sc.index_select(0, idx).to(torch::kCPU).contiguous();
            std::ofstream f(dp, std::ios::binary);
            const int32_t n = int32_t(rows.size());
            f.write((const char*)&n, 4);
            for (int32_t k = 0; k < n; k++) {
                f.write((const char*)&pol[k], 4);
                f.write((const char*)(hsp.data_ptr<uint8_t>() + long(k) * fe::ACTOR_SPATIAL), fe::ACTOR_SPATIAL);
                f.write((const char*)(hsc.data_ptr<int16_t>() + long(k) * fe::ACTOR_SCALARS), 2 * fe::ACTOR_SCALARS);
            }
            std::cout << "  dumped " << n << " input rows to " << dp << std::endl;
        }
        double adv_mean = 0, adv_std = 0, adv_min = 0, adv_max = 0; long adv_clipped = 0;
        if (!samples.empty()) {
            adv_min = adv_max = samples[0].adv;
            for (auto& x : samples) { adv_mean += x.adv; adv_min = std::min(adv_min, double(x.adv)); adv_max = std::max(adv_max, double(x.adv)); }
            adv_mean /= samples.size();
            for (auto& x : samples) adv_std += (x.adv - adv_mean) * (x.adv - adv_mean);
            adv_std = std::sqrt(adv_std / samples.size());
            for (auto& x : samples) {
                double a = (x.adv - adv_mean) / (adv_std + 1e-8);
                if (std::fabs(a) > ADV_CLIP) { adv_clipped++; a = std::clamp(a, -ADV_CLIP, ADV_CLIP); }
                x.adv = float(a);
            }
        }
        // ---- the binary-decision networks with few samples an iteration: the sentinel
        // gate (P_SENTINEL, HS_MODE) and the turret self-destruct (P_GUNNER, HG_MODE,
        // {keep, self-destruct}). Their samples are carried over iterations (inputs
        // copied to the host) until GATE_MB (800) of them, then each gets its OWN PPO
        // update (after the main one) in minibatches of GATE_MB. Such a network changes
        // only in that update, so carried samples stay exactly on-policy however long they wait.
        struct GateCfg { int p, head; const char* name; const char* what; };
        static const GateCfg GATES[2] = {{P_SENTINEL, HS_MODE, "gate", "sentinel-gate"},
                                         {P_GUNNER, HG_MODE, "turret", "turret self-destruct"}};
        std::vector<Sample> gate_batch[2]; torch::Tensor gate_sp[2], gate_sc[2];
        static const long GATE_MB = env_int("GATE_MB", 800);
        for (int gk = 0; gk < 2; gk++) {
            static std::vector<Sample> carry[2]; static torch::Tensor csp[2], csc[2]; static int age[2] = {0, 0};
            std::vector<long> rows; std::vector<Sample> rest;
            for (auto& x : samples) {
                if (x.policy == GATES[gk].p && x.row >= 0) { rows.push_back(x.row); carry[gk].push_back(std::move(x)); }
                else rest.push_back(std::move(x));
            }
            samples.swap(rest);
            if (!rows.empty()) {
                auto idx = torch::tensor(rows, torch::kLong).to(g_store.sp.device());
                auto nsp = g_store.sp.index_select(0, idx).to(torch::kCPU), nsc = g_store.sc.index_select(0, idx).to(torch::kCPU);
                csp[gk] = csp[gk].defined() ? torch::cat({csp[gk], nsp}) : nsp; csc[gk] = csc[gk].defined() ? torch::cat({csc[gk], nsc}) : nsc;
            }
            age[gk]++;
            if (long(carry[gk].size()) >= GATE_MB) {
                gate_batch[gk].swap(carry[gk]); gate_sp[gk] = csp[gk]; gate_sc[gk] = csc[gk];
                std::cout << "  " << GATES[gk].name << ": training " << gate_batch[gk].size() << " " << GATES[gk].what << " samples (collected over " << age[gk] << " iterations)" << std::endl;
                carry[gk].clear(); csp[gk] = torch::Tensor(); csc[gk] = torch::Tensor(); age[gk] = 0;
            } else if (!carry[gk].empty()) {
                std::cout << "  " << GATES[gk].name << ": " << carry[gk].size() << "/" << GATE_MB << " " << GATES[gk].what << " samples collected (" << age[gk] << " iterations)" << std::endl;
            }
        }
        const auto t_roll = std::chrono::steady_clock::now();

        // ---- PPO update
        // Memory: every forward/backward runs on at most MICRO rows; the
        // gradients of a minibatch's chunks add up before its one optimizer
        // step (the loss is a sum over records divided by the minibatch's
        // record count, so the step is the same as one big batch).
        net->train();
        double pl_sum = 0, vl_sum = 0, ent_sum = 0, kl_sum = 0; int n_steps = 0, v_steps = 0;
        long nrec = 0, clipped = 0;
        bool kl_stop = false; int stop_ep = -1; double stop_kl = 0;
        double head_ent[NUM_HEAD_IDS] = {}; long head_n[NUM_HEAD_IDS] = {};
        double gn_sum[2] = {0, 0}, gn_max[2] = {0, 0}; long gn_clip[2] = {0, 0}; int gn_steps[2] = {0, 0};
        auto clip_norm = [&](std::vector<torch::Tensor>& ps, double lim, int g) {
            const double n = clip_grad_norm_fused(ps, lim);
            gn_sum[g] += n; gn_max[g] = std::max(gn_max[g], n); gn_steps[g]++; if (n > lim) gn_clip[g]++;
        };
        std::vector<int> order(samples.size());
        std::iota(order.begin(), order.end(), 0);
        std::mt19937 shuf(uint32_t(it) * 2654435761u);
        // As the reference pipeline: each pass splits the rollout into N_MINI
        // minibatches; each policy step is followed by one value step on the
        // matching share of the kept team-rounds.
        const size_t MB = std::max<size_t>(1, (samples.size() + N_MINI - 1) / N_MINI);
        const size_t VB = std::max<size_t>(1, (kept.size() + N_MINI - 1) / N_MINI);
        std::vector<int> vo(kept.size()); std::iota(vo.begin(), vo.end(), 0);

        // ---- the iteration's samples are already on the device (g_store);
        //  ROW[sample] = its store row. Per head h: its records as device
        //  tensors (choice, mask, old logp, advantage), and rec_of[h][sample] =
        //  the sample's record in head h, -1 none.
        const long NS = long(samples.size());
        const bool cuda = dev.is_cuda();
        using uclk = std::chrono::steady_clock;
        // timing waits for this thread's stream only (the value steps run on their own)
        auto sync_now = [&] {
#ifdef FLORENT_CUDA_GRAPHS
            if (cuda) c10::cuda::getCurrentCUDAStream().synchronize();
#else
            if (cuda) torch::cuda::synchronize();
#endif
            return uclk::now();
        };
        double t_pack = 0, t_pol = 0, t_val = 0;
        const auto tp0 = uclk::now();
        torch::Tensor ROW;
        {
            std::vector<long> r(NS);
            for (long i = 0; i < NS; i++) r[i] = samples[i].row;
            ROW = torch::tensor(r, torch::kLong).to(dev);
        }
        const torch::Tensor& SP = g_store.sp;
        const torch::Tensor& SC = g_store.sc;
        std::vector<std::vector<int>> rec_of(NUM_HEAD_IDS, std::vector<int>(NS, -1));
        torch::Tensor HCH[NUM_HEAD_IDS], HMK[NUM_HEAD_IDS], HOLP[NUM_HEAD_IDS], HADV[NUM_HEAD_IDS];
        {
            std::vector<long> ch[NUM_HEAD_IDS]; std::vector<uint8_t> mk[NUM_HEAD_IDS];
            std::vector<float> olp[NUM_HEAD_IDS], adv[NUM_HEAD_IDS];
            for (long i = 0; i < NS; i++)
                for (auto& rec : samples[i].recs) {
                    const int h = rec.head;
                    rec_of[h][i] = int(ch[h].size());
                    ch[h].push_back(rec.choice);
                    mk[h].insert(mk[h].end(), rec.mask.begin(), rec.mask.end());
                    olp[h].push_back(rec.old_logp); adv[h].push_back(samples[i].adv);
                }
            for (int h = 0; h < NUM_HEAD_IDS; h++) {
                const long k = long(ch[h].size());
                if (!k) continue;
                HCH[h] = torch::tensor(ch[h], torch::kLong).to(dev);
                HMK[h] = torch::from_blob(mk[h].data(), {k, HEAD_SIZE[h]}, torch::kUInt8).to(dev).to(torch::kBool);
                HOLP[h] = torch::tensor(olp[h]).to(dev);
                HADV[h] = torch::tensor(adv[h]).to(dev);
            }
        }
        // value targets, in critic-store order
        torch::Tensor VRET;
        {
            std::vector<float> r(kept.size());
            for (size_t i = 0; i < kept.size(); i++) r[i] = kept[i].ret;
            VRET = torch::tensor(r).to(dev);
        }

        t_pack = std::chrono::duration<double>(sync_now() - tp0).count();
        // Per-minibatch sums, kept on the device and read back once per
        // minibatch (no .item() per head).
        struct Acc {
            torch::Tensor surr, kl, clip, H;      // H: [NUM_HEAD_IDS]
            long cnt[NUM_HEAD_IDS] = {}; long n = 0;
            explicit Acc(torch::Device d) {
                surr = torch::zeros({}, d); kl = torch::zeros({}, d); clip = torch::zeros({}, d);
                H = torch::zeros({NUM_HEAD_IDS}, d);
            }
        };
        // One chunk (rows of one policy) with every index it needs, built once
        // per minibatch on the host and uploaded in one copy: its store rows,
        // and per head its records' (row in the chunk, record index).
        struct ChunkHead { int head; long k; torch::Tensor rr, ri; };
        struct Chunk { int p; long nr; torch::Tensor rows; std::vector<ChunkHead> heads; };
        auto make_chunks = [&](const std::vector<int>* by_pol) {
            std::vector<Chunk> cs;
            std::vector<long> buf;
            struct Off { long rows; std::vector<std::tuple<int, long, long, long>> h; };   // head, k, rr off, ri off
            std::vector<Off> offs;
            for (int p = 0; p < NUM_POLICIES; p++)
                for (size_t c = 0; c < by_pol[p].size(); c += MICRO) {
                    const int* rows = by_pol[p].data() + c;
                    const long nr = long(std::min(by_pol[p].size() - c, size_t(MICRO)));
                    Off o; o.rows = long(buf.size());
                    for (long b = 0; b < nr; b++) buf.push_back(samples[rows[b]].row);
                    for (int head : policy_heads(p)) {
                        const std::vector<int>& ro = rec_of[head];
                        std::vector<long> rr, ri;
                        for (long b = 0; b < nr; b++) { const int x = ro[rows[b]]; if (x >= 0) { rr.push_back(b); ri.push_back(x); } }
                        if (rr.empty()) continue;
                        const long k = long(rr.size()), o1 = long(buf.size());
                        buf.insert(buf.end(), rr.begin(), rr.end());
                        buf.insert(buf.end(), ri.begin(), ri.end());
                        o.h.push_back({head, k, o1, o1 + k});
                    }
                    cs.push_back({p, nr, {}, {}});
                    offs.push_back(std::move(o));
                }
            auto host = torch::empty({long(buf.size())}, host_opts(torch::kLong, cuda));
            std::memcpy(host.data_ptr<long>(), buf.data(), sizeof(long) * buf.size());
            auto d = cuda ? host.to(dev, /*non_blocking=*/true) : host;
            for (size_t c = 0; c < cs.size(); c++) {
                cs[c].rows = d.narrow(0, offs[c].rows, cs[c].nr);
                for (auto& [head, k, o1, o2] : offs[c].h) cs[c].heads.push_back({head, k, d.narrow(0, o1, k), d.narrow(0, o2, k)});
            }
            return cs;
        };
        // One chunk. Always adds its sums to `acc`. With `grad`, also returns
        // the chunk's loss term:
        //   -surr / n_total  -  (1/present) * sum_h coef_h * Hbar_h / Hbar_h.detach()
        // Hbar_h is head h's mean entropy over the minibatch. If the policy is in
        // one chunk (h_mean == nullptr) it is computed here, exactly; otherwise
        // h_mean comes from a no-grad pass over the whole minibatch, and the
        // chunk's share is H_chunk / (cnt_h * h_mean_h).
        auto chunk = [&](const Chunk& C, bool grad, Acc& acc, long n_total,
                         const long* cnt_total, const double* h_mean, int present) -> torch::Tensor {
            const int p = C.p;
            Teacher& pnet = (g_slot_mode && p == P_BUILDER) ? slot_net[g_active_slot] : net;   // builder samples: the learning slot
            auto logits = pnet->logits_split(p, SP.index_select(0, C.rows), SC.index_select(0, C.rows));
            torch::Tensor loss = torch::zeros({}, dev);
            for (const ChunkHead& ch : C.heads) {
                const int head = ch.head;
                const long k = ch.k;
                auto hl = logits.index_select(0, ch.rr).narrow(1, head_offset(p, head), HEAD_SIZE[head]);
                auto mask = HMK[head].index_select(0, ch.ri);
                auto lsm = torch::log_softmax(hl.masked_fill(~mask, -1e9f), 1);
                auto new_lp = lsm.gather(1, HCH[head].index_select(0, ch.ri).view({k, 1})).squeeze(1);
                auto log_ratio = new_lp - HOLP[head].index_select(0, ch.ri);
                auto A = HADV[head].index_select(0, ch.ri);
                auto ratio = torch::exp(log_ratio);
                auto surr = torch::min(ratio * A, torch::clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS) * A).sum();
                auto H = -(lsm.exp().masked_fill(~mask, 0.f) * lsm.masked_fill(~mask, 0.f)).sum();   // summed over k records
                acc.surr += surr.detach();
                acc.kl += ((ratio - 1) - log_ratio).detach().sum();                 // KL(old || new) estimate
                acc.clip += ((ratio - 1).abs() > CLIP_EPS).sum().to(torch::kFloat32);
                acc.H[head] += H.detach();
                acc.cnt[head] += k; acc.n += k;
                if (grad) {
                    const double w = K.head_entropy[head] / double(std::max(1, present));
                    torch::Tensor ent;
                    if (!h_mean) { auto hm = H / double(k); ent = hm / (hm.detach() + 1e-8); }       // whole head in this chunk
                    else ent = H / (double(cnt_total[head]) * (h_mean[head] + 1e-8));
                    loss = loss - surr / double(n_total) - w * ent;
                }
            }
            return loss;
        };
        auto value_step = [&](const std::vector<int>& vo, size_t j) {
            const size_t v0 = j * VB;
            if (v0 >= vo.size()) return;
            const size_t v1 = std::min(vo.size(), v0 + VB);
            const double n_all = double(v1 - v0);
            opt_val.zero_grad();
            torch::Tensor vl_tot = torch::zeros({}, dev);
            for (size_t c0 = v0; c0 < v1; c0 += MICRO) {
                const size_t c1 = std::min(v1, c0 + MICRO);
                std::vector<long> rows(vo.begin() + c0, vo.begin() + c1);     // kept index == critic-store row
                auto ri = torch::tensor(rows, torch::kLong).to(dev);
                auto se = (net->value_split(cstore.sp.index_select(0, ri), cstore.sc.index_select(0, ri)) - VRET.index_select(0, ri)).pow(2).sum();
                (VALUE_COEF * se / n_all).backward();                          // chunk share of the mean
                vl_tot += se.detach();
            }
            clip_norm(val_params, CLIP_VAL, 1);
            opt_val.step();
            vl_sum += vl_tot.item<double>() / n_all; v_steps++;
        };
        for (int ep = 0; ep < EPOCHS && !kl_stop; ep++) {
            std::shuffle(order.begin(), order.end(), shuf);
            std::shuffle(vo.begin(), vo.end(), shuf);
            for (size_t s0 = 0, j = 0; s0 < order.size() && !kl_stop; s0 += MB, j++) {
                const size_t s1 = std::min(order.size(), s0 + MB);
                std::vector<int> by_pol[NUM_POLICIES];
                for (size_t k = s0; k < s1; k++) by_pol[samples[order[k]].policy].push_back(order[k]);
                // head record counts and the heads present, from the records (CPU, no forward)
                long cnt_total[NUM_HEAD_IDS] = {}; long n_total = 0; int present = 0;
                for (size_t k = s0; k < s1; k++)
                    for (auto& rec : samples[order[k]].recs) { cnt_total[rec.head]++; n_total++; }   // recs kept (small): counts only
                for (int h = 0; h < NUM_HEAD_IDS; h++) present += cnt_total[h] > 0;
                if (!n_total) continue;
                bool split = false;
                for (int p = 0; p < NUM_POLICIES; p++) split |= by_pol[p].size() > size_t(MICRO);
                const auto tq0 = sync_now();
                const std::vector<Chunk> chunks = make_chunks(by_pol);
                // no-grad pass only when needed: the KL check (pass 2+) or a policy split into chunks
                double h_mean[NUM_HEAD_IDS] = {};
                if (ep > 0 || split) {
                    torch::NoGradGuard ng;
                    Acc pre(dev);
                    for (const Chunk& C : chunks) chunk(C, false, pre, 0, nullptr, nullptr, 0);
                    auto r = torch::cat({pre.kl.view({1}), pre.H}).to(torch::kCPU);
                    const float* rp = r.data_ptr<float>();
                    const double kl = rp[0] / double(pre.n);
                    if (ep > 0 && kl > KL_STOP) { kl_stop = true; stop_ep = ep; stop_kl = kl; break; }
                    for (int h = 0; h < NUM_HEAD_IDS; h++) if (pre.cnt[h]) h_mean[h] = rp[1 + h] / double(pre.cnt[h]);
                }
                // the gradient pass; its sums are the logged ones
                Acc acc(dev);
                opt_pol.zero_grad();
                if (opt_slot) opt_slot->zero_grad();
                for (const Chunk& C : chunks) {
                    auto loss = chunk(C, true, acc, n_total, cnt_total, split ? h_mean : nullptr, present);
                    if (loss.requires_grad()) loss.backward();
                }
                clip_norm(pol_params, CLIP_POL, 0);
                opt_pol.step();
                if (opt_slot) { clip_grad_norm_fused(slot_params, CLIP_POL); opt_slot->step(); }
                // one read-back per minibatch
                auto r = torch::cat({acc.surr.view({1}), acc.kl.view({1}), acc.clip.view({1}), acc.H}).to(torch::kCPU);
                const float* rp = r.data_ptr<float>();
                double ent_mean = 0;
                for (int h = 0; h < NUM_HEAD_IDS; h++) {
                    if (!acc.cnt[h]) continue;
                    ent_mean += rp[3 + h] / double(acc.cnt[h]);
                    if (ep == 0) { head_ent[h] += rp[3 + h]; head_n[h] += acc.cnt[h]; }
                }
                pl_sum += -rp[0] / double(acc.n); ent_sum += ent_mean / std::max(1, present);
                kl_sum += rp[1] / double(acc.n); nrec += acc.n; clipped += long(rp[2]); n_steps++;
                const auto tq1 = sync_now();
                value_step(vo, j);
                const auto tq2 = sync_now();
                t_pol += std::chrono::duration<double>(tq1 - tq0).count();
                t_val += std::chrono::duration<double>(tq2 - tq1).count();
            }
        }
        // ---- their own PPO updates: minibatches of GATE_MB, the same clipped surrogate
        // and epochs, entropy weight from the entropy file (sentinel_mode / gunner_mode),
        // their own Adam on that network only. Both decisions use the head's first two
        // options (the turret's third option is masked), so a 2-way softmax is exact.
        for (int gk = 0; gk < 2; gk++) {
            if (gate_batch[gk].empty()) continue;
            const int GP = GATES[gk].p, GH = GATES[gk].head;
            static std::unique_ptr<FusedAdam> gopt[2];
            auto gate_params = net->actors[GP]->parameters();
            if (!gopt[gk]) gopt[gk] = std::make_unique<FusedAdam>(gate_params, K.actor_lr);
            gopt[gk]->set_lr(K.actor_lr);
            const long n = long(gate_batch[gk].size());
            std::vector<long> ch(n); std::vector<float> olp(n), adv(n);
            long n1 = 0, n_spike = 0, n_launch = 0;
            for (long i = 0; i < n; i++) {
                const Rec& rc = gate_batch[gk][i].recs[0];
                ch[i] = rc.choice; olp[i] = rc.old_logp; adv[i] = gate_batch[gk][i].adv;
                n1 += ch[i] == 1;
                n_spike += gate_batch[gk][i].utype == fe::SPIKE; n_launch += gate_batch[gk][i].utype == fe::LAUNCHER;
            }
            // the turret: batches of TURRET_MB (1500), half self-destruct and half keep.
            // Self-destruct samples are rare: they are also carried over the last
            // SD_CARRY (4) iterations, and each is used at most SD_REPEAT (3) times an
            // update; when they run out the batch is filled with keep samples (always
            // full). At most 10 steps an update; what is left over is not used.
            // BALANCE_TURRET=0: plain shuffled minibatches as the gate.
            static const bool BAL = env_int("BALANCE_TURRET", 1) != 0;
            static const long TURRET_MB = env_int("TURRET_MB", 1500);
            static const int SD_CARRY = env_int("SD_CARRY", 4), SD_REPEAT = env_int("SD_REPEAT", 3);
            const bool balanced = gk == 1 && BAL;
            static std::vector<long> sd_ch; static std::vector<float> sd_olp, sd_adv; static std::vector<int> sd_born;
            static torch::Tensor sd_sp, sd_sc;
            torch::Tensor HSP = gate_sp[gk], HSC = gate_sc[gk];
            long n_carried = 0;
            if (balanced) {
                // the self-destruct samples of the last SD_CARRY - 1 iterations (this one's are added below)
                std::vector<long> keep_rows;
                for (size_t j = 0; j < sd_born.size(); j++) if (it - sd_born[j] < SD_CARRY) keep_rows.push_back(long(j));
                if (keep_rows.size() != sd_born.size()) {
                    std::vector<long> c2; std::vector<float> o2, a2; std::vector<int> b2;
                    for (long j : keep_rows) { c2.push_back(sd_ch[j]); o2.push_back(sd_olp[j]); a2.push_back(sd_adv[j]); b2.push_back(sd_born[j]); }
                    sd_ch.swap(c2); sd_olp.swap(o2); sd_adv.swap(a2); sd_born.swap(b2);
                    if (keep_rows.empty()) { sd_sp = torch::Tensor(); sd_sc = torch::Tensor(); }
                    else { auto ki = torch::tensor(keep_rows, torch::kLong); sd_sp = sd_sp.index_select(0, ki); sd_sc = sd_sc.index_select(0, ki); }
                }
                n_carried = long(sd_born.size());
                if (n_carried) {
                    HSP = torch::cat({HSP, sd_sp}); HSC = torch::cat({HSC, sd_sc});
                    ch.insert(ch.end(), sd_ch.begin(), sd_ch.end());
                    olp.insert(olp.end(), sd_olp.begin(), sd_olp.end()); adv.insert(adv.end(), sd_adv.begin(), sd_adv.end());
                }
                // this iteration's self-destruct samples join the carried ones (for the next updates)
                std::vector<long> mine;
                for (long i = 0; i < n; i++) if (ch[i] == 1) mine.push_back(i);
                if (!mine.empty()) {
                    auto mi = torch::tensor(mine, torch::kLong);
                    auto msp = gate_sp[gk].index_select(0, mi), msc = gate_sc[gk].index_select(0, mi);
                    sd_sp = sd_sp.defined() ? torch::cat({sd_sp, msp}) : msp; sd_sc = sd_sc.defined() ? torch::cat({sd_sc, msc}) : msc;
                    for (long i : mine) { sd_ch.push_back(1); sd_olp.push_back(olp[i]); sd_adv.push_back(adv[i]); sd_born.push_back(it); }
                }
            }
            const long n_all = n + n_carried;
            std::vector<long> pool1, pool0;
            for (long i = 0; i < n_all; i++) (ch[i] == 1 ? pool1 : pool0).push_back(i);
            std::vector<int> used(n_all, 0);
            auto GSP = HSP.to(dev), GSC = HSC.to(dev);
            auto GCH = torch::tensor(ch, torch::kLong).to(dev), GOLP = torch::tensor(olp).to(dev), GADV = torch::tensor(adv).to(dev);
            std::vector<long> ord(n); std::iota(ord.begin(), ord.end(), 0);
            std::mt19937 gshuf(uint32_t(it) * 40503u + 7u + uint32_t(gk));
            double gsurr = 0, gent = 0, gkl = 0; long gsteps = 0;
            const double coef = K.head_entropy[GH];
            // at most 10 steps an update (as the main update): minibatch max(GATE_MB, n / 10)
            const long MB = balanced ? TURRET_MB : std::max(GATE_MB, (n + 9) / 10);
            const long STEPS = balanced ? std::min(10L, (n + TURRET_MB - 1) / TURRET_MB) : (n + MB - 1) / MB;
            // draw k indices from a pool, shuffled; reshuffled and drawn again when it runs out
            auto draw = [&](std::vector<long>& pool, size_t& pos, long k, std::vector<long>& out) {
                for (long j = 0; j < k && !pool.empty(); j++) {
                    if (pos == 0) std::shuffle(pool.begin(), pool.end(), gshuf);
                    out.push_back(pool[pos]); pos = (pos + 1) % pool.size();
                }
            };
            size_t p1 = 0, p0 = 0;
            for (int ep = 0; ep < EPOCHS; ep++) {
                std::shuffle(ord.begin(), ord.end(), gshuf);
                for (long st = 0; st < STEPS; st++) {
                    std::vector<long> bix;
                    if (balanced) {
                        // up to half self-destruct, each sample at most SD_REPEAT times this update
                        const long h1 = pool0.empty() ? MB : MB / 2;
                        if (!pool1.empty() && p1 == 0) std::shuffle(pool1.begin(), pool1.end(), gshuf);
                        for (long tries = 0; long(bix.size()) < h1 && tries < long(pool1.size()); tries++) {
                            const long i = pool1[p1]; p1 = (p1 + 1) % pool1.size();
                            if (p1 == 0) std::shuffle(pool1.begin(), pool1.end(), gshuf);
                            if (used[i] >= SD_REPEAT) continue;
                            used[i]++; bix.push_back(i); tries = -1;
                        }
                        draw(pool0, p0, MB - long(bix.size()), bix);
                    } else {
                        const long b0 = st * MB, b1 = std::min(n, b0 + MB);
                        bix.assign(ord.begin() + b0, ord.begin() + b1);
                    }
                    auto ix = torch::tensor(bix, torch::kLong).to(dev);
                    auto lg = net->logits_split(GP, GSP.index_select(0, ix), GSC.index_select(0, ix))
                                  .narrow(1, head_offset(GP, GH), 2);
                    auto lsm = torch::log_softmax(lg, 1);
                    auto new_lp = lsm.gather(1, GCH.index_select(0, ix).view({-1, 1})).squeeze(1);
                    auto log_ratio = new_lp - GOLP.index_select(0, ix);
                    auto ratio = torch::exp(log_ratio);
                    auto A = GADV.index_select(0, ix);
                    auto surr = torch::min(ratio * A, torch::clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS) * A).mean();
                    auto H = -(lsm.exp() * lsm).sum(1).mean();
                    // the entropy term as in the main update: normalised by its own value
                    // (coef * H / H.detach()), so its pull grows as the policy gets sure
                    auto loss = -surr - coef * H / (H.detach() + 1e-8);
                    gopt[gk]->zero_grad();
                    loss.backward();
                    clip_grad_norm_fused(gate_params, CLIP_POL);
                    gopt[gk]->step();
                    gsurr += surr.item<double>(); gent += H.item<double>();
                    gkl += ((ratio - 1) - log_ratio).mean().item<double>(); gsteps++;
                }
            }
            torch::NoGradGuard ng;
            auto pl = torch::softmax(net->logits_split(GP, GSP, GSC).narrow(1, head_offset(GP, GH), 2), 1);
            std::cout << std::defaultfloat << std::setprecision(4) << "  " << GATES[gk].name << ": update " << gsteps << " steps x " << MB << ": surrogate " << gsurr / std::max(1L, gsteps)
                      << "  entropy " << gent / std::max(1L, gsteps) << "  kl " << gkl / std::max(1L, gsteps)
                      << "  P(" << (gk ? "self-destruct" : "place") << ") now " << pl.select(1, 1).mean().item<double>() << " (in the batch: "
                      << std::count(ch.begin(), ch.begin() + n, 1L) << "/" << n << ")";
            if (gk == 1) std::cout << "  spike " << n_spike << " / launcher " << n_launch << " decisions"
                                   << (balanced ? ", batches up to half self-destruct (+" + std::to_string(n_carried) + " carried)" : std::string());
            std::cout << std::endl;
        }
        const auto t_upd = std::chrono::steady_clock::now();
        const double s_roll = std::chrono::duration<double>(t_roll - t_start).count();
        const double s_upd = std::chrono::duration<double>(t_upd - t_roll).count();

        // ---- critic quality: explained variance over the kept rows (values from the rollout)
        double ev = 0;
        if (kept.size() > 1) {
            double sy = 0, sy2 = 0, se = 0, se2 = 0; const double n = double(kept.size());
            for (auto& v : kept) {
                const RoundE& re = slots[v.slot].segs[v.seg].rounds[v.rnd];
                sy += v.ret; sy2 += v.ret * v.ret; const double e = v.ret - re.value; se += e; se2 += e * e;
            }
            ev = 1.0 - (se2 / n - (se / n) * (se / n)) / (sy2 / n - (sy / n) * (sy / n) + 1e-8);
        }

        // ---- log
        long recs = 0; for (auto& x : samples) recs += long(x.recs.size());
        if (g_slot_mode) {                                   // the phase: count this iteration if the learning slot played enough
            long nb = 0; for (auto& x : samples) nb += x.policy == P_BUILDER;
            const bool counted = nb >= K.slot_min;
            if (counted) slot_phase_done++;
            std::cout << "  slots       learning slot " << slot_phase_k << ": " << nb << " recorded decisions"
                      << (counted ? "" : " (too few: this iteration does not count)") << ", phase " << slot_phase_done << "/" << K.slot_phase << std::endl;
            if (slot_phase_done >= K.slot_phase) { slot_phase_k = (slot_phase_k + 1) % N_SLOTS; slot_phase_done = 0; }
            std::ofstream f(slot_phase_file); f << slot_phase_k << " " << slot_phase_done << "\n";
        }
        const double pl_mean = pl_sum / std::max(1, n_steps), ent_mean = ent_sum / std::max(1, n_steps);
        const double vl_mean = vl_sum / std::max(1, v_steps), kl_mean = kl_sum / std::max(1, n_steps);
        const long clip_total = std::max(1L, nrec);
        double mean_rounds = 0; int ended_a = 0, draws = 0;
        std::map<std::string, int> by_cond;
        for (auto& e : ended) {
            mean_rounds += e.rounds - e.start; by_cond[e.cond]++;
            if (e.cond == "coinflip") draws++; else ended_a += e.winner == 0;
        }
        if (!ended.empty()) mean_rounds /= ended.size();
        finished += long(ended.size()); a_wins_all += ended_a;
        const double mem_gb = double(samples.size()) * (fe::ACTOR_SPATIAL + 2 * fe::ACTOR_SCALARS) / 1e9
                            + double(kept.size()) * (fe::CRITIC_SPATIAL + 4 * fe::CRITIC_SCALARS) / 1e9;

        std::ostringstream o;
        o << "---- iter " << it << "   actor_lr " << K.actor_lr << "   critic_lr " << K.critic_lr
          << "   epochs " << EPOCHS << "   game_rounds " << K.game_rounds << "   ore_radius " << K.ore_radius << "\n";
        o << "  " << lfmt::label("rollout") << G << " games x " << (K.full_games ? std::string("full games (") + std::to_string(K.game_rounds) + " rounds max)" : std::to_string(R) + " rounds") << "   " << decisions << " decisions, "
          << samples.size() << " recorded (" << recs << " head records)"
          << (g_store.skipped ? "   STORE FULL: " + std::to_string(g_store.skipped) + " not recorded (lower RECORD_P or set STORE_GB)" : std::string())
          << "   " << kept.size() << " value rows   ~"
          << std::fixed << std::setprecision(2) << mem_gb << " GB\n" << std::defaultfloat;
        if (ps.async)
            o << "  " << lfmt::label("profile") << std::fixed << std::setprecision(2) << "async: wall " << ps.t_wall << " s   workers "
              << ps.workers << " busy " << ps.t_busy << " thread-s (" << std::setprecision(0) << 100.0 * ps.t_busy / std::max(1e-9, ps.t_wall * ps.workers)
              << "%)   gpu " << std::setprecision(2) << ps.batches << " batches, mean " << std::setprecision(1) << double(ps.rows) / std::max(1L, ps.batches)
              << " rows, " << ps.steps << " forwards, " << std::setprecision(2) << ps.t_forward << " s   critic " << ps.t_critic
              << " s (" << ps.critic_rows << " rows)\n" << std::defaultfloat;
        else
            o << "  " << lfmt::label("profile") << std::fixed << std::setprecision(2) << ps.steps << " forwards   encode+engine "
              << ps.t_encode << " s   forward " << ps.t_forward << " s   decide+act " << ps.t_act << " s   critic " << ps.t_critic
              << " s (" << ps.critic_rows << " rows)\n" << std::defaultfloat;
        o << "  " << lfmt::label("ppo") << "policy loss" << lfmt::num(pl_mean, 10) << "    value loss" << lfmt::num(vl_mean, 10)
          << "    mean entropy" << lfmt::num(ent_mean, 8) << "    kl" << lfmt::num(kl_mean, 10) << "\n";
        o << "  " << lfmt::label("") << "ratio clipped " << lfmt::ratio(clipped, clip_total) << "    "
          << n_steps << " policy steps, " << v_steps << " value steps\n";
        if (kl_stop)
            o << "  " << lfmt::label("kl stop") << "pass " << stop_ep + 1 << ": kl " << lfmt::num(stop_kl, 9) << " > " << KL_STOP
              << ", the rest of the updates skipped\n";
        o << "  " << lfmt::label("advantage") << "mean" << lfmt::num(adv_mean, 9) << "    std" << lfmt::num(adv_std, 9)
          << "    min" << lfmt::num(adv_min, 9) << "    max" << lfmt::num(adv_max, 9)
          << "   (raw)   clipped at +-" << ADV_CLIP << " std: " << adv_clipped << "\n";
        o << "  " << lfmt::label("critic") << "explained variance " << lfmt::num(ev, 6) << "\n";
        o << "  " << lfmt::label("grad") << "policy mean" << lfmt::num(gn_sum[0] / std::max(1, gn_steps[0]), 9)
          << " max" << lfmt::num(gn_max[0], 9) << " clipped " << gn_clip[0] << "/" << gn_steps[0]
          << "    value mean" << lfmt::num(gn_sum[1] / std::max(1, gn_steps[1]), 9) << " max" << lfmt::num(gn_max[1], 9)
          << " clipped " << gn_clip[1] << "/" << gn_steps[1] << "\n";
        {
            long tr = 0, rf = 0;
            for (int k = 1; k < NUM_KINDS; k++) { tr += tried[k]; rf += refused[k]; }
            o << "  " << lfmt::label("refused") << rf << " of " << tr << " engine calls refused";
            for (int k = 1; k < NUM_KINDS; k++) if (refused[k]) o << "   " << KIND_NAMES[k] << " " << refused[k] << "/" << tried[k];
            if (oob) o << "   (" << oob << " actor inputs outside 0..255, clamped)";
            o << "\n";
        }
        if (!ended.empty()) {
            double ti[2] = {0, 0}, hv[2] = {0, 0};
            long from_saved = 0;
            for (auto& e : ended) { from_saved += e.start > 0; for (int t = 0; t < 2; t++) { ti[t] += e.ti_col[t] - e.ti_start[t]; hv[t] += e.harv[t]; } }
            o << "  " << lfmt::label("ended") << ended.size() << " games (" << from_saved << " from saved states)   rounds played "
              << std::fixed << std::setprecision(0) << mean_rounds
              << "   A wins " << lfmt::ratio(ended_a, long(ended.size())) << "   draws (coin flip) " << draws
              << "   Ti collected A " << ti[0] / ended.size() << "  B " << ti[1] / ended.size()
              << "   harvesters A " << std::setprecision(1) << hv[0] / ended.size() << "  B " << hv[1] / ended.size() << std::defaultfloat << "\n";
            o << "  " << lfmt::label("");
            for (auto& [c, n] : by_cond) o << c << " " << n << "   ";
            o << "(all runs: " << finished << " games, A " << a_wins_all << ")\n";
        }
        if (it == start_iter + 1 || it % 10 == 0) {
            o << "  " << lfmt::label("heads") << lfmt::label("head", 20) << "  entropy     coef   records\n";
            for (int h = 0; h < NUM_HEAD_IDS; h++) {
                o << "  " << lfmt::label("") << lfmt::label(HEAD_NAMES[h], 20);
                if (head_n[h]) o << lfmt::num(head_ent[h] / head_n[h], 9) << lfmt::num(K.head_entropy[h], 9) << std::setw(10) << head_n[h] << "\n";
                else o << "  (no records this iteration)\n";
            }
        }
        o << "  " << lfmt::label("time") << std::fixed << std::setprecision(1) << s_roll + s_upd << " s (rollout " << s_roll
          << " s, update " << s_upd << " s: pack " << std::setprecision(2) << t_pack << ", policy " << t_pol
          << ", value " << t_val << ")\n" << std::defaultfloat;
        std::cout << o.str() << std::flush;

ppo_log << it << "," << samples.size() << "," << recs << "," << ended.size() << "," << ended_a << "," << mean_rounds
                << "," << pl_mean << "," << vl_mean << "," << ent_mean << "," << kl_mean << "," << int(kl_stop) << "," << ev
                << "," << adv_mean << "," << adv_std << "," << adv_min << "," << adv_max << "," << 100.0 * clipped / clip_total
                << "," << K.actor_lr << "," << K.critic_lr << "," << EPOCHS << "," << K.game_rounds << "," << K.ore_radius << "," << s_roll << "," << s_upd;
        for (int h = 0; h < NUM_HEAD_IDS; h++) { ppo_log << ","; if (head_n[h]) ppo_log << head_ent[h] / head_n[h]; }
        ppo_log << std::endl;
        for (auto& e : ended)
            games_log << it << "," << e.kind << "," << e.rounds << "," << e.winner << "," << e.cond
                      << "," << e.ti_col[0] << "," << e.ti_col[1] << "," << e.vo_col[0] << "," << e.vo_col[1]
                      << "," << e.harv[0] << "," << e.harv[1] << "," << e.units[0] << "," << e.units[1] << "\n";
        games_log.flush();
        grad_log << it << "," << gn_steps[0] << "," << gn_sum[0] / std::max(1, gn_steps[0]) << "," << gn_max[0] << "," << gn_clip[0]
                 << "," << gn_steps[1] << "," << gn_sum[1] / std::max(1, gn_steps[1]) << "," << gn_max[1] << "," << gn_clip[1] << std::endl;
        refusal_log << it;
        for (int k = 1; k < NUM_KINDS; k++) refusal_log << "," << tried[k] << "," << refused[k];
        refusal_log << std::endl;

        // ---- checkpoints
        if (it % env_int("SAVE_EVERY", 10) == 0 || it == iterations) {
            torch::save(net, out);
            for (int k = 0; k < int(slot_net.size()); k++) torch::save(slot_net[k], slot_path(out, k));
        }
        if (it % env_int("SNAP_EVERY", 400) == 0) {
            const std::string sn = (run_dir / ("model_" + std::to_string(it) + ".pt")).string();
            torch::save(net, sn);
            for (int k = 0; k < int(slot_net.size()); k++) torch::save(slot_net[k], slot_path(sn, k));
        }

        // ---- eval vs frozen: sampled, then greedy (greedy decides promotion)
        if (K.eval_every > 0 && it % K.eval_every == 0) {
            net->eval();
            for (int mode = 0; mode < 2; mode++) {
                const bool greedy = mode == 1;
                const auto te = std::chrono::steady_clock::now();
                std::vector<Slot> ev_slots(K.eval_games);
                std::vector<ActionLine> log0;
                for (int i = 0; i < K.eval_games; i++) {
                    Slot& s = ev_slots[i];
                    s.rng.seed(0xE7A1ull * uint64_t(it) + uint64_t(i) * 31337ull + uint64_t(mode));
                    s.net_of[0] = i & 1; s.net_of[1] = 1 - (i & 1);   // live (net 0) is A on even games
                    s.greedy = greedy; s.record = false; s.real_maps_only = true;   // eval: the real maps
                    if (i == 0 && greedy) s.log = &log0;
                    start_game(s, S);
                }
                play(ev_slots, S, all_nets, dev, /*stretch=*/0, /*restart=*/false, /*train=*/false, nullptr, nullptr);
                long wins = 0, games = 0, ev_draws = 0; double rounds = 0;
                for (int i = 0; i < K.eval_games; i++) {
                    const fe::Game& g = ev_slots[i].m.game;
                    games++; rounds += g.round;
                    if (g.win_condition == "coinflip") ev_draws++;            // a draw, not a win
                    else if (g.winner == ((i & 1) ? 1 : 0)) wins++;
                }
                const float wr = games ? float(wins) / games : 0.f;
                bool promoted = false;
                std::cout << "  " << lfmt::label(greedy ? "eval greedy" : "eval sample") << "vs frozen " << lfmt::ratio(wins, games) << "   draws " << ev_draws
                          << "   rounds " << std::fixed << std::setprecision(0) << rounds / std::max(1L, games) << "   "
                          << std::setprecision(1) << std::chrono::duration<double>(std::chrono::steady_clock::now() - te).count()
                          << " s" << std::defaultfloat << std::endl;
                if (greedy) {
                    const fs::path dir = run_dir / "replays";
                    fs::create_directories(dir);
                    const std::string name = "eval_" + std::to_string(it);
                    const std::string mapf = (dir / (name + ".map26")).string(), gamef = (dir / (name + ".game")).string();
                    write_map(ev_slots[0].m.game, ev_slots[0].map_path, mapf);
                    write_game(gamef, mapf, ev_slots[0].seed, ev_slots[0].m.game, log0);
                    std::cout << "  " << lfmt::label("") << "replay log " << gamef << " (" << fs::path(ev_slots[0].map_path).filename().string()
                              << ", live is team A) -> rl/tools/make_replay.py" << std::endl;
                    if (wr >= PROMOTE) {
                        copy_model(net, frozen);
                        torch::save(frozen, (run_dir / "frozen.pt").string());
                        for (int k = 0; k < int(slot_net.size()); k++) {
                            copy_model(slot_net[k], slot_frozen[k]);
                            torch::save(slot_frozen[k], slot_path((run_dir / "frozen.pt").string(), k));
                        }
                        promoted = true;
                        std::cout << "  promoting frozen opponent" << std::endl;
                    }
                }
                winrate_log << it << "," << (greedy ? "greedy" : "sample") << "," << wins << "," << games << "," << wr
                            << "," << rounds / std::max(1L, games) << "," << int(promoted) << std::endl;
            }
        }
    }
    torch::save(net, out);
    for (int k = 0; k < int(slot_net.size()); k++) torch::save(slot_net[k], slot_path(out, k));
    std::cout << "TRAIN COMPLETE checkpoint=" << out << std::endl;
}