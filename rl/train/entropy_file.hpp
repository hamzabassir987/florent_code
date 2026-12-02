// entropy_file: live training knobs, re-read at the start of every iteration
// (edit it while training runs). Named fields, value on the same line or the
// line below; '#' starts a comment; ':' '=' ',' count as spaces:
//
//     builder_mode 0.008     # target entropy coefficient of one head
//     lr 0.0003              # overrides the 3e-5 -> 1e-5 schedule while present
//     epochs 1               # PPO passes over each rollout (1-8); with more than
//                            # one, a minibatch with KL(old || new) > 0.03 stops the updates
//     game_rounds 200        # games end at this round (official 1000)
//     ore_radius 2           # all ore moved to random tiles within this distance (max)
//     ore_radius_min 0       # per game: radius random in ore_radius_min..ore_radius (-1: fixed)
//                            # of each core, mirrored (same Ti/Vo counts as the
//                            # map); -1: map as is. Applies to games started afterwards
//     map_gen 0.5            # share of training games on generated maps (rl/sim/map_gen.hpp)
//     core_distance 8        # generated maps: max tiles between the two cores (-1: random 7..21)
//     core_distance_min 4    # generated maps: min tiles between the two cores
//     pit_share 0.15         # generated maps: share with a pit (cores face each other across it)
//     eval_every 50          # every N iterations: eval vs the frozen net (0: off)
//     eval_games 200         # games per eval (half on each side)
//     full_games 1           # 1: every iteration plays fresh games from round 0 to
//                            # their end (no cut, no critic bootstrap; ROUNDS is
//                            # ignored); 0: ROUNDS-round slices of running games
//
// No file: the current values are kept. A deleted line keeps its last value
// (except lr, which goes back to the schedule).
#pragma once
#include <algorithm>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include "../sim/florent_heads.hpp"

namespace florent_rl {

inline const char* HEAD_NAMES[NUM_HEAD_IDS] = {
    "core_spawn", "core_convert",
    "builder_mode", "builder_move", "builder_build_type", "builder_build_tile", "builder_build_dir",
    "builder_attack", "builder_heal", "builder_destroy",
    "gunner_mode", "gunner_fire", "gunner_rotate",
    "sentinel_mode", "sentinel_fire",
    "launcher_mode", "launcher_bot", "launcher_dest",
    "builder_msg"};

struct Knobs {
    float head_entropy[NUM_HEAD_IDS];
    double actor_lr;
    double critic_lr;
    int epochs;
    int game_rounds = 1000;
    int ore_radius = -1;       // max: each game draws a radius in ore_radius_min..ore_radius
    int ore_radius_min = -1;   // -1: always ore_radius
    float map_gen = 0.f;       // share of training games on generated maps
    int core_distance = -1;    // generated maps: max tiles between the cores; -1 random 7..21
    int core_distance_min = 4; // generated maps: min tiles between the cores
    float pit_share = 0.15f;   // generated maps: share with a pit
    float maze_share = 0.f, squeeze_share = 0.f;   // generated maps: long turning walls / wall lines with 1-tile gaps
    int eval_every = 50, eval_games = 200;
    bool full_games = false;   // each iteration: fresh games played to the end
    // start-state curriculum (neural_train): a share of new training games
    // starts from a saved mid-game state instead of round 0, each state played
    // snap_repeat times. Event states: a sentinel placed, a core under 60% HP,
    // an enemy builder next to a core, a Voltium harvester lost. Swing states:
    // the critic's value moved by >= swing_threshold over swing_window rounds;
    // the latest state kept at least swing_lookback rounds before it (states are
    // kept every snap_every rounds of every training game, ~0.5 MB each).
    float snap_event = 0.f, snap_swing = 0.f;   // old event / swing states: off (no longer read from the file)
    int snap_repeat = 1;
    float swing_threshold = 0.4f;
    int swing_window = 10, swing_lookback = 30, snap_every = 20;
    int snap_mb = 2000;        // the saved states' memory budget (oldest dropped first)
    // fresh_share: share of the game slots that always restart at round 0; the
    // others restart from a saved state (event / swing per snap_event / snap_swing,
    // else a random state, captured from training games with probability
    // snap_random_p every snap_every rounds), mirrored when snap_mirror
    float fresh_share = 1.f, snap_random_p = 0.f;   // random mid-game restarts: off (every game starts at round 0)
    bool snap_mirror = true;                        //   (saved states are mirrored: both sides start even)
    // Ti reward: ti_shaping * (this round's Ti collected by A - by B) / 1000 per
    // round (team A's view; B gets the negative), added to the +-1 result, never taken back
    float ti_shaping = 0.f;
    // builder slots (neural_train): builder_slots 1 at the start of a run turns them on
    // (8 builder models by spawn order, one learns per phase); slot_phase counted
    // iterations a phase (an iteration counts when the learning slot made >= slot_min
    // recorded decisions); slot_snap_p: chance to keep the state when a builder first
    // knows its slot; slot_snap_share: share of saved-state starts from the learning
    // slot's states. All but builder_slots apply live.
    bool builder_slots = false;
    bool turret_destruct = true;   // turret self-destruct decisions on / off (live)
    int slot_phase = 400, slot_min = 200;
    float slot_snap_p = 0.5f, slot_snap_share = 0.5f;
};

// Ore radius for one game: uniform in ore_radius_min..ore_radius (deterministic in
// seed); ore_radius < 0 keeps the map's ore, ore_radius_min < 0 means fixed.
inline int pick_ore_radius(const Knobs& k, uint64_t seed) {
    if (k.ore_radius < 0 || k.ore_radius_min < 0 || k.ore_radius_min >= k.ore_radius) return k.ore_radius;
    uint64_t z = seed + 0x9E3779B97F4A7C15ull;                  // splitmix64
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; z ^= z >> 31;
    return k.ore_radius_min + int(z % uint64_t(k.ore_radius - k.ore_radius_min + 1));
}

// Returns false if the file does not exist.
inline bool read_entropy_file(const std::string& path, Knobs& k) {
    std::ifstream f(path);
    if (!f) return false;
    std::string line, pending;
    auto set = [&](const std::string& key, double v) {
        if (key == "actor_lr") { k.actor_lr = v; return; }
        if (key == "critic_lr") { k.critic_lr = v; return; }
        if (key == "epochs") { k.epochs = std::clamp(int(v), 1, 8); return; }
        if (key == "game_rounds") { k.game_rounds = std::clamp(int(v), 1, 1000); return; }
        if (key == "ore_radius") { k.ore_radius = int(v); return; }
        if (key == "ore_radius_min") { k.ore_radius_min = int(v); return; }
        if (key == "core_distance_min") { k.core_distance_min = std::max(0, int(v)); return; }
        if (key == "map_gen") { k.map_gen = std::clamp(float(v), 0.f, 1.f); return; }
        if (key == "core_distance") { k.core_distance = int(v); return; }
        if (key == "pit_share") { k.pit_share = std::clamp(float(v), 0.f, 1.f); return; }
        if (key == "maze_share") { k.maze_share = std::clamp(float(v), 0.f, 1.f); return; }
        if (key == "squeeze_share") { k.squeeze_share = std::clamp(float(v), 0.f, 1.f); return; }
        if (key == "eval_every") { k.eval_every = std::max(0, int(v)); return; }
        if (key == "eval_games") { k.eval_games = std::max(2, int(v)); return; }
        if (key == "full_games") { k.full_games = v != 0; return; }
        if (key == "snap_repeat") { k.snap_repeat = std::clamp(int(v), 1, 64); return; }
        if (key == "snap_every") { k.snap_every = std::clamp(int(v), 1, 100); return; }
        if (key == "snap_mb") { k.snap_mb = std::max(0, int(v)); return; }
        if (key == "ti_shaping") { k.ti_shaping = std::max(0.f, float(v)); return; }
        if (key == "builder_slots") { k.builder_slots = v != 0; return; }
        if (key == "turret_destruct") { k.turret_destruct = v != 0; return; }
        if (key == "slot_phase") { k.slot_phase = std::max(1, int(v)); return; }
        if (key == "slot_min") { k.slot_min = std::max(0, int(v)); return; }
        if (key == "slot_snap_p") { k.slot_snap_p = std::clamp(float(v), 0.f, 1.f); return; }
        if (key == "slot_snap_share") { k.slot_snap_share = std::clamp(float(v), 0.f, 1.f); return; }
        for (int h = 0; h < NUM_HEAD_IDS; h++)
            if (key == HEAD_NAMES[h]) { k.head_entropy[h] = float(v); return; }
        std::cerr << "entropy_file: unknown field '" << key << "', ignored\n";
    };
    while (std::getline(f, line)) {
        auto hash = line.find('#');
        if (hash != std::string::npos) line.erase(hash);
        for (char& c : line) if (c == '=' || c == ',' || c == ':') c = ' ';
        std::istringstream ls(line);
        std::string tok;
        while (ls >> tok) {
            std::istringstream num(tok);
            double v;
            if (num >> v && num.eof()) {
                if (pending.empty()) std::cerr << "entropy_file: value " << tok << " without a name, ignored\n";
                else { set(pending, v); pending.clear(); }
            } else {
                if (!pending.empty()) std::cerr << "entropy_file: '" << pending << "' has no value, ignored\n";
                pending = tok;
            }
        }
    }
    if (!pending.empty()) std::cerr << "entropy_file: '" << pending << "' has no value, ignored\n";
    return true;
}

}  // namespace florent_rl
