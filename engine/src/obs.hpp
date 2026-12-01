// Observation encoder.
//
// Two observations are defined here:
//
//  * the ACTOR observation: a 17x17 patch centred on the acting unit, built
//    only from information that unit's controller is allowed to see (fog of
//    war), plus "edge rays" that summarise what lies beyond the patch in the
//    direction of every boundary cell. This is what the deployed Python bot
//    computes, so the C++ and Python versions must agree bit for bit
//    (engine/tools/obs_parity.py checks that).
//
//  * the CRITIC observation: the whole board at native resolution, without
//    fog. Training only; never deployed. Computed once per round, not once
//    per unit.
#pragma once
#include <cstdint>
#include <set>
#include <utility>
#include <vector>

#include <array>

#include "fengine.hpp"

namespace fe {

// ---------------------------------------------------------------- actor
constexpr int PATCH = 17;
constexpr int HALF = PATCH / 2;      // 8
constexpr int RAY_LEN = 32;          // max tiles a ray walks

// terrain codes kept in per-unit memory (0 = never seen)
enum ObsTerrain : uint8_t { T_UNKNOWN = 0, T_EMPTY, T_WALL, T_ORE_TI, T_ORE_VO, T_VOID };

constexpr int CH_TERRAIN = 6;        // empty, wall, ore_ti, ore_vo, void, unknown
constexpr int CH_OWN = 11;           // own entity one-hot, index = Type
constexpr int CH_ENEMY = 10;         // enemy entity one-hot, index = Type (mine omitted)
constexpr int CH_OCC = 2;            // own / enemy builder bot on the tile
constexpr int CH_STALE = 1;          // rounds since last seen (0 = visible now), cap 255
constexpr int CH_VISIT = 1;          // rounds since last observed builder presence
constexpr int CH_ATTR_STALE = 2;     // age of remembered building / bot attributes, cap 255
constexpr int CH_DIR = 9;            // building direction one-hot: centre, then compass directions
constexpr int CH_HP = 2;             // remembered building / builder HP percentage
constexpr int CH_THREAT = 4;         // own/enemy remembered turret reach: possible / confirmed
constexpr int CH_RAY = 11;           // ray aggregates, written on boundary cells only
constexpr int CH_PATH = 1;           // builders only: planned conveyor cell, value = conveyor direction (Dir 1..8), 0 none
constexpr int CH_HIT = 1;            // rounds since a unit / building on the tile was seen losing HP, cap HIT_CAP (= never)
constexpr int HIT_CAP = 10;
constexpr int CH_MINE = 1;           // known hidden enemy mine (detected by a builder's attack probe, or reported): 1
// v2 inputs (docs/obs.md):
constexpr int CH_ROUTE = 1;          // builders only, planned conveyor cells: 1 still to build, 2 our conveyor / splitter there, 3 broken (ours died there)
constexpr int CH_NEED = 1;           // builders only: conveyors still missing from this planned cell to the core (on an ore source: for its line), cap NEED_CAP
constexpr int NEED_CAP = 63;
constexpr int CH_ECORE = 1;          // enemy core: 2 known (seen, reported or deduced), 1 a candidate (mirror of our core under a symmetry still possible)
constexpr int MSG_BITS = 10;         // a builder's intention (10 bits, chosen every MSG_PERIOD rounds)
constexpr int MSG_PERIOD = 5;
constexpr int CH_MSG = MSG_BITS;     // our builders' intentions at their remembered positions (one channel per bit)
constexpr int CH_WALK = 1;           // builders only: walking steps from the builder to each cell of the patch + 1, inside the patch (0: not reachable there), cap 255
constexpr int ACTOR_CH = CH_TERRAIN + CH_OWN + CH_ENEMY + CH_OCC + CH_STALE + CH_VISIT + CH_ATTR_STALE + CH_DIR + CH_HP + CH_THREAT + CH_RAY + CH_PATH + CH_HIT + CH_MINE
                         + CH_ROUTE + CH_NEED + CH_ECORE + CH_MSG + CH_WALK;  // 76
constexpr int ACTOR_SPATIAL = ACTOR_CH * PATCH * PATCH;
// 40 base scalars, then the team's current price of each buildable type
// (controller get_*_cost(), in ACTOR_COST_TYPES order)
constexpr int ACTOR_COSTS = 40;
// v2 scalars after the 10 prices:
constexpr int S_CLOCK = 50;          // rounds left in the training window (the encoder writes 0; the trainer / bot set it with the round, scalar 9)
constexpr int S_NAV = 51;            // 3 targets x (walking distance, cap 254 / 255 none; then 4 flags: a step N / E / S / W gets closer)
constexpr int NAV_TARGETS = 3;       //   free ore, our core, the enemy core (known, else its candidates)
constexpr int S_ECORE_KNOWN = S_NAV + 5 * NAV_TARGETS;   // 66: the enemy core is known (1) or only candidates (0)
constexpr int S_ECON = S_ECORE_KNOWN + 1;                // 67: own harvesters known, of them connected to the core, broken route cells
constexpr int S_MYMSG = S_ECON + 3;                      // 70: this builder's current intention, one scalar per bit
constexpr int ACTOR_SCALARS = S_MYMSG + MSG_BITS;        // 80

constexpr int C_TERRAIN = 0;
constexpr int C_OWN = C_TERRAIN + CH_TERRAIN;
constexpr int C_ENEMY = C_OWN + CH_OWN;
constexpr int C_OCC = C_ENEMY + CH_ENEMY;
constexpr int C_STALE = C_OCC + CH_OCC;
constexpr int C_VISIT = C_STALE + CH_STALE;
constexpr int C_ATTR_STALE = C_VISIT + CH_VISIT;
constexpr int C_DIR = C_ATTR_STALE + CH_ATTR_STALE;
constexpr int C_HP = C_DIR + CH_DIR;
constexpr int C_THREAT = C_HP + CH_HP;
constexpr int C_RAY = C_THREAT + CH_THREAT;
constexpr int C_PATH = C_RAY + CH_RAY;
constexpr int C_HIT = C_PATH + CH_PATH;
constexpr int C_MINE = C_HIT + CH_HIT;
constexpr int C_ROUTE = C_MINE + CH_MINE;     // 62
constexpr int C_NEED = C_ROUTE + CH_ROUTE;    // 63
constexpr int C_ECORE = C_NEED + CH_NEED;     // 64
constexpr int C_MSG = C_ECORE + CH_ECORE;     // 65..74
constexpr int C_WALK = C_MSG + CH_MSG;        // 75
constexpr int LINE_CAP = 4;          // conveyor planner: harvesters per line into the core

// report-bus parameters (experiments: rl/tests/bus_stats.cpp); defaults = deployed
struct BusConfig {
    int refresh = 4;              // builder groups: a delivered item is due again after this many rounds
    int refresh_facts = 16;       // ore / buildings: the same (chosen with bus_stats)
    int refresh_gate = 4;         // ore / buildings: a refresh (non-fresh item) only on rounds where (id + round) % gate == 0
    int spawn_cooldown = 4;       // a unit reacts to the spawn bit at most once per this many rounds
    int quiet_after = 40;         // builders spawned after this round ...
    int quiet_rounds = 4;         // ... write nothing for their first rounds
    int enemy_bot_ttl = 10;       // reported enemy builders are forgotten after this many rounds
    bool use_pit = true, use_enemy_core = true;   // symmetry from the pit / a known enemy core
};
extern BusConfig g_bus;

// Team store layout (slot groups; the group tells what a slot holds):
constexpr int BUS_GROUPS = 5;
enum BusGroup { G_MYB = 0,    // slots 0..3: our builders' positions (+ the core's status, tag 63)
                G_EB,         // slots 4..5: enemy builder sightings (with the round)
                G_ORE,        // slots 6..9: ore clusters
                G_EATK,       // slots 10..13: enemy attacking buildings (core, gunner, sentinel, launcher, spike)
                G_MINE };     // slots 14..15: our buildings (launcher, spike, gunner, sentinel, mine, harvester; code 6: a conveyor / splitter died)
constexpr int BUS_BASE[BUS_GROUPS] = {0, 4, 6, 10, 14}, BUS_SIZE[BUS_GROUPS] = {4, 2, 4, 4, 2};

// encode_actor_fast's per-memory cache (obs.cpp): the conveyor planner's and
// the nav fields' results, with the exact inputs they were computed from. A
// copy of the memory starts with an empty cache (snapshots stay small and no
// two memories share one).
struct EncCache;
struct EncCacheHolder {
    EncCache* p = nullptr;
    EncCacheHolder() = default;
    EncCacheHolder(const EncCacheHolder&) {}
    EncCacheHolder(EncCacheHolder&& o) noexcept : p(o.p) { o.p = nullptr; }
    EncCacheHolder& operator=(const EncCacheHolder&) { reset(); return *this; }
    EncCacheHolder& operator=(EncCacheHolder&& o) noexcept { if (this != &o) { reset(); p = o.p; o.p = nullptr; } return *this; }
    ~EncCacheHolder() { reset(); }
    void reset();
};

// per-unit fog memory (one instance per unit)
struct ObsMemory {
    int W = 0, H = 0, team = 0;
    std::vector<uint8_t> terrain;       // ObsTerrain
    std::vector<int32_t> bld_id;        // remembered building, -1 = none
    std::vector<int8_t> bld_type;       // Type, when bld_id >= 0
    std::vector<int8_t> bld_team;
    std::vector<int32_t> bot_id;        // remembered builder bot, -1 = none
    std::vector<int8_t> bot_team;
    std::vector<int32_t> seen_round;    // last round in vision, -1 = never
    std::vector<int32_t> visit_round;   // last observed round with a builder on tile, -1 = never
    std::vector<int8_t> bld_dir;        // last observed direction, -1 = unavailable/centre
    std::vector<int16_t> bld_hp;        // last observed HP percentage
    std::vector<int8_t> bot_dir;
    std::vector<int16_t> bot_hp;
    std::vector<int32_t> attr_seen_round; // last round entity attributes were observed
    std::vector<int32_t> hit_round;     // last round the building / builder on the tile was seen losing HP, -1 never
    // known hidden enemy mines: a builder that can still act (off cooldown,
    // team Ti >= 2) probes its 4 neighbours at the start of its turn: an attack
    // is legal on a tile with no visible building only if a hidden enemy mine is
    // there (official can_fire; checked in fcode). Shared on the bus (G_EATK, code 5).
    std::vector<uint8_t> emine;
    // our conveyor / splitter seen gone (or reported dead) on a tile; cleared when
    // one of ours is seen there again
    std::vector<uint8_t> conv_lost;
    // our builders' intentions by tag (id % 63), from their position posts
    // (bus G_MYB), and this unit's own current intention (builders; set by the
    // policy every MSG_PERIOD rounds, see heads)
    std::array<uint16_t, 64> tag_msg{};
    uint16_t my_msg = 0;

    // ---- team report bus (the 16-slot team store; docs/team-memory.md).
    // Each turn a unit: merge_store (apply the snapshot), update (own vision;
    // refreshes its send queues, checks what was delivered), then next_reports
    // (at most one write per slot group; the caller writes them). Identical in
    // bots/econ/encoder.py, checked by engine/tools/obs_parity.py.
    struct BusItem {
        uint32_t key = 0;          // identity inside its group
        uint32_t word = 0;         // report content (without the symmetry / spawn bits)
        int due = 0;               // round it should be (re)sent from
        int sent = -1;             // round it was last written, -1 not awaiting a check
        bool fresh = true;         // never seen delivered yet
        bool remove = false;       // a removal: dropped once delivered
        uint32_t sent_word = 0;    // what was written (the delivery check)
        int anchor = -1;           // builder groups: tile at the last delivered post
    };
    std::vector<BusItem> bus_q[BUS_GROUPS];
    // the last snapshot's report contents (per group: group << 28 | content); a
    // set of at most 16 values (one per store slot), kept flat
    struct SnapSet {
        uint32_t v[16]; int n = 0;
        void clear() { n = 0; }
        void insert(uint32_t x) { for (int i = 0; i < n; i++) if (v[i] == x) return; v[n++] = x; }
        size_t count(uint32_t x) const { for (int i = 0; i < n; i++) if (v[i] == x) return 1; return 0; }
        size_t size() const { return size_t(n); }
    } snap;
    std::vector<uint8_t> snap_ore;         // the last snapshot's ore coverage per tile (bit 0 Ti, bit 1 Vo)
    uint16_t snap_ore_t[64]; int snap_ore_n = 0;   // the tiles set in snap_ore (cleared at the next merge)
    // prefetch the per-tile memory of the window of half-size `half` around (cx, cy)
    // and the tiles the team store's reports name (a turn's first touches)
    void prefetch_turn(int cx, int cy, int half, const int64_t* store16) const;
    std::vector<int32_t> rep_bot_tile;     // builder tag (team * 64 + tag) -> tile of its reported position, -1
    std::vector<int32_t> rep_bot_round;    //   and the round it was reported at
    int born = -1;                         // round of this unit's first turn
    int last_spawn_react = -1000;          // round this unit last reacted to a spawn bit
    bool snap_spawn = false;               // the last snapshot carried a spawn bit
    int core_alarm_round = -1;             // latest round our core raised the alarm (reported), -1 never
    // the core's own status (its unit only)
    int last_hp = -1;                      // its HP at its previous turn
    bool spawned_now = false;              // it spawned a builder (set by the caller after the action)
    bool is_builder = false;
    // builder slots (spawn order): the core numbers its spawns (k-th spawn: slot k % 8) and
    // announces each on its next core report (slot + the spawn tile's offset from the core);
    // the new builder takes the announcement that matches its first tile
    int spawn_count = 0, last_spawn_slot = -1, last_spawn_off = -1;   // the core's (set by the caller on a spawn)
    int pend_slot[4], pend_off[4], pend_left[4], pend_n = 0;          // the core: pending announcements (3 sends each, in turn)
    int ann_left = 0;                                                  // the core: pending announcements left (pend_n > 0)
    int my_slot = -1, born_tile = -1;                                  // a builder's: its slot (-1 not known yet), first tile
    struct Ann { int slot, off, round, core; };
    Ann ann[8]; int ann_n = 0;                                        // recent announcements read (merge_store)
    // the core: record a spawn on (x, y) (call after a successful spawn)
    void note_spawn(int core_x, int core_y, int x, int y) {
        last_spawn_slot = spawn_count++ % 8;
        const int dx = x - core_x, dy = y - core_y;
        last_spawn_off = (dx >= -1 && dx <= 2 && dy >= -1 && dy <= 2) ? (dx + 1) + 4 * (dy + 1) : -1;
        spawned_now = true;
        if (last_spawn_off >= 0) {         // repeated on 3 core turns (a single word can be overwritten)
            if (pend_n == 4) { for (int k = 1; k < 4; k++) { pend_slot[k - 1] = pend_slot[k]; pend_off[k - 1] = pend_off[k]; pend_left[k - 1] = pend_left[k]; } pend_n = 3; }
            pend_slot[pend_n] = last_spawn_slot; pend_off[pend_n] = last_spawn_off; pend_left[pend_n] = 2; pend_n++;
        }
        ann_left = pend_n;
    }
    void merge_store(const int64_t* store16, int round);
    // the reports to write this turn: (slot, word) pairs, at most one per group
    void next_reports(uint64_t unit_id, int round, std::vector<std::pair<int, uint32_t>>& out);
    // A turret about to self-destruct: the one G_MINE removal word for its own tile
    // (every teammate's merge_store drops it from memory), written straight to a
    // store slot (its queue dies with it). Also clears the tile here. False: not a
    // reported type (launcher, spike, ...).
    bool gone_report(uint64_t unit_id, int round, int x, int y, int type, std::pair<int, uint32_t>& out);
    int own_count(int type) const;          // own buildings of a type in memory (seen or reported)
    uint32_t extra_bits() const;            // symmetry bits carried by every report
    // map symmetry (0: 180 rotation, 1: mirror x, 2: mirror y): candidates
    // still consistent with the known terrain (or adopted from a teammate's
    // report); once one is left, known tiles are mirrored and the enemy core is
    // placed on the mirror of ours.
    uint8_t sym_alive = 7;
    int sym = -1;
    int mirror(int t, int s) const;
    void learn_terrain(int t);
    void learn_passable(int t);   // a reported unit stands on t
    std::vector<uint8_t> stood;   // a reported unit / building stood here (so not wall / void)
    void resolve_symmetry();

    void init(const Game& g, int team_);
    // Conveyor plan from this memory (see plan_paths in obs.cpp): per tile the
    // planned conveyor direction (Dir N/E/S/W), 0 = not on a planned path.
    // src_best (optional): per ore tile with a planned line, the line's first cell (else -1)
    void plan_paths(std::vector<int8_t>& plan, std::vector<int>* src_best = nullptr) const;
    // Route inputs (obs.cpp route_info): per tile the route state (CH_ROUTE) and
    // conveyors still missing (CH_NEED), and the economy scalars.
    void route_info(std::vector<int8_t>& plan, std::vector<uint8_t>& route, std::vector<uint8_t>& need,
                    int& harv_known, int& harv_connected, int& broken) const;
    // Enemy core tiles: 2 known, 1 candidate (CH_ECORE); returns whether one is known.
    bool enemy_core_tiles(std::vector<uint8_t>& ec) const;
    // Walking distance to the targets (S_NAV) from every tile; -1 unreachable.
    void nav_field(int target, const std::vector<uint8_t>& ec, std::vector<int>& dist) const;
    void update(const Game& g, int actor);
    // the core's status inputs (its own turn): HP now, enemy in view
    bool core_alarm_now = false;
    mutable EncCacheHolder enc_cache;   // encode_actor_fast only
};

// flat int32 buffer; channel-major, index = channel * PATCH*PATCH + (dy+HALF)*PATCH + (dx+HALF)
void encode_actor(const Game& g, const ObsMemory& m, int actor,
                  std::vector<int32_t>& ch, std::vector<int32_t>& scalars);
// The same observation, written straight into the trainer's compact form:
// sp[ACTOR_SPATIAL] = each channel value clamped to 0..255, scalars[ACTOR_SCALARS]
// as encode_actor; returns how many spatial values were outside 0..255.
// Bit-identical to encode_actor + clamp (rl/tests/encode_parity.cpp); faster:
// the conveyor planner and nav fields are cached per memory (recomputed only
// when their inputs changed) and computed with bitboard BFS.
long encode_actor_fast(const Game& g, const ObsMemory& m, int actor, uint8_t* sp, int32_t* scalars);

// ---------------------------------------------------------------- critic
constexpr int CRITIC_PAD = 48;       // maps up to 48x48; larger ones are clipped
constexpr int CC_TERRAIN = 5;        // empty, wall, ore_ti, ore_vo, void
constexpr int CC_OWN = 11;           // own (team 0 of the encoder call) entity one-hot
constexpr int CC_ENEMY = 11;
constexpr int CC_OCC = 2;            // builder bots
// entity state on its tile (the critic sees every entity, hidden mines included):
// building HP %, builder HP %, building direction (0..8), building cooldown
// (turret / launcher / spike action cooldown, harvester output timer), builder
// action / move cooldown, the resource a conveyor / splitter holds (Res code)
constexpr int CC_STATE = 7;
constexpr int CC_BHP = CC_TERRAIN + CC_OWN + CC_ENEMY + CC_OCC;   // 29: first state channel
constexpr int CRITIC_CH = CC_BHP + CC_STATE;                       // 36
constexpr int CRITIC_SPATIAL = CRITIC_CH * CRITIC_PAD * CRITIC_PAD;
// round, 5 per team (Ti, Vo, ammo, scale, units), entity counts per team and
// type, then what decides a game at the round limit: rounds left, Ti / Vo
// collected per team, and the A - B differences of Ti collected and Ti stored.
constexpr int CRITIC_EXTRA = 7;
constexpr int CRITIC_BASE = 1 + 10 + 2 * NTYPES;   // first of the CRITIC_EXTRA scalars
// then each team's core HP (0 once destroyed)
constexpr int CRITIC_CORE_HP = CRITIC_BASE + CRITIC_EXTRA;
constexpr int CRITIC_SCALARS = CRITIC_CORE_HP + 2;

void encode_critic(const Game& g, std::vector<int32_t>& ch, std::vector<int32_t>& scalars);
// encode_critic's board as packed entries (byte position << 8 | uint8(value),
// the nonzero ones, by position) and its scalars.
void encode_critic_packed(const Game& g, std::vector<uint32_t>& pk, std::vector<int32_t>& scalars);

}  // namespace fe
