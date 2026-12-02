// Factorized action heads (checkpoint ABI). Mirrored exactly by
// bots/econ/heads.py; rl/tests/heads_parity.py checks both against each other.
//
// Each acting type has a "mode" head plus sub-heads that participate only for
// the chosen mode. Every head is its own categorical distribution with its own
// legal mask (masks of later heads are conditional on earlier choices). PPO
// stores one record per participating head (head id, mask, choice, old logp).
#pragma once
#include <cstdint>
#include <functional>
#include <vector>

#include "florent_actions.hpp"

namespace florent_rl {

enum HeadId : int {
    // core: both heads every turn (convert does not use the action cooldown)
    HC_SPAWN = 0,      // 13: none + 12 ring tiles
    HC_CONVERT,        // 5: none, 10%, 25%, 50%, 100% of current Voltium
    // builder
    HB_MODE,           // 6: wait, move, build, attack, heal, destroy
    HB_MOVE,           // 4: N E S W
    HB_BTYPE,          // 9: CONVEYOR SPLITTER HARVESTER GUNNER SENTINEL LAUNCHER SPIKE BARRIER MINE
    HB_BTILE,          // 4: adjacent N E S W
    HB_BDIR,           // 8: N NE E SE S SW W NW (directional building types only)
    HB_ATTACK,         // 4: adjacent N E S W
    HB_HEAL,           // 4
    HB_DESTROY,        // 4
    // gunner
    HG_MODE,           // 3: wait, fire, rotate
    HG_FIRE,           // 5: steps 1..5 along the facing line
    HG_ROTATE,         // 8
    // sentinel
    HS_MODE,           // 2: wait, fire
    HS_FIRE,           // 5
    // launcher
    HL_MODE,           // 2: wait, launch
    HL_BOT,            // 8: neighbours, row-major over dy, dx in [-1, 1]
    HL_DEST,           // 120: row-major over dy, dx in [-5, 5], centre excluded
    HB_MSG,            // 10: the builder's intention, one of MSG_BITS, chosen every MSG_PERIOD rounds
    NUM_HEAD_IDS
};

constexpr int HEAD_SIZE[NUM_HEAD_IDS] = {13, 5, 6, 4, 9, 4, 8, 4, 4, 4, 3, 5, 8, 2, 5, 2, 8, 120, 10};

// Policy (model) per acting type, and the heads each policy owns, in logit order.
enum PolicyId : int { P_CORE = 0, P_BUILDER, P_GUNNER, P_SENTINEL, P_LAUNCHER, NUM_POLICIES };
const std::vector<int>& policy_heads(int policy);
int policy_logit_count(int policy);
int head_offset(int policy, int head);          // offset of a head inside its policy's logit row
int policy_of_type(int type);                   // -1: no learned policy (spike: deterministic; buildings)

extern const int BUILD_ORDER[9];                // engine Type per HB_BTYPE index
extern const int CARD4[4];                      // N E S W (engine Dir)
extern const int CONVERT_TENTHS[5];             // 0 = none, then 1, 2.5, 5, 10 tenths (x10: 0,10,25,50,100 %)

struct HeadRecord {
    int head = 0, choice = 0;
    std::vector<uint8_t> mask;
    float logp = 0.f;
};

struct Decision {
    std::vector<Candidate> actions;             // executed in order (core: spawn then convert)
    std::vector<HeadRecord> records;            // participating heads
};

// Chooses one entry of a head. Gets the head's logits (HEAD_SIZE entries) and
// legal mask; returns the index and writes its log-probability under the
// masked softmax.
using Chooser = std::function<int(int head, const float* logits, const std::vector<uint8_t>& mask, float& logp)>;

// Conveyor planner mask (docs/rl-layout.md): plan4[i] is the planned conveyor
// direction (Dir code, 0 none) of the builder's i-th adjacent tile (CARD4
// order N E S W), read from the actor observation's path channel. With a plan,
// a conveyor / splitter may be built only on a planned tile, facing its planned
// direction. nullptr: no planner restriction.
void plan4_from_obs(const int32_t* spatial, int8_t plan4[4]);
void plan4_from_obs(const float* spatial, int8_t plan4[4]);
void plan4_from_obs(const uint8_t* spatial, int8_t plan4[4]);

// Launcher cap: a builder may build a launcher only while the team has fewer
// than MAX_LAUNCHERS (own launchers in the unit's memory, shared by the team
// report bus). own_launchers < 0: no cap.
constexpr int MAX_LAUNCHERS = 3;

// What the unit knows about targets (from its memory, docs/masks.md):
//  * sentinel: may be built only facing a line (5 straight / 4 diagonal) that
//    reaches a known enemy core tile;
//  * gunner: only facing a line (3 / 2) whose first known enemy building comes
//    before any wall;
//  * core convert: only while we own a gunner or sentinel (the ammo users).
// nullptr: none of these restrictions.
struct Targets {   // (fill with targets_from_memory, rl/sim/florent_game.hpp)
    std::vector<int> core;      // known enemy core tiles (y * W + x)
    std::vector<int> bld;       // known enemy building tiles (core included)
    int own_turrets = 0;        // own gunners + sentinels known
    int own_vo_harvesters = 0;  // own harvesters known on Voltium ore (sentinels need ammo: built only while > 0)
    const uint8_t* terrain = nullptr;   // the unit's remembered terrain (fe::ObsTerrain codes), W x H
    int tw = 0, th = 0;
};

// A launcher at (lx, ly) throws across terrain a builder cannot walk (kept: not destroyable)
bool crossing_launcher(int lx, int ly, const Targets* tg);

// Turret self-destruct (spikes, launchers; any unit may self-destruct, checked in
// fcode): every DESTRUCT_PERIOD rounds ((round + id) % 5 == 0) an idle launcher (no
// own builder on its 8 neighbours; never the one on a pit's edge), or a
// spike with no visible enemy within 2 tiles (not on its first turn), asks the
// turret network (the gunner policy, P_GUNNER: gunners are not built) whether to
// self-destruct: head HG_MODE with only {0 keep, 1 self-destruct} legal.
constexpr int DESTRUCT_PERIOD = 5;
bool destruct_turn(const fe::Game& g, int actor, bool first_turn);
extern bool g_turret_destruct;   // false: no turret ever self-destructs (entropy_file turret_destruct)
Decision decide_destruct(const float* gunner_logits, const Chooser& choose);

// Does the unit have any legal action besides waiting? (if not: no forward)
bool has_choice(const fe::Game& g, int actor, const int8_t* plan4 = nullptr, int own_launchers = -1, const Targets* tg = nullptr);

// Deterministic spike rule: fire at the first neighbour (row-major) holding a
// visible enemy entity if the spike can fire; else wait.
// Spikes are scripted: on their first turn they fire once (clears hidden enemy
// mines around them), then only at a visible enemy. Same in bots/econ/heads.py.
bool spike_action(const fe::Game& g, int actor, Candidate& out, bool first_turn = false);

// Sentinel gate: a builder that can build a sentinel aimed at a known enemy core
// tile (tg needed) asks the sentinel gate first: sentinel_gate() finds that build
// (the first legal tile / direction), decide_gate() runs the 2-option head
// (HS_MODE: 0 no, 1 place) on the gate logits (teacher: the P_SENTINEL network on
// the builder's observation; student: the builder's merged gate head). "No":
// the builder decodes normally (its heads never offer a sentinel). Same in heads.py.
bool sentinel_gate(const fe::Game& g, int actor, const int8_t* plan4, int own_launchers, const Targets* tg, Candidate& build);
Decision decide_gate(const float* gate_logits, const Chooser& choose, const Candidate& build);

// Builder intention (docs/team-memory.md): on its turns where (round + entity
// id) % MSG_PERIOD == 0 a builder chooses one of 10 intentions (head HB_MSG)
// from its builder logit row; msg = 1 << choice (one-hot over the 10 message
// bits, 0 = none chosen yet) rides on its position posts and is shown to
// teammates (actor input C_MSG). Same in heads.py.
bool msg_turn(int round, int entity_id);
Decision decide_msg(const float* builder_logits, const Chooser& choose, uint16_t& msg);
}  // namespace florent_rl
namespace fe { struct ObsMemory; }
namespace florent_rl {
// One turn of a learned unit: decide() (skipped when msg_only: the builder has no
// other choice, only its intention), then on a builder's intention turn the 10
// intention bits from the same logit row (records appended; mem->my_msg set when
// mem != nullptr). A unit needs a forward when has_choice() or it is a builder on
// its intention turn (needs_forward). Same in heads.py (decide_turn).
bool needs_forward(const fe::Game& g, int actor, bool has_choice);
Decision decide_turn(const fe::Game& g, int actor, const float* logits, const Chooser& choose, const int8_t* plan4,
                     int own_launchers, const Targets* tg, fe::ObsMemory* mem, bool msg_only = false);

// Conveyors / splitters grow only from the ends of a line: a tile may take one
// only if the tile it faces holds our core / conveyor / splitter (core end), or
// a neighbour holds ore with no building or our harvester, or our conveyor /
// splitter facing this tile (resource end). As seen by unit a. Same in heads.py.
bool conveyor_end_ok(const fe::Game& g, int a, int x, int y, int dir);

// Decode one turn. `logits` is this unit's policy logit row (policy_logit_count).
// Pit maps (pit at most 2 wide, a thrown builder survives): a builder next to
// a free tile on the pit's edge builds a launcher there when the team has no
// launcher (own_launchers == 0); a scripted turn, nothing recorded.
Decision decide(const fe::Game& g, int actor, const float* logits, const Chooser& choose, const int8_t* plan4 = nullptr,
               int own_launchers = -1, const Targets* tg = nullptr);

// Masked log-softmax helpers (shared by sampling and argmax).
int argmax_choice(const float* logits, const std::vector<uint8_t>& mask, float& logp);
float masked_logp(const float* logits, const std::vector<uint8_t>& mask, int choice);

}  // namespace florent_rl
