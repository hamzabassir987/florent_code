#pragma once
#include "../../engine/src/fengine.hpp"
#include "florent_actions.hpp"
#include "florent_heads.hpp"
#include "../../engine/src/obs.hpp"
#include <string>
#include <unordered_map>

namespace florent_rl {
// The masks' target knowledge from a unit's memory (Targets, florent_heads.hpp):
// known enemy core / building tiles, own gunners + sentinels. As
// ObsMemory.targets() in bots/econ/encoder.py.
inline void targets_from_memory(const fe::ObsMemory& m, Targets& t) {
    t.core.clear(); t.bld.clear();
    for (int i = 0; i < m.W * m.H; i++) {
        if (m.bld_id[i] < 0 || m.bld_team[i] == m.team) continue;
        t.bld.push_back(i);
        if (m.bld_type[i] == fe::CORE) t.core.push_back(i);
    }
    t.own_turrets = m.own_count(fe::GUNNER) + m.own_count(fe::SENTINEL);
    t.terrain = m.terrain.data(); t.tw = m.W; t.th = m.H;
    t.own_vo_harvesters = 0;
    for (int i = 0; i < m.W * m.H; i++)
        if (m.bld_id[i] >= 0 && m.bld_team[i] == m.team && m.bld_type[i] == fe::HARVESTER && m.terrain[i] == fe::T_ORE_VO) t.own_vo_harvesters++;
}

// targets_from_memory and own_count(LAUNCHER) in one pass over the memory (the same results).
inline void targets_and_launchers(const fe::ObsMemory& m, Targets& t, int& own_launchers) {
    t.core.clear(); t.bld.clear();
    int turrets = 0, vo_harv = 0, launchers = 0;
    const int n = m.W * m.H;
    const int32_t* id = m.bld_id.data(); const int8_t* tm = m.bld_team.data(); const int8_t* ty = m.bld_type.data();
    for (int i = 0; i < n; i++) {
        if (id[i] < 0) continue;
        const int type = ty[i];
        if (tm[i] != m.team) {
            t.bld.push_back(i);
            if (type == fe::CORE) t.core.push_back(i);
            continue;
        }
        turrets += type == fe::GUNNER || type == fe::SENTINEL;
        launchers += type == fe::LAUNCHER;
        vo_harv += type == fe::HARVESTER && m.terrain[i] == fe::T_ORE_VO;
    }
    t.own_turrets = turrets; t.own_vo_harvesters = vo_harv;
    own_launchers = launchers;
    t.terrain = m.terrain.data(); t.tw = m.W; t.th = m.H;
}

struct Match {
    fe::Game game;
    std::string map_path;
    uint64_t seed=1;
    int critic_round=-1;
    std::vector<int32_t> critic_channels, critic_scalars;
    int critic_pk_round=-1;
    std::vector<uint32_t> critic_pk;      // round_critic_packed's row of critic_pk_round
    std::unordered_map<int, fe::ObsMemory> memories;
    // Training window: the actor's round input is round - win_start and its
    // rounds-left input (S_CLOCK) max_turns - round; the critic's round too.
    int win_start = 0;
    bool load(const std::string& path, uint64_t s);
    bool load_bytes(const std::string& map26, uint64_t s);   // a generated map (rl/sim/map_gen.hpp)
    void reset();
    bool round_critic();
    // The critic row of this round straight in neural_train's packed form
    // (entry = byte position << 8 | uint8 value, the nonzero bytes in order; the
    // same as packing encode_critic's channels) and critic_scalars (window
    // round). CRIT_CHECK=1: also checked against encode_critic.
    void round_critic_packed(std::vector<uint32_t>& pk);
    int terminal_reward(int team) const;
    std::vector<int> acting_units() const;
    int act(int entity, const Candidate& c);
    void actor_observation(int entity, std::vector<float>& out);
    void observe(int entity);            // update this unit's fog memory (every turn it runs)
    void encode_only(int entity, std::vector<float>& out);   // encode without updating
    // Encode without updating, straight into the trainer's compact input:
    // spatial clamped to 0..255 (uint8), scalars to the int16 range (the same
    // values as encode_only followed by a float clamp). Returns the number of
    // spatial values that had to be clamped.
    long encode_compact(int entity, uint8_t* sp, int16_t* sc);
    std::vector<int32_t> enc_ch, enc_sc;   // encoder scratch (reused)
    // A copy to resume later (neural_train's start-state curriculum): the engine,
    // every unit's fog memory and the team bus; scratch buffers dropped.
    Match snapshot() const;
    // The same state made even: `side`'s units, buildings and resources kept,
    // the other side's replaced by their mirror image (the map's symmetry);
    // fresh memories for every unit, both teams knowing the terrain `side`'s
    // units knew (mirrored), the team stores cleared. clone_first: the mirror
    // images act before their originals (turn order), else after.
    Match mirrored(int side, bool clone_first) const;
    size_t approx_bytes() const;           // heap held by a snapshot (estimate)
};
}
