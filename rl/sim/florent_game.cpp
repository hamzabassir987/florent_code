#include "florent_game.hpp"
namespace florent_rl {
bool Match::load(const std::string& p,uint64_t s){ map_path=p; seed=s; return game.load_map(p); }
bool Match::load_bytes(const std::string& b,uint64_t s){ map_path="(generated)"; seed=s; return game.load_map_bytes(reinterpret_cast<const uint8_t*>(b.data()), b.size()); }
void Match::reset(){ game.reset(seed); memories.clear(); critic_round=-1; }
std::vector<int> Match::acting_units() const { return game.turn_order(); }
bool Match::round_critic(){ if(critic_round==game.round) return false; fe::encode_critic(game,critic_channels,critic_scalars); critic_round=game.round; return true; }
int Match::terminal_reward(int team) const { if(!game.over || game.winner<0) return 0; return game.winner==team ? 1 : -1; }
int Match::act(int entity,const Candidate& c){
    const int r = apply_candidate(game,entity,c);
    // the core just spawned a builder: its next report carries the spawn bit (team bus)
    if (r == fe::OK && c.kind == ActionKind::Spawn) { auto it = memories.find(entity); if (it != memories.end()) it->second.spawned_now = true; }
    return r;
}
void Match::observe(int entity) {
    if (!memories.count(entity)) { fe::ObsMemory m; m.init(game, game.ents[entity].team); memories.emplace(entity, std::move(m)); }
    fe::ObsMemory& mem = memories.at(entity);
    // team report bus (as bots/econ/encoder.py): merge the store snapshot, see, post one report
    const int team = game.ents[entity].team;
    mem.merge_store(game.teams[team].store.data(), game.round);
    mem.update(game, entity);
    std::vector<std::pair<int, uint32_t>> writes;
    mem.next_reports(uint64_t(uint32_t(game.ents[entity].id)), game.round, writes);
    for (auto& [slot, w] : writes) game.write_store(team, slot, int64_t(w));
}
void Match::encode_only(int entity, std::vector<float>& out) {
    auto& mem=memories.at(entity);
    std::vector<int32_t> ch, sc; fe::encode_actor(game, mem, entity, ch, sc);
    out.resize(ch.size()+sc.size()); for(size_t i=0;i<ch.size();++i) out[i]=static_cast<float>(ch[i]);
    for(size_t i=0;i<sc.size();++i) out[ch.size()+i]=static_cast<float>(sc[i]);
}
long Match::encode_compact(int entity, uint8_t* sp, int16_t* sc) {
    fe::encode_actor(game, memories.at(entity), entity, enc_ch, enc_sc);
    // branch-free (vectorized): clamp to 0..255, count the values outside
    const int32_t* c = enc_ch.data();
    int32_t oob32 = 0;
    for (int i = 0; i < fe::ACTOR_SPATIAL; i++) {
        const int32_t v = c[i];
        oob32 += int32_t(uint32_t(v) > 255u);
        sp[i] = uint8_t(v < 0 ? 0 : (v > 255 ? 255 : v));
    }
    const long oob = oob32;
    for (int i = 0; i < fe::ACTOR_SCALARS; i++) {
        int32_t v = enc_sc[i];
        sc[i] = int16_t(v < -32768 ? -32768 : v > 32767 ? 32767 : v);
    }
    return oob;
}
void Match::actor_observation(int entity, std::vector<float>& out) {
    if (!memories.count(entity)) { fe::ObsMemory m; m.init(game, game.ents[entity].team); memories.emplace(entity, std::move(m)); }
    auto& mem=memories.at(entity); mem.update(game, entity);
    std::vector<int32_t> ch, sc; fe::encode_actor(game, mem, entity, ch, sc);
    out.resize(ch.size()+sc.size()); for(size_t i=0;i<ch.size();++i) out[i]=static_cast<float>(ch[i]);
    for(size_t i=0;i<sc.size();++i) out[ch.size()+i]=static_cast<float>(sc[i]);
}

Match Match::snapshot() const {
    Match c;
    c.game = game; c.map_path = map_path; c.seed = seed;
    // dead units never act again: their memories are not needed to resume
    for (const auto& kv : memories)
        if (kv.first >= 0 && kv.first < int(game.ents.size()) && game.ents[kv.first].alive) c.memories.emplace(kv.first, kv.second);
    c.critic_round = -1;                   // recompute on resume
    return c;
}

size_t Match::approx_bytes() const {
    auto vb = [](const auto& v) { return v.capacity() * sizeof(v[0]); };
    size_t b = sizeof(Match) + vb(game.env) + vb(game.ents) + vb(game.bld) + vb(game.bot) + vb(game.last_moves)
               + game.edge_last.size() * 32 + game.used_ids.size() * 16;
    for (const auto& kv : memories) {
        const fe::ObsMemory& m = kv.second;
        b += sizeof(fe::ObsMemory) + 48 + vb(m.terrain) + vb(m.bld_id) + vb(m.bld_type) + vb(m.bld_team) + vb(m.bot_id) + vb(m.bot_team)
             + vb(m.seen_round) + vb(m.visit_round) + vb(m.bld_dir) + vb(m.bld_hp) + vb(m.bot_dir) + vb(m.bot_hp)
             + vb(m.attr_seen_round) + vb(m.hit_round) + vb(m.emine) + vb(m.snap_ore) + vb(m.rep_bot_tile) + vb(m.rep_bot_round)
             + m.snap.size() * 40;
        for (const auto& q : m.bus_q) b += vb(q);
    }
    return b;
}
}
