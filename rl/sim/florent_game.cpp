#include "florent_game.hpp"
#include "../../engine/src/obs_prof.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <atomic>
namespace florent_rl {
bool Match::load(const std::string& p,uint64_t s){ map_path=p; seed=s; return game.load_map(p); }
bool Match::load_bytes(const std::string& b,uint64_t s){ map_path="(generated)"; seed=s; return game.load_map_bytes(reinterpret_cast<const uint8_t*>(b.data()), b.size()); }
void Match::reset(){ game.reset(seed); memories.clear(); critic_round=-1; critic_pk_round=-1; }
std::vector<int> Match::acting_units() const { return game.turn_order(); }
bool Match::round_critic(){
    if(critic_round==game.round) return false;
    fe::encode_critic(game,critic_channels,critic_scalars);
    critic_scalars[0] = game.round - win_start;     // window round (rounds left: max_turns - round)
    critic_round=game.round; return true;
}
void Match::round_critic_packed(std::vector<uint32_t>& pk) {
    if (critic_pk_round != game.round) {       // once per round, as round_critic
        fe::encode_critic_packed(game, critic_pk, critic_scalars);
        critic_scalars[0] = game.round - win_start;
        critic_pk_round = game.round;
        static const bool check = std::getenv("CRIT_CHECK") && std::atoi(std::getenv("CRIT_CHECK")) != 0;
        if (check) {
            std::vector<int32_t> ch, sc;
            fe::encode_critic(game, ch, sc);
            sc[0] = game.round - win_start;
            std::vector<uint32_t> ref;
            for (size_t i = 0; i < ch.size(); i++) { const uint8_t v = uint8_t(ch[i]); if (v) ref.push_back(uint32_t(i) << 8 | v); }
            if (ref != critic_pk || sc != critic_scalars) {
                std::fprintf(stderr, "CRIT_CHECK mismatch at round %d: %zu vs %zu entries, scalars %s\n", game.round, critic_pk.size(), ref.size(), sc == critic_scalars ? "same" : "differ");
                std::abort();
            }
            static std::atomic<long> n_checked{0};
            const long k = ++n_checked;
            if ((k & (k - 1)) == 0 && k >= 1024) std::fprintf(stderr, "CRIT_CHECK: %ld critic rows identical\n", k);
        }
    }
    pk = critic_pk;
}
// the window clock over the encoder's raw round
static void window_clock(const fe::Game& g, int win_start, int32_t* sc) {
    sc[9] = g.round - win_start;
    sc[fe::S_CLOCK] = std::max(0, g.max_turns - g.round);
}
int Match::terminal_reward(int team) const { if(!game.over || game.winner<0) return 0; return game.winner==team ? 1 : -1; }
int Match::act(int entity,const Candidate& c){
    // a turret self-destructing: first its "gone" word on the team bus (as the bot)
    if (c.kind == ActionKind::SelfDestruct && entity >= 0 && entity < int(game.ents.size()) && game.ents[entity].alive) {
        auto it = memories.find(entity);
        const auto& e = game.ents[entity];
        std::pair<int, uint32_t> w;
        if (it != memories.end() && it->second.gone_report(uint64_t(uint32_t(e.id)), game.round, e.x, e.y, e.type, w))
            game.write_store(e.team, w.first, int64_t(w.second));
    }
    const int r = apply_candidate(game,entity,c);
    // the core just spawned a builder: its next report carries the spawn bit (team bus)
    if (r == fe::OK && c.kind == ActionKind::Spawn) {   // the core's next report carries the spawn bit + the slot
        auto it = memories.find(entity);
        if (it != memories.end()) it->second.note_spawn(game.ents[entity].x, game.ents[entity].y, c.a, c.b);
    }
    return r;
}
void Match::observe(int entity) {
    if (!memories.count(entity)) { fe::ObsMemory m; m.init(game, game.ents[entity].team); memories.emplace(entity, std::move(m)); }
    fe::ObsMemory& mem = memories.at(entity);
    // team report bus (as bots/econ/encoder.py): merge the store snapshot, see, post one report
    const int team = game.ents[entity].team;
    mem.prefetch_turn(game.ents[entity].x, game.ents[entity].y, fe::HALF, game.teams[team].store.data());
    mem.merge_store(game.teams[team].store.data(), game.round);
    mem.update(game, entity);
    std::vector<std::pair<int, uint32_t>> writes;
    mem.next_reports(uint64_t(uint32_t(game.ents[entity].id)), game.round, writes);
    for (auto& [slot, w] : writes) game.write_store(team, slot, int64_t(w));
}
void Match::encode_only(int entity, std::vector<float>& out) {
    auto& mem=memories.at(entity);
    std::vector<int32_t> ch, sc; fe::encode_actor(game, mem, entity, ch, sc);
    window_clock(game, win_start, sc.data());
    out.resize(ch.size()+sc.size()); for(size_t i=0;i<ch.size();++i) out[i]=static_cast<float>(ch[i]);
    for(size_t i=0;i<sc.size();++i) out[ch.size()+i]=static_cast<float>(sc[i]);
}
// encode_actor + clamp (the reference): the values encode_actor_fast must reproduce
static long encode_compact_ref(const fe::Game& game, const fe::ObsMemory& mem, int entity, int win_start, std::vector<int32_t>& enc_ch,
                               std::vector<int32_t>& enc_sc, uint8_t* sp, int16_t* sc) {
    fe::encode_actor(game, mem, entity, enc_ch, enc_sc);
    window_clock(game, win_start, enc_sc.data());
    const int32_t* c = enc_ch.data();
    int32_t oob32 = 0;
    for (int i = 0; i < fe::ACTOR_SPATIAL; i++) {
        const int32_t v = c[i];
        oob32 += int32_t(uint32_t(v) > 255u);
        sp[i] = uint8_t(v < 0 ? 0 : (v > 255 ? 255 : v));
    }
    for (int i = 0; i < fe::ACTOR_SCALARS; i++) {
        int32_t v = enc_sc[i];
        sc[i] = int16_t(v < -32768 ? -32768 : v > 32767 ? 32767 : v);
    }
    return oob32;
}
long Match::encode_compact(int entity, uint8_t* sp, int16_t* sc) {
    // ENC_CHECK=1: every call also runs the reference encoder and aborts on any difference
    static const bool check = std::getenv("ENC_CHECK") && std::atoi(std::getenv("ENC_CHECK")) != 0;
    static const bool ref_only = std::getenv("ENC_REF") && std::atoi(std::getenv("ENC_REF")) != 0;   // ENC_REF=1: the reference encoder only
    const fe::ObsMemory& mem = memories.at(entity);
    if (ref_only) return encode_compact_ref(game, mem, entity, win_start, enc_ch, enc_sc, sp, sc);
    int32_t s32[fe::ACTOR_SCALARS];
    const long oob = fe::encode_actor_fast(game, mem, entity, sp, s32);
    window_clock(game, win_start, s32);
    OPT(op0);
    for (int i = 0; i < fe::ACTOR_SCALARS; i++) {
        const int32_t v = s32[i];
        sc[i] = int16_t(v < -32768 ? -32768 : v > 32767 ? 32767 : v);
    }
    OPA(fe::OP_E_CLAMP, op0);
    if (check) {
        thread_local std::vector<uint8_t> rsp(fe::ACTOR_SPATIAL);
        int16_t rsc[fe::ACTOR_SCALARS];
        const long roob = encode_compact_ref(game, mem, entity, win_start, enc_ch, enc_sc, rsp.data(), rsc);
        int bad = -1;
        for (int i = 0; i < fe::ACTOR_SPATIAL && bad < 0; i++) if (rsp[i] != sp[i]) bad = i;
        int bads = -1;
        for (int i = 0; i < fe::ACTOR_SCALARS && bads < 0; i++) if (rsc[i] != sc[i]) bads = i;
        if (bad >= 0 || bads >= 0 || roob != oob) {
            std::fprintf(stderr, "ENC_CHECK mismatch: entity %d type %d round %d: spatial[%d] (channel %d) fast %d ref %d; scalar[%d] fast %d ref %d; oob fast %ld ref %ld\n",
                         entity, int(game.ents[entity].type), game.round, bad, bad >= 0 ? bad / (fe::PATCH * fe::PATCH) : -1, bad >= 0 ? sp[bad] : 0, bad >= 0 ? rsp[bad] : 0,
                         bads, bads >= 0 ? sc[bads] : 0, bads >= 0 ? rsc[bads] : 0, oob, roob);
            std::abort();
        }
        static std::atomic<long> n_checked{0};
        const long k = ++n_checked;
        if ((k & (k - 1)) == 0 && k >= 1024) std::fprintf(stderr, "ENC_CHECK: %ld encodes identical\n", k);
    }
    return oob;
}
void Match::actor_observation(int entity, std::vector<float>& out) {
    if (!memories.count(entity)) { fe::ObsMemory m; m.init(game, game.ents[entity].team); memories.emplace(entity, std::move(m)); }
    auto& mem=memories.at(entity); mem.update(game, entity);
    std::vector<int32_t> ch, sc; fe::encode_actor(game, mem, entity, ch, sc);
    window_clock(game, win_start, sc.data());
    out.resize(ch.size()+sc.size()); for(size_t i=0;i<ch.size();++i) out[i]=static_cast<float>(ch[i]);
    for(size_t i=0;i<sc.size();++i) out[ch.size()+i]=static_cast<float>(sc[i]);
}

Match Match::snapshot() const {
    Match c;
    c.game = game; c.map_path = map_path; c.seed = seed; c.win_start = win_start;
    // dead units never act again: their memories are not needed to resume
    for (const auto& kv : memories)
        if (kv.first >= 0 && kv.first < int(game.ents.size()) && game.ents[kv.first].alive) c.memories.emplace(kv.first, kv.second);
    c.critic_round = -1;                   // recompute on resume
    c.critic_pk_round = -1;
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

// ---- mirrored states (neural_train's start-state curriculum)
// The map's symmetry, as ObsMemory::mirror numbers it: 0 rotation by 180
// degrees, 1 mirror x (x -> W-1-x), 2 mirror y; -1 if none fits.
static int map_symmetry(const fe::Game& g) {
    for (int s = 0; s < 3; s++) {
        bool ok = true;
        for (int y = 0; y < g.H && ok; y++)
            for (int x = 0; x < g.W && ok; x++) {
                const int mx = s == 2 ? x : g.W - 1 - x, my = s == 1 ? y : g.H - 1 - y;
                ok = g.env[g.idx(x, y)] == g.env[g.idx(mx, my)];
            }
        if (!ok) continue;
        const int c0 = g.teams[0].core, c1 = g.teams[1].core;
        if (c0 < 0 || c1 < 0) continue;
        const auto& a = g.ents[c0]; const auto& b = g.ents[c1];
        const int mx = s == 2 ? a.x : g.W - 2 - a.x, my = s == 1 ? a.y : g.H - 2 - a.y;   // 2x2 footprint
        if (mx == b.x && my == b.y) return s;
    }
    return -1;
}
static int mirror_dir(int d, int s) {
    if (d < 1 || d > 8) return d;
    const int dx = fe::DX[d], dy = fe::DY[d];
    const int mx = s == 2 ? dx : -dx, my = s == 1 ? dy : -dy;
    for (int k = 1; k <= 8; k++) if (fe::DX[k] == mx && fe::DY[k] == my) return k;
    return d;
}

Match Match::mirrored(int side, bool clone_first) const {
    Match c;
    c.map_path = map_path; c.seed = seed; c.win_start = win_start;
    c.game = game;
    fe::Game& g = c.game;
    const int s = map_symmetry(game);
    if (s < 0) { std::fprintf(stderr, "Match::mirrored: no map symmetry found\n"); std::abort(); }
    const int other = 1 - side;
    auto mt = [&](int x, int y, bool core) {
        const int d = core ? 2 : 1;
        return std::make_pair(s == 2 ? x : g.W - d - x, s == 1 ? y : g.H - d - y);
    };
    // the other side: everything but its core goes
    for (size_t i = 0; i < g.ents.size(); i++)
        if (g.ents[i].alive && g.ents[i].team == other && g.ents[i].type != fe::CORE) g.kill(int(i));
    // its core: the mirror of ours (state, not identity)
    {
        const auto& src = g.ents[g.teams[side].core];
        auto& dst = g.ents[g.teams[other].core];
        dst.hp = src.hp; dst.acd = src.acd; dst.mcd = src.mcd; dst.acted = dst.moved = false;
    }
    // our units and buildings, in turn order: each gets its mirror image
    std::vector<int> mine;
    for (size_t i = 0; i < g.ents.size(); i++)
        if (g.ents[i].alive && g.ents[i].team == side && g.ents[i].type != fe::CORE) mine.push_back(int(i));
    std::sort(mine.begin(), mine.end(), [&](int a, int b) { return g.ents[a].seq < g.ents[b].seq; });
    std::vector<std::pair<int, int>> images;          // (original, its image): the image keeps the original's builder slot
    long seq = std::max(g.ents[g.teams[0].core].seq, g.ents[g.teams[1].core].seq) + 1;
    for (int i : mine) {
        const fe::Entity e = g.ents[i];
        const auto [x, y] = mt(e.x, e.y, false);
        const bool is_bot = e.type == fe::BUILDER;
        const bool busy = !g.inb(x, y) || (is_bot ? g.bot[g.idx(x, y)] >= 0 : g.bld[g.idx(x, y)] >= 0);
        if (busy) { g.kill(i); continue; }            // its mirror tile is taken (by one of ours): neither stays
        const int j = g.create(e.type, other, x, y, mirror_dir(e.dir, s));
        images.push_back({i, j});
        fe::Entity& n = g.ents[j];
        n.hp = e.hp; n.max_hp = e.max_hp; n.acd = e.acd; n.mcd = e.mcd; n.hcd = e.hcd;
        n.stored = e.stored; n.res = e.res; n.stack_id = e.stored ? g.new_id() : 0;
        n.acted = n.moved = false;
        // turn order: originals and their images alternate
        g.ents[i].seq = clone_first ? seq + 1 : seq;
        n.seq = clone_first ? seq : seq + 1;
        seq += 2;
    }
    g.next_seq = seq;
    // resources: the same for both sides (scale / units follow from create / kill)
    {
        const fe::Team& src = g.teams[side];
        fe::Team& dst = g.teams[other];
        dst.ti = src.ti; dst.vo = src.vo; dst.ammo = src.ammo;
        dst.ti_collected = src.ti_collected; dst.vo_collected = src.vo_collected; dst.converted = false;
        for (auto& t : g.teams) { t.store.fill(0); t.store_next.fill(0); }
    }
    g.edge_last.clear(); g.last_moves.clear();
    // memories: fresh, the terrain our units knew (mirrored for the other side)
    std::vector<uint8_t> known(size_t(g.W) * g.H, 0);
    int sym_known = -1;
    for (const auto& kv : memories) {
        const int u = kv.first;
        if (u < 0 || u >= int(game.ents.size()) || !game.ents[u].alive || game.ents[u].team != side) continue;
        const fe::ObsMemory& m = kv.second;
        for (size_t t = 0; t < known.size(); t++) known[t] |= m.terrain[t] != fe::T_UNKNOWN;
        if (m.sym >= 0) sym_known = m.sym;
    }
    auto code = [&](int t) -> uint8_t {
        const int e = g.env[t];
        return e == fe::WALL ? fe::T_WALL : e == fe::ORE_TI ? fe::T_ORE_TI : e == fe::ORE_VO ? fe::T_ORE_VO : e == fe::VOID ? fe::T_VOID : fe::T_EMPTY;
    };
    for (size_t i = 0; i < g.ents.size(); i++) {
        const fe::Entity& e = g.ents[i];
        if (!e.alive || !fe::is_unit(e.type)) continue;
        fe::ObsMemory m;
        m.init(g, e.team);
        for (int t = 0; t < g.W * g.H; t++) {
            if (!known[t]) continue;
            const auto [x, y] = mt(t % g.W, t / g.W, false);
            const int tt = e.team == side ? t : g.idx(x, y);
            m.terrain[tt] = code(tt);
        }
        if (sym_known >= 0) { m.sym_alive = uint8_t(1u << sym_known); m.sym = sym_known; }
        m.born = std::max(0, g.round - 100);      // not a late newcomer (it does not wait to post)
        c.memories.emplace(int(i), std::move(m));
    }
    // builder slots (spawn order) and the cores' spawn counters carry over: an original
    // and its image share the original's slot; both cores continue the side's count
    auto old_mem = [&](int u) -> const fe::ObsMemory* { auto it = memories.find(u); return it == memories.end() ? nullptr : &it->second; };
    for (auto [i, j] : images) {
        const fe::ObsMemory* om = old_mem(i);
        if (!om) continue;
        if (c.memories.count(i)) c.memories.at(i).my_slot = om->my_slot;
        if (c.memories.count(j)) c.memories.at(j).my_slot = om->my_slot;
    }
    if (const fe::ObsMemory* cm = old_mem(game.teams[side].core))
        for (int t = 0; t < 2; t++) if (c.memories.count(g.teams[t].core)) c.memories.at(g.teams[t].core).spawn_count = cm->spawn_count;
    return c;
}
}
