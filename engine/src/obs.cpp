#include "obs.hpp"
#include "obs_prof.hpp"

#include <algorithm>
#include <tuple>
#include <cmath>
#include <cstring>
#if defined(__AVX512BW__)
#include <immintrin.h>
#endif

namespace fe {

void ObsMemory::init(const Game& g, int team_) {
    W = g.W;
    H = g.H;
    team = team_;
    size_t n = size_t(W) * H;
    terrain.assign(n, T_UNKNOWN);
    emine.assign(n, 0);
    conv_lost.assign(n, 0);
    tag_msg.fill(0);
    my_msg = 0;
    bld_id.assign(n, -1);
    bld_type.assign(n, -1);
    bld_team.assign(n, -1);
    bot_id.assign(n, -1);
    bot_team.assign(n, -1);
    seen_round.assign(n, -1);
    stood.assign(n, 0);
    visit_round.assign(n, -1);
    hit_round.assign(n, -1);
    bld_dir.assign(n, -1);
    bld_hp.assign(n, -1);
    bot_dir.assign(n, -1);
    bot_hp.assign(n, -1);
    attr_seen_round.assign(n, -1);
    for (auto& q : bus_q) q.clear();
    snap.clear(); snap_ore.assign(n, 0); snap_ore_n = 0;
    rep_bot_tile.assign(128, -1); rep_bot_round.assign(128, -1);
    born = -1; last_spawn_react = -1000; snap_spawn = false; core_alarm_round = -1;
    last_hp = -1; spawned_now = false; core_alarm_now = false; is_builder = false;
    spawn_count = 0; last_spawn_slot = -1; last_spawn_off = -1; my_slot = -1; born_tile = -1; ann_left = 0; pend_n = 0;
    ann_n = 0;
    sym_alive = 7; sym = -1;
    // a pit lies on the mirror axis (controller get_pit): x pit -> mirror x, y pit -> mirror y
    if (g_bus.use_pit && g.pit_axis >= 0) sym_alive = uint8_t(1u << (g.pit_axis == 0 ? 1 : 2));
}

// ---------------------------------------------------------------- report bus
// Identical in bots/econ/encoder.py (checked by engine/tools/obs_parity.py).
// The 16 slots are split in groups (BusGroup, obs.hpp); the slot's group tells
// what a report means. A report (u32):
//   bit 31 marker; bit 30 spawn (a builder was just spawned); bits 28..29 the
//   sender's map symmetry + 1 (0 unknown); bits 0..10 tile; then per group:
//   G_MYB / G_EB  bits 11..16 tag (unit id % 63; 63 = the core's status),
//                 bits 17..22 round % 64, bit 27 core under attack (tag 63)
//   G_ORE         bit 11 kind (0 Ti, 1 Vo), bits 12..26 the other cells of the
//                 4x4 block right / below holding the same ore
//   G_EATK        bits 11..13 type (core, gunner, sentinel, launcher, spike), bit 14 removal
//   G_MINE        bits 11..13 type (launcher, spike, gunner, sentinel, mine, harvester), bit 14 removal
// Each unit keeps a send queue per group: one write per group per turn (slot
// base + (id + round) % size); an item is delivered when a snapshot shows its
// content, whoever wrote it; a sent item missing from the next snapshot is
// sent again; a delivered item is due again `refresh` rounds later; never-
// delivered items go first (enemy attacking buildings: nearest to our core
// first). A spawn bit makes everything due (once per spawn_cooldown rounds);
// a builder spawned after quiet_after writes nothing for its first quiet_rounds.
BusConfig g_bus;
static constexpr uint32_t W_MARK = 1u << 31, W_SPAWN = 1u << 30, W_ALARM = 1u << 27, W_REMOVE = 1u << 14;
static constexpr int TAG_CORE = 63;
static const int EATK_TYPES[5] = {CORE, GUNNER, SENTINEL, LAUNCHER, SPIKE};
static const int EATK_MINE_CODE = 5;   // G_EATK code 5: a known hidden enemy mine (ObsMemory::emine)
static const int MINE_TYPES[6] = {LAUNCHER, SPIKE, GUNNER, SENTINEL, MINE, HARVESTER};
static int code_of(const int* types, int n, int type) { for (int i = 0; i < n; i++) if (types[i] == type) return i; return -1; }
static uint32_t content(uint32_t w) { return w & ~(W_MARK | W_SPAWN | (3u << 28)); }
// G_MYB words carry no symmetry bits: tile 0..10, tag 11..16, intention 17..26
// (the core's status word, tag 63: bit 17 = under attack), round % 8 27..29
static constexpr uint32_t W_CORE_ALARM = 1u << 17;
static uint32_t content_g(int grp, uint32_t w) { return grp == G_MYB ? (w & ~(W_MARK | W_SPAWN)) : content(w); }
static int round_from6(int now, int r6) { return now - ((now - r6) & 63); }
static int round_from3(int now, int r3) { return now - ((now - r3) & 7); }
static constexpr int MYB_TTL = 7;          // own builders' posts: forgotten after this many rounds (round % 8)
static constexpr int MINE_CONV_LOST = 6;   // G_MINE code 6: one of our conveyors / splitters died (removal only)
static int cheb(int a, int b, int W) { return std::max(std::abs(a % W - b % W), std::abs(a / W - b / W)); }

// Row-major tile scans with 64-tile masks (AVX-512; plain loops otherwise): the
// same tiles, in the same order, as the scalar scans they replace.
#if defined(__AVX512BW__)
static inline __mmask64 tail_mask(int left) { return left >= 64 ? ~__mmask64(0) : (__mmask64(1) << left) - 1; }
static inline __mmask64 nonneg32_mask(const int32_t* p, __mmask64 lm) {          // p[i] >= 0, 64 lanes
    __mmask64 r = 0;
    for (int k = 0; k < 4; k++) {
        const __mmask16 l = __mmask16(lm >> (16 * k));
        if (!l) continue;
        const __m512i v = _mm512_maskz_loadu_epi32(l, p + 16 * k);
        r |= __mmask64(_mm512_mask_cmpge_epi32_mask(l, v, _mm512_setzero_si512())) << (16 * k);
    }
    return r;
}
#endif
// core tiles (a building of type CORE): all of them, and ours
static void scan_cores(const ObsMemory& m, std::vector<int>& all, std::vector<int>& own) {
    all.clear(); own.clear();
    const int N = m.W * m.H;
#if defined(__AVX512BW__)
    const __m512i vcore = _mm512_set1_epi8(int8_t(CORE));
    for (int t0 = 0; t0 < N; t0 += 64) {
        const __mmask64 lm = tail_mask(N - t0);
        __mmask64 c = _mm512_mask_cmpeq_epi8_mask(lm, _mm512_maskz_loadu_epi8(lm, m.bld_type.data() + t0), vcore);
        for (; c; c &= c - 1) {
            const int t = t0 + __builtin_ctzll(c);
            if (m.bld_id[t] < 0) continue;
            all.push_back(t);
            if (m.bld_team[t] == m.team) own.push_back(t);
        }
    }
#else
    for (int t = 0; t < N; t++) {
        if (m.bld_id[t] < 0 || m.bld_type[t] != CORE) continue;
        all.push_back(t);
        if (m.bld_team[t] == m.team) own.push_back(t);
    }
#endif
}

int ObsMemory::own_count(int type) const {
    int n = 0;
    for (size_t t = 0; t < bld_id.size(); t++) n += bld_id[t] >= 0 && bld_team[t] == team && bld_type[t] == type;
    return n;
}
uint32_t ObsMemory::extra_bits() const { return sym >= 0 ? uint32_t(sym + 1) << 28 : 0u; }

int ObsMemory::mirror(int t, int s) const {
    const int x = t % W, y = t / W;
    return ((s == 1) ? y : H - 1 - y) * W + ((s == 2) ? x : W - 1 - x);
}
// A tile's terrain is known: rule out the symmetries it contradicts; once the
// symmetry is known, its mirror tile gets the same terrain.
void ObsMemory::learn_terrain(int t) {
    if (terrain[t] == T_UNKNOWN) return;
    const bool blocked = terrain[t] == T_WALL || terrain[t] == T_VOID;
    for (int s = 0; s < 3; s++) {
        if (!(sym_alive >> s & 1)) continue;
        const int mt = mirror(t, s);
        if ((terrain[mt] != T_UNKNOWN && terrain[mt] != terrain[t]) || (blocked && stood[mt])) sym_alive &= uint8_t(~(1u << s));
    }
    if (sym >= 0) {
        const int mt = mirror(t, sym);
        if (terrain[mt] == T_UNKNOWN) terrain[mt] = terrain[t];
    }
}
// A reported unit / building stands on t (terrain not known: ore or empty):
// a symmetry mapping t onto a known wall or void is out.
void ObsMemory::learn_passable(int t) {
    stood[t] = 1;
    for (int s = 0; s < 3; s++) {
        if (!(sym_alive >> s & 1)) continue;
        const uint8_t mt = terrain[mirror(t, s)];
        if (mt == T_WALL || mt == T_VOID) sym_alive &= uint8_t(~(1u << s));
    }
}
// End of a turn's update: a symmetry that maps our core onto itself is out;
// when one symmetry is left it becomes THE symmetry (every known tile is
// mirrored once), and the enemy core is placed on the mirror of ours where that
// tile was never seen.
void ObsMemory::resolve_symmetry() {
    const int N = W * H;
    thread_local std::vector<int> own_core, cores;
    scan_cores(*this, cores, own_core);
    for (int s = 0; s < 3; s++) {
        if (!(sym_alive >> s & 1)) continue;
        for (int t : own_core) {
            const int mt = mirror(t, s);
            if (bld_id[mt] >= 0 && bld_team[mt] == team && bld_type[mt] == CORE) { sym_alive &= uint8_t(~(1u << s)); break; }
        }
    }
    // the cores mirror each other: a candidate is out when it maps a known
    // enemy core tile onto a tile this unit saw without our core, or one of our
    // core tiles onto a tile it saw without the enemy core
    if (g_bus.use_enemy_core && sym < 0) {
        for (int t : cores) {                     // every core tile (order does not matter: bits only get cleared)
            const int want = bld_team[t] != team ? team : 1 - team;
            for (int s = 0; s < 3; s++) {
                if (!(sym_alive >> s & 1)) continue;
                const int mt = mirror(t, s);
                if (seen_round[mt] >= 0 && !(bld_id[mt] >= 0 && bld_type[mt] == CORE && bld_team[mt] == want))
                    sym_alive &= uint8_t(~(1u << s));
            }
        }
    }
    // a known enemy core tile must mirror a tile of our 2x2 core: a known one,
    // or an unseen tile next to every known one (part of our core not seen yet)
    if (g_bus.use_enemy_core && !own_core.empty() && sym < 0) {
        for (int t : cores) {
            if (bld_team[t] == team) continue;    // the enemy's core tiles
            for (int s = 0; s < 3; s++) {
                if (!(sym_alive >> s & 1)) continue;
                bool match = false;
                const int mt = mirror(t, s);
                for (int o : own_core) if (o == mt) { match = true; break; }
                if (!match && seen_round[mt] < 0) {
                    match = true;
                    for (int o : own_core) if (std::max(std::abs(o % W - mt % W), std::abs(o / W - mt / W)) > 1) { match = false; break; }
                }
                if (!match) sym_alive &= uint8_t(~(1u << s));
            }
        }
    }
    if (sym < 0 && (sym_alive == 1 || sym_alive == 2 || sym_alive == 4)) {
        sym = sym_alive == 1 ? 0 : (sym_alive == 2 ? 1 : 2);
        for (int t = 0; t < N; t++) {
            const int mt = mirror(t, sym);
            if (terrain[t] != T_UNKNOWN && terrain[mt] == T_UNKNOWN) terrain[mt] = terrain[t];
        }
    }
    if (sym >= 0) {
        const int enemy = 1 - team;
        for (int t : own_core) {
            const int mt = mirror(t, sym);
            if (bld_id[mt] < 0 && seen_round[mt] < 0) {
                bld_id[mt] = enemy + 1; bld_type[mt] = int8_t(CORE); bld_team[mt] = int8_t(enemy);
                bld_dir[mt] = -1; bld_hp[mt] = 100;
                if (terrain[mt] == T_UNKNOWN) terrain[mt] = T_EMPTY;
            }
        }
    }
}

// A reported builder (team tm, tag): moved to tile t, the round it was seen.
static void place_reported_bot(ObsMemory& m, int tm, int tag, int t, int rr) {
    const int idx = tm * 64 + tag, sid = (1 << 28) | idx;
    const int old = m.rep_bot_tile[idx];
    if (old >= 0 && old != t && m.bot_id[old] == sid) { m.bot_id[old] = -1; m.bot_team[old] = -1; m.bot_dir[old] = -1; m.bot_hp[old] = -1; }
    if (m.bot_id[t] < 0 || m.bot_id[t] == sid) {
        m.bot_id[t] = sid; m.bot_team[t] = int8_t(tm); m.bot_dir[t] = -1; m.bot_hp[t] = -1;
        m.visit_round[t] = rr;   // terrain left as is: a builder can stand on ore
        m.learn_passable(t);
    }
    m.rep_bot_tile[idx] = t; m.rep_bot_round[idx] = rr;
}

void ObsMemory::prefetch_turn(int cx, int cy, int half, const int64_t* store) const {
    auto pf = [](const void* p) { __builtin_prefetch(p, 1, 3); };
    const int x0 = std::max(0, cx - half), x1 = std::min(W - 1, cx + half + 1);   // + 1: a core's 2x2 footprint
    for (int y = std::max(0, cy - half); y <= std::min(H - 1, cy + half + 1); y++) {
        const int a = y * W + x0, b = y * W + x1;
        pf(&terrain[a]); pf(&terrain[b]); pf(&emine[a]); pf(&emine[b]); pf(&conv_lost[a]); pf(&conv_lost[b]);
        pf(&bld_id[a]); pf(&bld_id[b]); pf(&bld_type[a]); pf(&bld_type[b]); pf(&bld_team[a]); pf(&bld_team[b]);
        pf(&bot_id[a]); pf(&bot_id[b]); pf(&bot_team[a]); pf(&bot_team[b]);
        pf(&seen_round[a]); pf(&seen_round[b]); pf(&visit_round[a]); pf(&visit_round[b]);
        pf(&bld_dir[a]); pf(&bld_dir[b]); pf(&bld_hp[a]); pf(&bld_hp[b]); pf(&bot_dir[a]); pf(&bot_dir[b]);
        pf(&bot_hp[a]); pf(&bot_hp[b]); pf(&attr_seen_round[a]); pf(&attr_seen_round[b]); pf(&hit_round[a]); pf(&hit_round[b]);
        pf(&stood[a]); pf(&stood[b]);
        // learn_terrain's mirror tiles of the vision window, under the symmetries still possible
        if (std::abs(y - cy) <= 6)
            for (int s = 0; s < 3; s++) {
                if (!(sym_alive >> s & 1)) continue;
                const int xa = std::max(0, cx - 6), xb = std::min(W - 1, cx + 7);
                const int ma = mirror(y * W + xa, s), mb = mirror(y * W + xb, s);
                pf(&terrain[ma]); pf(&terrain[mb]); pf(&stood[ma]); pf(&stood[mb]);
            }
    }
    const int N = W * H;
    for (int i = 0; i < 16; i++) {
        const int64_t v = store[i];
        if (v < 0 || v > 0xFFFFFFFFll || !(uint64_t(v) & W_MARK)) continue;
        const int t = int(uint32_t(v) & 0x7FF);
        if (t >= N) continue;
        pf(&terrain[t]); pf(&stood[t]); pf(&bld_id[t]); pf(&bld_type[t]); pf(&bld_team[t]); pf(&bot_id[t]); pf(&bot_team[t]);
        pf(&visit_round[t]); pf(&bot_hp[t]); pf(&bot_dir[t]); pf(&snap_ore[t]);
        for (int s = 0; s < 3; s++) if (sym_alive >> s & 1) { const int mt = mirror(t, s); pf(&terrain[mt]); pf(&stood[mt]); }
    }
    for (int i = 0; i < snap_ore_n; i++) pf(&snap_ore[snap_ore_t[i]]);
}

void ObsMemory::merge_store(const int64_t* store, int round) {
    OPT(op0);
    const int N = W * H, enemy = 1 - team;
    snap.clear(); snap_spawn = false;
    if (int(snap_ore.size()) != N) { snap_ore.assign(N, 0); snap_ore_n = 0; }
    for (int i = 0; i < snap_ore_n; i++) snap_ore[snap_ore_t[i]] = 0;     // only the tiles the last merge set
    snap_ore_n = 0;
    OPA(OP_M1, op0);
    for (int i = 0; i < 16; i++) {
        const int64_t v = store[i];
        if (v < 0 || v > 0xFFFFFFFFll || !(uint64_t(v) & W_MARK)) continue;
        const uint32_t w = uint32_t(v);
        int grp = 0; while (grp + 1 < BUS_GROUPS && i >= BUS_BASE[grp + 1]) grp++;
        const int t = w & 0x7FF;
        if (t >= N) continue;
        if (grp != G_MYB)
            if (const int ss = int(w >> 28 & 3u); ss && sym < 0 && (sym_alive >> (ss - 1) & 1)) sym_alive = uint8_t(1u << (ss - 1));
        if (w & W_SPAWN) snap_spawn = true;
        snap.insert(uint32_t(grp) << 28 | content_g(grp, w));
        if (grp == G_MYB) {
            const int tag = (w >> 11) & 63, rr = round_from3(round, (w >> 27) & 7);
            if (tag == TAG_CORE) {
                if (w & W_CORE_ALARM) core_alarm_round = std::max(core_alarm_round, rr);
                const int sl = int(w >> 18 & 15u);   // a spawn announcement: slot + 1, the spawn tile's offset
                if (sl > 0 && (is_builder || born < 0) && my_slot < 0) {
                    const Ann a{sl - 1, int(w >> 22 & 15u), rr, t};
                    bool dup = false;
                    for (int k = 0; k < ann_n; k++) dup |= ann[k].slot == a.slot && ann[k].off == a.off && ann[k].round == a.round && ann[k].core == a.core;
                    if (!dup) { if (ann_n == 8) { for (int k = 1; k < 8; k++) ann[k - 1] = ann[k]; ann_n = 7; } ann[ann_n++] = a; }
                }
                continue;
            }
            if (round - rr > MYB_TTL) continue;
            tag_msg[tag] = uint16_t((w >> 17) & ((1u << MSG_BITS) - 1));
            place_reported_bot(*this, team, tag, t, rr);
        } else if (grp == G_EB) {
            const int tag = (w >> 11) & 63, rr = round_from6(round, (w >> 17) & 63);
            if (round - rr > g_bus.enemy_bot_ttl) continue;
            place_reported_bot(*this, enemy, tag, t, rr);
        } else if (grp == G_ORE) {
            const int kind = (w >> 11) & 1, x = t % W, y = t / W;
            const uint32_t bits = (w >> 12) & 0x7FFF;
            for (int k = 0; k < 16; k++) {
                if (k > 0 && !(bits >> (k - 1) & 1)) continue;
                const int xx = x + k % 4, yy = y + k / 4;
                if (xx >= W || yy >= H) continue;
                const int tt = yy * W + xx;
                if (!snap_ore[tt]) snap_ore_t[snap_ore_n++] = uint16_t(tt);
                snap_ore[tt] |= uint8_t(1u << kind);
                if (terrain[tt] == T_UNKNOWN) terrain[tt] = kind ? T_ORE_VO : T_ORE_TI;
                learn_terrain(tt);
            }
        } else {
            const bool eatk = grp == G_EATK;
            const int code = (w >> 11) & 7;
            if (eatk && code == EATK_MINE_CODE) { emine[t] = (w & W_REMOVE) ? 0 : 1; continue; }   // a reported hidden mine
            if (!eatk && code == MINE_CONV_LOST) {                                                 // one of our conveyors died
                if (w & W_REMOVE) {
                    conv_lost[t] = 1;
                    if (bld_id[t] >= 0 && bld_team[t] == team && (bld_type[t] == CONVEYOR || bld_type[t] == SPLITTER)) {
                        bld_id[t] = -1; bld_type[t] = -1; bld_team[t] = -1; bld_dir[t] = -1; bld_hp[t] = -1;
                    }
                }
                continue;
            }
            if (code >= (eatk ? 5 : 6)) continue;
            const int type = eatk ? EATK_TYPES[code] : MINE_TYPES[code], owner = eatk ? enemy : team;
            if (w & W_REMOVE) {
                if (bld_id[t] >= 0 && bld_team[t] == owner && bld_type[t] == type) {
                    bld_id[t] = -1; bld_type[t] = -1; bld_team[t] = -1; bld_dir[t] = -1; bld_hp[t] = -1;
                }
            } else if (bld_id[t] < 0) {
                // reported: a core keeps its real id (team + 1: its 4 tiles count once);
                // others get a per-tile id; direction and HP unknown, attribute age untouched
                bld_id[t] = type == CORE ? owner + 1 : (eatk ? (1 << 30) : (1 << 29)) + t;
                bld_type[t] = int8_t(type); bld_team[t] = int8_t(owner);
                bld_dir[t] = -1; bld_hp[t] = 100;   // terrain left as is (a harvester stands on ore)
                learn_passable(t);
            }
        }
    }
    OPA(OP_M2, op0);
    // reported builders older than the ttl are forgotten
    for (int idx = 0; idx < 128; idx++) {
        const int t = rep_bot_tile[idx];
        if (t < 0 || round - rep_bot_round[idx] <= (idx < 64 * (team + 1) && idx >= 64 * team ? MYB_TTL : g_bus.enemy_bot_ttl)) continue;
        if (bot_id[t] == ((1 << 28) | idx)) { bot_id[t] = -1; bot_team[t] = -1; bot_dir[t] = -1; bot_hp[t] = -1; }
        rep_bot_tile[idx] = -1;
    }
    OPA(OP_U_MERGE, op0);
}

// Key -> queue position / kept flag for the bus groups whose items come from the
// whole memory (G_ORE, G_EATK, G_MINE): keys are < 2^15 (tile | code << 11 |
// removal bit 14). Stamped per update call, so nothing is cleared between calls.
namespace {
// One word per key: stamp (bits 16..31) | kept (bit 15) | queue position (bits 0..14);
// valid when its stamp is the call's. 384 KB a thread (L2-resident).
struct KeyIndex {
    static constexpr int KEYS = 1 << 15;
    std::vector<uint32_t> e;
    uint32_t stamp = 0;
    KeyIndex() : e(3 * KEYS, 0) {}
    void next() { if (++stamp == 0x10000) { std::fill(e.begin(), e.end(), 0u); stamp = 1; } }
    bool has(int k) const { return (e[k] >> 16) == stamp; }
    int pos(int k) const { return int(e[k] & 0x7FFF); }
    void set_pos(int k, int p) { e[k] = stamp << 16 | uint32_t(p); }      // (kept: not yet)
    void keep(int k) { e[k] |= 0x8000u; }
    bool kept(int k) const { return has(k) && (e[k] & 0x8000u); }
};
}  // namespace

void ObsMemory::update(const Game& g, int actor) {
    OPT(op0);
    thread_local std::vector<int> tiles;
    g.nearby_tiles(actor, -1, tiles);
    const int round = g.round, enemy = 1 - team;
    const Entity& me = g.ents[actor];
    if (born < 0) { born = round; born_tile = me.y * W + me.x; }
    is_builder = me.type == BUILDER;
    // a builder without a slot: the fresh core announcement for its first tile
    // (the earliest announcement from its birth round on, for its first tile)
    if (is_builder && my_slot < 0 && born_tile >= 0) {
        int best = -1;
        for (int k = 0; k < ann_n; k++) {
            const Ann& a = ann[k];
            if (a.round < born || a.round - born > 16) continue;
            const int dx = born_tile % W - a.core % W, dy = born_tile / W - a.core / W;
            if (dx < -1 || dx > 2 || dy < -1 || dy > 2 || (dx + 1) + 4 * (dy + 1) != a.off) continue;
            if (best < 0 || a.round < ann[best].round) best = k;
        }
        if (best >= 0) { my_slot = ann[best].slot; ann_n = 0; }
        else if (round - born > 16) { my_slot = int(uint32_t(me.id) % 8u); ann_n = 0; }   // never announced: a fallback slot
    }
    std::vector<std::pair<int, int>> gone_eatk, gone_mine;   // (tile, code) of buildings seen gone now
    std::vector<int> gone_conv;                              // our conveyors / splitters seen gone now
    std::vector<std::pair<int, int>> enemy_bots;             // (tile, tag) visible now
    bool enemy_near = false;
    for (int t : tiles) {
        int x = t % g.W, y = t / g.W;
        const int old_id = bld_id[t], old_type = bld_type[t], old_team = bld_team[t];
        const int old_bhp = bld_hp[t], old_bot = bot_id[t], old_uhp = bot_hp[t];
        uint8_t e = g.env[t];
        terrain[t] = e == WALL ? T_WALL
                   : e == ORE_TI ? T_ORE_TI
                   : e == ORE_VO ? T_ORE_VO
                   : e == VOID ? T_VOID
                   : T_EMPTY;
        int b = g.tile_building(actor, x, y);   // hides enemy mines
        if (b >= 0) {
            bld_id[t] = g.ents[b].id;
            bld_type[t] = int8_t(g.ents[b].type);
            bld_team[t] = int8_t(g.ents[b].team);
            bld_dir[t] = g.ents[b].dir;
            bld_hp[t] = g.ents[b].max_hp ? (100 * g.ents[b].hp) / g.ents[b].max_hp : 0;
            attr_seen_round[t] = g.round;
        } else {
            bld_id[t] = -1;
            bld_type[t] = -1;
            bld_team[t] = -1;
            bld_dir[t] = -1;
            bld_hp[t] = -1;
        }
        int u = g.bot[t];
        if (u >= 0) {
            int32_t observed_id = g.ents[u].id;
            if (bot_id[t] != observed_id) visit_round[t] = g.round;
            bot_id[t] = observed_id;
            bot_team[t] = int8_t(g.ents[u].team);
            bot_dir[t] = g.ents[u].dir;
            bot_hp[t] = g.ents[u].max_hp ? (100 * g.ents[u].hp) / g.ents[u].max_hp : 0;
            // This is deliberately last *observed* visit. Under fog, production
            // cannot know about a later unseen visit; do not read hidden state.
            attr_seen_round[t] = g.round;
            if (g.ents[u].team != team) { enemy_bots.push_back({t, int(uint32_t(observed_id) % 63u)}); enemy_near = true; }
        } else {
            bot_id[t] = -1;
            bot_team[t] = -1;
            bot_dir[t] = -1;
            bot_hp[t] = -1;
        }
        // seen losing HP since the last look (same entity, lower HP percentage)
        if ((bld_id[t] >= 0 && bld_id[t] == old_id && old_bhp >= 0 && bld_hp[t] < old_bhp) ||
            (bot_id[t] >= 0 && bot_id[t] == old_bot && old_uhp >= 0 && bot_hp[t] < old_uhp)) hit_round[t] = g.round;
        seen_round[t] = g.round;
        learn_terrain(t);
        if (bld_id[t] >= 0 && bld_team[t] != team) enemy_near = true;
        // buildings seen gone (or replaced) now
        if (old_id >= 0) {
            const bool same = bld_id[t] >= 0 && bld_type[t] == old_type && bld_team[t] == old_team;
            if (!same) {
                if (old_team == enemy) { const int c = code_of(EATK_TYPES, 5, old_type); if (c >= 0) gone_eatk.push_back({t, c}); }
                if (old_team == team) { const int c = code_of(MINE_TYPES, 6, old_type); if (c >= 0) gone_mine.push_back({t, c}); }
                if (old_team == team && (old_type == CONVEYOR || old_type == SPLITTER)) { conv_lost[t] = 1; gone_conv.push_back(t); }
            }
        }
        if (bld_id[t] >= 0 && bld_team[t] == team && (bld_type[t] == CONVEYOR || bld_type[t] == SPLITTER)) conv_lost[t] = 0;
    }
    OPA(OP_U_TILES, op0);
    // hidden enemy mines: the attack probe (see emine in obs.hpp); a visible
    // building or our own builder on a tile means no hidden mine is there
    std::vector<int> gone_emine;
    if (me.type == BUILDER && me.acd == 0 && !me.moved && !me.acted && g.teams[team].ti >= 2) {
        static const int PX[4] = {0, 1, 0, -1}, PY[4] = {-1, 0, 1, 0};   // N E S W
        for (int k = 0; k < 4; k++) {
            const int x = me.x + PX[k], y = me.y + PY[k];
            if (!g.inb(x, y)) continue;
            const int t = y * W + x;
            if (g.tile_building(actor, x, y) >= 0) continue;
            if (g.can_attack(actor, x, y) == OK) emine[t] = 1;
            else if (emine[t]) { emine[t] = 0; gone_emine.push_back(t); }
        }
    }
    for (int t : tiles)
        if (emine[t] && (bld_id[t] >= 0 || (bot_id[t] >= 0 && bot_team[t] == team))) { emine[t] = 0; gone_emine.push_back(t); }
    OPA(OP_U_PROBE, op0);
    resolve_symmetry();
    OPA(OP_U_SYM, op0);
    // the core's status: under attack when its HP dropped or an enemy is in view
    if (me.type == CORE) {
        core_alarm_now = (last_hp >= 0 && me.hp < last_hp) || enemy_near;
        last_hp = me.hp;
        if (core_alarm_now) core_alarm_round = round;
    }

    // ---- send queues: the items this unit should keep posting
    const int N = W * H;
    auto find = [](std::vector<BusItem>& q, uint32_t key) -> BusItem* { for (auto& it : q) if (it.key == key) return &it; return nullptr; };
    auto want = [&](int grp, uint32_t key, uint32_t word, bool remove) -> BusItem& {
        BusItem* it = find(bus_q[grp], key);
        if (!it) { BusItem n; n.key = key; n.word = word; n.due = round; n.remove = remove; n.anchor = -1; bus_q[grp].push_back(n); it = &bus_q[grp].back(); }
        it->word = word;
        return *it;
    };
    // G_ORE / G_EATK / G_MINE: positions and kept keys by direct index (the
    // same result as find() / std::set, without the scans)
    thread_local KeyIndex kx;
    kx.next();
    auto gi_of = [](int grp) { return grp == G_ORE ? 0 : grp == G_EATK ? 1 : 2; };
    for (int grp : {G_ORE, G_EATK, G_MINE}) {
        const int base = gi_of(grp) * KeyIndex::KEYS;
        for (size_t i = 0; i < bus_q[grp].size(); i++) {
            const uint32_t key = bus_q[grp][i].key;
            if (key < uint32_t(KeyIndex::KEYS)) kx.set_pos(base + int(key), int(i));
        }
    }
    auto want_x = [&](int grp, uint32_t key, uint32_t word, bool remove) {
        const int k = gi_of(grp) * KeyIndex::KEYS + int(key);
        if (key >= uint32_t(KeyIndex::KEYS)) { want(grp, key, word, remove); return; }
        if (kx.has(k)) { bus_q[grp][kx.pos(k)].word = word; return; }
        BusItem n; n.key = key; n.word = word; n.due = round; n.remove = remove; n.anchor = -1;
        kx.set_pos(k, int(bus_q[grp].size()));
        bus_q[grp].push_back(n);
    };
    std::vector<uint32_t> keep_big[BUS_GROUPS];        // keys >= KEYS (none in practice)
    auto keep_insert = [&](int grp, uint32_t key) {
        if (key < uint32_t(KeyIndex::KEYS)) kx.keep(gi_of(grp) * KeyIndex::KEYS + int(key));
        else keep_big[grp].push_back(key);
    };
    auto keep_count = [&](int grp, uint32_t key) {
        if (key < uint32_t(KeyIndex::KEYS)) return kx.kept(gi_of(grp) * KeyIndex::KEYS + int(key));
        return std::find(keep_big[grp].begin(), keep_big[grp].end(), key) != keep_big[grp].end();
    };
    // our builders: own position (moved 2+ tiles since the last delivered post: due now); core status
    {
        std::vector<BusItem> q;
        for (auto& it : bus_q[G_MYB]) {
            if (it.key == 0 && is_builder) q.push_back(it);
            if (it.key == uint32_t(TAG_CORE) && me.type == CORE && (core_alarm_now || spawned_now || ann_left > 0)) q.push_back(it);
        }
        bus_q[G_MYB] = q;
        const uint32_t r3 = uint32_t(round & 7) << 27;
        if (is_builder) {
            const int t = me.y * W + me.x;
            const uint32_t tag = uint32_t(me.id) % 63u, msg = uint32_t(my_msg) & ((1u << MSG_BITS) - 1);
            tag_msg[tag] = uint16_t(msg);
            const BusItem* old = find(bus_q[G_MYB], 0);
            const bool new_msg = old && ((old->word >> 17) & ((1u << MSG_BITS) - 1)) != msg;
            BusItem& it = want(G_MYB, 0, uint32_t(t) | (tag << 11) | (msg << 17) | r3, false);
            if ((it.anchor >= 0 && cheb(it.anchor, t, W) >= 2) || new_msg) it.due = std::min(it.due, round);
        }
        if (me.type == CORE && (core_alarm_now || spawned_now || ann_left > 0)) {
            // the oldest pending announcement this turn; it goes to the back (3 sends each)
            uint32_t ann = 0;
            if (pend_n > 0) {
                ann = uint32_t(pend_slot[0] + 1) << 18 | uint32_t(pend_off[0]) << 22;
                const int s0 = pend_slot[0], o0 = pend_off[0], l0 = pend_left[0] - 1;
                for (int k = 1; k < pend_n; k++) { pend_slot[k - 1] = pend_slot[k]; pend_off[k - 1] = pend_off[k]; pend_left[k - 1] = pend_left[k]; }
                pend_n--;
                if (l0 > 0) { pend_slot[pend_n] = s0; pend_off[pend_n] = o0; pend_left[pend_n] = l0; pend_n++; }
            }
            ann_left = pend_n;
            BusItem& it = want(G_MYB, TAG_CORE, uint32_t(me.y * W + me.x) | (uint32_t(TAG_CORE) << 11) | r3 | (core_alarm_now ? W_CORE_ALARM : 0u) | ann, false);
            it.due = std::min(it.due, round);       // every turn while there is something to say
        }
    }
    // enemy builders in view now (others are dropped)
    {
        std::vector<BusItem> q;
        for (auto& it : bus_q[G_EB]) for (auto& eb : enemy_bots) if (it.key == uint32_t(eb.second)) { q.push_back(it); break; }
        bus_q[G_EB] = q;
        for (auto& [t, tag] : enemy_bots) {
            BusItem& it = want(G_EB, uint32_t(tag), uint32_t(t) | (uint32_t(tag) << 11) | (uint32_t(round & 63) << 17), false);
            if (it.anchor >= 0 && cheb(it.anchor, t, W) >= 2) it.due = std::min(it.due, round);
        }
    }
    // ore, enemy attacking buildings, our buildings: everything memory holds
    // the tiles with ore, a known hidden mine or a building, row-major (the others add nothing)
    thread_local std::vector<int> busy_tiles;
    busy_tiles.clear();
#if defined(__AVX512BW__)
    {
        const __m512i v_ti = _mm512_set1_epi8(int8_t(T_ORE_TI)), v_vo = _mm512_set1_epi8(int8_t(T_ORE_VO));
        for (int t0 = 0; t0 < N; t0 += 64) {
            const __mmask64 lm = tail_mask(N - t0);
            const __m512i ter = _mm512_maskz_loadu_epi8(lm, terrain.data() + t0), em = _mm512_maskz_loadu_epi8(lm, emine.data() + t0);
            __mmask64 b = _mm512_cmpeq_epi8_mask(ter, v_ti) | _mm512_cmpeq_epi8_mask(ter, v_vo) | _mm512_test_epi8_mask(em, em);
            b = (b & lm) | nonneg32_mask(bld_id.data() + t0, lm);
            for (; b; b &= b - 1) busy_tiles.push_back(t0 + __builtin_ctzll(b));
        }
    }
#else
    for (int t = 0; t < N; t++) if (terrain[t] == T_ORE_TI || terrain[t] == T_ORE_VO || emine[t] || bld_id[t] >= 0) busy_tiles.push_back(t);
#endif
    for (int t : busy_tiles) {
        if (terrain[t] == T_ORE_TI || terrain[t] == T_ORE_VO) {
            const uint32_t key = uint32_t(t) | (terrain[t] == T_ORE_VO ? 1u << 11 : 0u);
            want_x(G_ORE, key, key, false); keep_insert(G_ORE, key);
        }
        if (emine[t]) { const uint32_t key = uint32_t(t) | uint32_t(EATK_MINE_CODE) << 11; want_x(G_EATK, key, key, false); keep_insert(G_EATK, key); }
        if (bld_id[t] < 0) continue;
        if (bld_team[t] == enemy) {
            const int c = code_of(EATK_TYPES, 5, bld_type[t]);
            if (c >= 0) { const uint32_t key = uint32_t(t) | uint32_t(c) << 11; want_x(G_EATK, key, key, false); keep_insert(G_EATK, key); }
        } else if (bld_team[t] == team) {
            const int c = code_of(MINE_TYPES, 6, bld_type[t]);
            if (c >= 0) { const uint32_t key = uint32_t(t) | uint32_t(c) << 11; want_x(G_MINE, key, key, false); keep_insert(G_MINE, key); }
        }
    }
    for (auto& [t, c] : gone_eatk) { const uint32_t key = uint32_t(t) | uint32_t(c) << 11 | W_REMOVE; want_x(G_EATK, key, key, true); keep_insert(G_EATK, key); }
    for (int t : gone_emine) { const uint32_t key = uint32_t(t) | uint32_t(EATK_MINE_CODE) << 11 | W_REMOVE; want_x(G_EATK, key, key, true); keep_insert(G_EATK, key); }
    for (auto& [t, c] : gone_mine) { const uint32_t key = uint32_t(t) | uint32_t(c) << 11 | W_REMOVE; want_x(G_MINE, key, key, true); keep_insert(G_MINE, key); }
    for (int t : gone_conv) { const uint32_t key = uint32_t(t) | uint32_t(MINE_CONV_LOST) << 11 | W_REMOVE; want_x(G_MINE, key, key, true); keep_insert(G_MINE, key); }
    for (int grp : {G_ORE, G_EATK, G_MINE}) {
        auto& q = bus_q[grp];
        size_t o = 0;
        for (size_t i = 0; i < q.size(); i++) if (keep_count(grp, q[i].key) || q[i].remove) { if (o != i) q[o] = q[i]; o++; }   // removals stay until delivered
        q.resize(o);
    }

    OPA(OP_U_QUEUES, op0);
    // ---- delivery checks against the snapshot merged this turn
    for (int grp = 0; grp < BUS_GROUPS; grp++) {
        auto& bq = bus_q[grp];
        size_t o = 0;
        for (size_t i = 0; i < bq.size(); i++) {
            BusItem it = bq[i];
            bool delivered;
            if (grp == G_ORE) delivered = snap_ore[it.key & 0x7FF] >> ((it.key >> 11) & 1) & 1;
            else if (grp == G_MYB || grp == G_EB) delivered = it.sent >= 0 && snap.count(uint32_t(grp) << 28 | content_g(grp, it.sent_word));
            else delivered = snap.count(uint32_t(grp) << 28 | it.word);
            if (delivered) {
                if (it.remove) continue;                                   // a delivered removal is done
                if (it.sent >= 0 || it.due <= round) it.due = round + (grp <= G_EB ? g_bus.refresh : g_bus.refresh_facts);
                it.fresh = false; it.sent = -1; it.anchor = int(it.word & 0x7FF);
            } else if (it.sent >= 0 && it.sent < round) {
                it.due = round; it.sent = -1;                               // overwritten: send again
            }
            bq[o++] = it;
        }
        bq.resize(o);
    }
    if (snap_spawn && round - last_spawn_react >= g_bus.spawn_cooldown) {
        last_spawn_react = round;
        for (auto& q : bus_q) for (auto& it : q) it.due = std::min(it.due, round);
    }
    OPA(OP_U_DELIV, op0);
}

bool ObsMemory::gone_report(uint64_t unit_id, int round, int x, int y, int type, std::pair<int, uint32_t>& out) {
    const int c = code_of(MINE_TYPES, 6, type);
    if (c < 0 || x < 0 || y < 0 || x >= W || y >= H) return false;
    const int t = y * W + x;
    if (bld_id[t] >= 0 && bld_team[t] == team && bld_type[t] == type) {
        bld_id[t] = -1; bld_type[t] = -1; bld_team[t] = -1; bld_dir[t] = -1; bld_hp[t] = -1;
    }
    const uint32_t key = uint32_t(t) | uint32_t(c) << 11 | W_REMOVE;
    const uint64_t k = unit_id + uint64_t(round);
    out = {BUS_BASE[G_MINE] + int(k % uint64_t(BUS_SIZE[G_MINE])), W_MARK | key | extra_bits()};
    return true;
}

void ObsMemory::next_reports(uint64_t unit_id, int round, std::vector<std::pair<int, uint32_t>>& out) {
    OPT(op0);
    struct OpEnd { unsigned long long& t; ~OpEnd() { OPA(OP_U_REPORTS, t); } };
#ifdef OBS_PROF
    OpEnd ope{op0};
#endif
    out.clear();
    if (is_builder && born > g_bus.quiet_after && round - born < g_bus.quiet_rounds) return;   // a late newcomer listens first
    thread_local std::vector<int> own_core, cores;
    scan_cores(*this, cores, own_core);
    const uint64_t k = unit_id + uint64_t(round);
    const uint32_t spread = uint32_t((unit_id * 2654435761ull + uint64_t(round) * 40503ull) & 0xFFFFFFFFull);
    for (int grp = 0; grp < BUS_GROUPS; grp++) {
        BusItem* best = nullptr;
        std::tuple<int, int, uint32_t> bk;
        const bool refresh_ok = grp <= G_EB || k % uint64_t(g_bus.refresh_gate) == 0;
        for (auto& it : bus_q[grp]) {
            if (it.due > round) continue;
            if (!it.fresh && !refresh_ok) continue;     // refreshes are gated: fresh facts keep the slots
            int prio = 0;
            if (grp == G_EATK && !own_core.empty()) {
                prio = 1 << 20;
                for (int c : own_core) prio = std::min(prio, cheb(c, int(it.key & 0x7FF), W));
            }
            // our buildings: by type code, launchers first (launcher, spike, gunner, sentinel, mine, harvester)
            if (grp == G_MINE) prio = int(it.key >> 11 & 7);
            // spread: different units prefer different items (a per-unit key hash)
            const auto key = std::make_tuple(it.fresh ? 0 : 1, prio, it.key ^ spread);
            if (!best || key < bk) { best = &it; bk = key; }
        }
        if (!best) continue;
        uint32_t w = best->word;
        if (grp == G_ORE) {                                     // the 4x4 cluster from the anchor
            const int t = w & 0x7FF, x = t % W, y = t / W;
            const uint8_t ore = (w >> 11 & 1) ? T_ORE_VO : T_ORE_TI;
            for (int c = 1; c < 16; c++) {
                const int xx = x + c % 4, yy = y + c / 4;
                if (xx < W && yy < H && terrain[yy * W + xx] == ore) w |= 1u << (11 + c);
            }
        }
        best->sent = round;
        best->sent_word = w;
        uint32_t full = W_MARK | w | (grp == G_MYB ? 0u : extra_bits());
        if (grp == G_MYB && best->key == uint32_t(TAG_CORE) && spawned_now) { full |= W_SPAWN; spawned_now = false; }
        // G_MYB: the core's report has its own slot (BUS_BASE), builders use the other 3
        // (a builder's slot can no longer collide with the core's spawn announcement)
        const int slot = grp != G_MYB ? BUS_BASE[grp] + int(k % uint64_t(BUS_SIZE[grp]))
                       : best->key == uint32_t(TAG_CORE) ? BUS_BASE[grp] : BUS_BASE[grp] + 1 + int(k % uint64_t(BUS_SIZE[grp] - 1));
        out.push_back({slot, full});
    }
}

// Walk `maxlen` tiles outward from (x0,y0) along (dx,dy), one rounded step at a
// time. The Python encoder must produce the identical path.
static void ray_path(int x0, int y0, int dx, int dy, int maxlen,
                     std::vector<std::pair<int, int>>& out) {
    out.clear();
    int L = std::max(std::abs(dx), std::abs(dy));
    if (L == 0) return;
    double sx = double(dx) / L, sy = double(dy) / L;
    double px = x0, py = y0;
    int lx = x0, ly = y0;
    for (int k = 1; k <= maxlen; k++) {
        px += sx;
        py += sy;
        int ix = int(std::floor(px + 0.5)), iy = int(std::floor(py + 0.5));
        if (ix == lx && iy == ly) continue;
        out.push_back({ix, iy});
        lx = ix;
        ly = iy;
    }
}

static bool has(const std::vector<int>& v, int x) {
    for (int e : v) if (e == x) return true;
    return false;
}

// ray_path's steps from (0, 0) for every boundary cell of the patch. A
// boundary cell has max(|dx|, |dy|) = HALF, so the step is a multiple of
// 1/HALF (exact in binary) and every partial sum x0 + k * step is exact: the
// path from (x0, y0) is (x0, y0) + these offsets, bit for bit.
namespace {
struct RayTable {
    // per boundary cell (dy + HALF) * PATCH + (dx + HALF): its offsets
    std::vector<std::pair<int, int>> off[PATCH * PATCH];
    RayTable() {
        for (int dy = -HALF; dy <= HALF; dy++)
            for (int dx = -HALF; dx <= HALF; dx++) {
                if (std::abs(dx) != HALF && std::abs(dy) != HALF) continue;
                ray_path(0, 0, dx, dy, RAY_LEN, off[(dy + HALF) * PATCH + (dx + HALF)]);
            }
    }
};
const RayTable& ray_table() { static const RayTable t; return t; }
}  // namespace

// Conveyor planner (identical in bots/econ/encoder.py, checked by obs_parity).
// A line moves at most 1 stack per round and a harvester makes 1 per 4 rounds,
// so a line takes at most LINE_CAP = 4 harvesters (see the loop below).
//
// only what this unit remembers. A BFS from the remembered own-core tiles
// (distance 0) over known EMPTY tiles that hold no building, or the team's own
// conveyor / splitter; neighbours in N, E, S, W order. Then for every known ore
// tile (row-major) that is free or holds an own harvester: from its neighbour
// closest to the core (first in N E S W order on ties) walk down the distance
// to the core; each cell on the way gets the direction to its next cell (the
// first path to reach a cell keeps it). An ore tile next to the core needs no
// conveyor. Unknown tiles, walls, void, ore and other buildings are not paths.
void ObsMemory::plan_paths(std::vector<int8_t>& plan, std::vector<int>* src_best) const {
    const int N = W * H;
    plan.assign(N, 0);
    if (src_best) src_best->assign(N, -1);
    static const int NX[4] = {0, 1, 0, -1}, NY[4] = {-1, 0, 1, 0};
    static const int8_t NDIR[4] = {1, 3, 5, 7};          // Dir codes of N, E, S, W (a local N below is the tile count)
    thread_local std::vector<int> dist, q, owner, load, path;
    thread_local std::vector<char> blocked;
    dist.assign(N, -1); owner.assign(N, -1); load.assign(N, 0); blocked.assign(N, 0);
    q.clear(); path.clear();
    q.reserve(N);
    auto passable = [&](int t) {
        if (blocked[t] || terrain[t] != T_EMPTY) return false;
        if (bld_id[t] < 0) return true;
        return bld_team[t] == team && (bld_type[t] == CONVEYOR || bld_type[t] == SPLITTER);
    };
    auto bfs = [&]() {
        std::fill(dist.begin(), dist.end(), -1);
        q.clear();
        for (int t = 0; t < N; t++)
            if (bld_id[t] >= 0 && bld_team[t] == team && bld_type[t] == CORE) { dist[t] = 0; q.push_back(t); }
        for (size_t h = 0; h < q.size(); h++) {
            const int t = q[h], x = t % W, y = t / W;
            for (int k = 0; k < 4; k++) {
                const int nx = x + NX[k], ny = y + NY[k];
                if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue;
                const int nt = ny * W + nx;
                if (dist[nt] >= 0 || !passable(nt)) continue;
                dist[nt] = dist[t] + 1;
                q.push_back(nt);
            }
        }
    };
    bfs();
    // own harvesters first (row-major), then free ore: a line (the path's last
    // tile before the core) carries at most LINE_CAP harvesters; once full, its
    // tiles are closed and later sources are planned around it
    for (int pass = 0; pass < 2; pass++)
    for (int s = 0; s < N; s++) {
        if (terrain[s] != T_ORE_TI && terrain[s] != T_ORE_VO) continue;
        const bool harv = bld_id[s] >= 0 && bld_team[s] == team && bld_type[s] == HARVESTER;
        if (bld_id[s] >= 0 && !harv) continue;
        if (harv != (pass == 0)) continue;
        const int sx = s % W, sy = s / W;
        int best = -1, bd = 1 << 30;
        for (int k = 0; k < 4; k++) {
            const int nx = sx + NX[k], ny = sy + NY[k];
            if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue;
            const int nt = ny * W + nx;
            if (dist[nt] >= 0 && dist[nt] < bd) { best = nt; bd = dist[nt]; }
        }
        if (best < 0 || bd == 0) continue;
        if (src_best) (*src_best)[s] = best;
        path.clear();
        int c = best, joined = -1;
        while (dist[c] > 0) {
            if (plan[c] != 0 && joined < 0) joined = owner[c];   // from here the flow follows the earlier path
            const int x = c % W, y = c / W;
            int nxt = -1, kk = -1;
            for (int k = 0; k < 4; k++) {
                const int nx = x + NX[k], ny = y + NY[k];
                if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue;
                const int nt = ny * W + nx;
                if (dist[nt] == dist[c] - 1) { nxt = nt; kk = k; break; }
            }
            if (plan[c] == 0) { plan[c] = NDIR[kk]; path.push_back(c); }
            if (dist[c] == 1 && joined < 0) joined = c;
            c = nxt;
        }
        for (int t : path) owner[t] = joined;
        if (harv && ++load[joined] == LINE_CAP) {
            for (int t = 0; t < N; t++) if (owner[t] == joined) blocked[t] = 1;
            bfs();
        }
    }
}

// Route inputs (identical in bots/econ/encoder.py route_info). On a planned
// cell: route 1 = still to build, 2 = our conveyor / splitter there, 3 = broken
// (ours died there); need = conveyors still missing from it to the core along
// the plan (this cell included). On an ore tile with a planned line: need for
// its line. Own harvesters known; of them connected (next to the core, or their
// line has nothing missing); planned cells marked broken.
void ObsMemory::route_info(std::vector<int8_t>& plan, std::vector<uint8_t>& route, std::vector<uint8_t>& need,
                           int& harv_known, int& harv_connected, int& broken) const {
    const int N = W * H;
    std::vector<int> src;
    plan_paths(plan, &src);
    route.assign(N, 0); need.assign(N, 0);
    harv_known = harv_connected = broken = 0;
    auto own_conv = [&](int t) { return bld_id[t] >= 0 && bld_team[t] == team && (bld_type[t] == CONVEYOR || bld_type[t] == SPLITTER); };
    auto next_of = [&](int t) {
        const int d = plan[t], x = t % W, y = t / W;
        const int nx = x + (d == 3) - (d == 7), ny = y + (d == 5) - (d == 1);
        if (nx < 0 || ny < 0 || nx >= W || ny >= H) return -1;
        return ny * W + nx;
    };
    thread_local std::vector<int> miss, chain;
    miss.assign(N, -1);
    for (int t0 = 0; t0 < N; t0++) {
        if (!plan[t0] || miss[t0] >= 0) continue;
        chain.clear();
        int c = t0, base = 0;
        while (c >= 0 && plan[c] && miss[c] < 0 && int(chain.size()) <= N) { chain.push_back(c); c = next_of(c); }
        if (c >= 0 && plan[c] && miss[c] >= 0) base = miss[c];
        for (int i = int(chain.size()) - 1; i >= 0; i--) { base += own_conv(chain[i]) ? 0 : 1; miss[chain[i]] = base; }
    }
    for (int t = 0; t < N; t++) {
        if (plan[t]) {
            route[t] = conv_lost[t] ? 3 : own_conv(t) ? 2 : 1;
            need[t] = uint8_t(std::min(NEED_CAP, miss[t]));
            broken += conv_lost[t] ? 1 : 0;
        }
        if (src[t] >= 0) need[t] = uint8_t(std::min(NEED_CAP, miss[src[t]]));
        if (bld_id[t] >= 0 && bld_team[t] == team && bld_type[t] == HARVESTER) {
            harv_known++;
            bool conn = src[t] >= 0 && miss[src[t]] == 0;
            const int x = t % W, y = t / W;
            static const int NX[4] = {0, 1, 0, -1}, NY[4] = {-1, 0, 1, 0};
            for (int k = 0; k < 4 && !conn; k++) {
                const int nx = x + NX[k], ny = y + NY[k];
                if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue;
                const int nt = ny * W + nx;
                conn = bld_id[nt] >= 0 && bld_team[nt] == team && bld_type[nt] == CORE;
            }
            harv_connected += conn ? 1 : 0;
        }
    }
}

bool ObsMemory::enemy_core_tiles(std::vector<uint8_t>& ec) const {
    const int N = W * H;
    ec.assign(N, 0);
    bool known = false;
    for (int t = 0; t < N; t++)
        if (bld_id[t] >= 0 && bld_type[t] == CORE && bld_team[t] != team) { ec[t] = 2; known = true; }
    if (known) return true;
    for (int s = 0; s < 3; s++) {
        if (!(sym_alive >> s & 1)) continue;
        for (int t = 0; t < N; t++) {
            if (!(bld_id[t] >= 0 && bld_type[t] == CORE && bld_team[t] == team)) continue;
            const int mt = mirror(t, s);
            if (seen_round[mt] < 0) ec[mt] = 1;
        }
    }
    return false;
}

// Walking distance (builder moves N E S W) from every tile to the nearest
// target cell: target 0 a cell next to free ore (ore with no building), 1 next
// to our core, 2 next to the enemy core (ec: known, else candidates). A cell
// is walkable unless known wall / void or it holds a building other than a
// conveyor, splitter or mine; unknown terrain counts as walkable; builders are
// ignored. Identical in bots/econ/encoder.py (nav_field).
void ObsMemory::nav_field(int target, const std::vector<uint8_t>& ec, std::vector<int>& dist) const {
    const int N = W * H;
    static const int NX[4] = {0, 1, 0, -1}, NY[4] = {-1, 0, 1, 0};
    auto walk = [&](int t) {
        if (terrain[t] == T_WALL || terrain[t] == T_VOID) return false;
        if (bld_id[t] < 0) return true;
        const int bt = bld_type[t];
        return bt == CONVEYOR || bt == SPLITTER || bt == MINE;
    };
    auto is_target = [&](int o) {
        if (target == 0) return (terrain[o] == T_ORE_TI || terrain[o] == T_ORE_VO) && bld_id[o] < 0;
        if (target == 1) return bld_id[o] >= 0 && bld_type[o] == CORE && bld_team[o] == team;
        return ec[o] > 0;
    };
    dist.assign(N, -1);
    thread_local std::vector<int> q;
    q.clear();
    for (int t = 0; t < N; t++) {
        if (!walk(t)) continue;
        const int x = t % W, y = t / W;
        for (int k = 0; k < 4; k++) {
            const int nx = x + NX[k], ny = y + NY[k];
            if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue;
            if (is_target(ny * W + nx)) { dist[t] = 0; q.push_back(t); break; }
        }
    }
    for (size_t h = 0; h < q.size(); h++) {
        const int t = q[h], x = t % W, y = t / W;
        for (int k = 0; k < 4; k++) {
            const int nx = x + NX[k], ny = y + NY[k];
            if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue;
            const int nt = ny * W + nx;
            if (dist[nt] >= 0 || !walk(nt)) continue;
            dist[nt] = dist[t] + 1;
            q.push_back(nt);
        }
    }
}

void encode_actor(const Game& g, const ObsMemory& m, int actor,
                  std::vector<int32_t>& ch, std::vector<int32_t>& scalars) {
    OPT(op0);
    ch.assign(ACTOR_SPATIAL, 0);
    scalars.assign(ACTOR_SCALARS, 0);
    OPA(OP_E_ZERO, op0);
    const Entity& e = g.ents[actor];
    const int team = e.team;
    const int cx = e.x, cy = e.y;
    const int cs = PATCH * PATCH;

    for (int dy = -HALF; dy <= HALF; dy++) {
        for (int dx = -HALF; dx <= HALF; dx++) {
            int x = cx + dx, y = cy + dy;
            if (!g.inb(x, y)) continue;       // outside the map: all channels zero
            int t = y * g.W + x;
            int cell = (dy + HALF) * PATCH + (dx + HALF);
            int ter = m.terrain[t];
            int tc = ter == T_UNKNOWN ? CH_TERRAIN - 1 : ter - 1;
            ch[(size_t)(C_TERRAIN + tc) * cs + cell] = 1;
            if (m.bld_id[t] >= 0) {
                int bt = m.bld_type[t];
                if (m.bld_team[t] == team) {
                    ch[(size_t)(C_OWN + bt) * cs + cell] = 1;
                } else if (bt != MINE) {
                    ch[(size_t)(C_ENEMY + bt) * cs + cell] = 1;
                }
            }
            if (m.bot_id[t] >= 0) {
                bool own = m.bot_team[t] == team;
                ch[(size_t)((own ? C_OWN : C_ENEMY) + BUILDER) * cs + cell] = 1;
                ch[(size_t)(C_OCC + (own ? 0 : 1)) * cs + cell] = 1;
            }
            int st = m.seen_round[t] < 0 ? 255 : std::min(255, g.round - m.seen_round[t]);
            ch[(size_t)C_STALE * cs + cell] = st;
            int visit = m.visit_round[t] < 0 ? 255 : std::min(255, g.round - m.visit_round[t]);
            ch[(size_t)C_VISIT * cs + cell] = visit;
            ch[(size_t)C_HIT * cs + cell] = m.hit_round[t] < 0 ? HIT_CAP : std::min(HIT_CAP, g.round - m.hit_round[t]);
            ch[(size_t)C_MINE * cs + cell] = m.emine[t];
            if (m.bld_id[t] >= 0) {
                int dir = m.bld_dir[t];
                if (dir >= 0 && dir < CH_DIR) ch[(size_t)(C_DIR + dir) * cs + cell] = 1;
                ch[(size_t)C_HP * cs + cell] = m.bld_hp[t];
                int age = m.attr_seen_round[t] < 0 ? 255 : std::min(255, g.round - m.attr_seen_round[t]);
                ch[(size_t)C_ATTR_STALE * cs + cell] = age;
            }
            if (m.bot_id[t] >= 0) {
                ch[(size_t)(C_HP + 1) * cs + cell] = m.bot_hp[t];
                int age = m.attr_seen_round[t] < 0 ? 255 : std::min(255, g.round - m.attr_seen_round[t]);
                ch[(size_t)(C_ATTR_STALE + 1) * cs + cell] = age;
            }
        }
    }

    OPA(OP_E_PATCH, op0);
    // Remembered turret geometry. This is intentionally not an exact
    // can_fire answer: production cannot inspect hidden ammo/cooldowns or mines.
    // Channels 0/1 = possible own/enemy reach; 2/3 = confirmed own/enemy geometry.
    bool friendly_reaches_enemy_core = false, friendly_confirmed = false;
    bool enemy_reaches_friendly_core = false, enemy_confirmed = false;
    thread_local std::vector<int> turret_ids;
    thread_local std::vector<std::pair<int, int>> targets;
    turret_ids.clear();
    for (int t = 0; t < m.W * m.H; t++) {
        int id = m.bld_id[t], type = m.bld_type[t], dir = m.bld_dir[t];
        if (id < 0 || dir <= C || dir > NW) continue;
        if (type != GUNNER && type != SENTINEL && type != SPIKE) continue;
        bool duplicate = false;
        for (int v : turret_ids) if (v == id) { duplicate = true; break; }
        if (duplicate) continue;
        turret_ids.push_back(id);
        int tx = t % m.W, ty = t / m.W;
        g.attack_tiles(type, tx, ty, dir, targets);
        for (const auto& target : targets) {
            int x = target.first, y = target.second;
            if (!g.inb(x, y)) continue;
            int dx = x - cx, dy = y - cy;
            bool friendly = m.bld_team[t] == team;
            bool confirmed = m.attr_seen_round[t] == g.round && m.seen_round[t] == g.round;
            bool blocked = false;
            if (type == GUNNER || type == SENTINEL) {
                int steps = std::max(std::abs(x - tx), std::abs(y - ty));
                int sx = (x == tx) ? 0 : (x > tx ? 1 : -1);
                int sy = (y == ty) ? 0 : (y > ty ? 1 : -1);
                for (int k = 1; k < steps; k++) {
                    int ix = tx + sx * k, iy = ty + sy * k;
                    int q = iy * m.W + ix;
                    bool fresh = m.seen_round[q] == g.round;
                    if (type == GUNNER && !fresh) confirmed = false;
                    if (type == GUNNER) {
                        bool static_block = m.terrain[q] == T_WALL || m.terrain[q] == T_VOID;
                        bool dynamic_block = fresh && (m.bld_id[q] >= 0 || m.bot_id[q] >= 0);
                        if (static_block || dynamic_block) {
                            blocked = true;
                            break;
                        }
                    }
                }
            }
            if (!blocked) {
                int target_t = y * m.W + x;
                if (m.bld_id[target_t] >= 0 && m.bld_type[target_t] == CORE) {
                    bool target_friendly = m.bld_team[target_t] == team;
                    bool core_confirmed = confirmed && m.seen_round[target_t] == g.round;
                    if (friendly && !target_friendly) {
                        friendly_reaches_enemy_core = true;
                        if (core_confirmed) friendly_confirmed = true;
                    } else if (!friendly && target_friendly) {
                        enemy_reaches_friendly_core = true;
                        if (core_confirmed) enemy_confirmed = true;
                    }
                }
                if (std::abs(dx) <= HALF && std::abs(dy) <= HALF) {
                    int cell = (dy + HALF) * PATCH + dx + HALF;
                    ch[(size_t)(C_THREAT + (friendly ? 0 : 1)) * cs + cell] = 1;
                    if (confirmed) ch[(size_t)(C_THREAT + (friendly ? 2 : 3)) * cs + cell] = 1;
                }
            }
        }
    }

    OPA(OP_E_TURRET, op0);
    // edge rays: one per boundary cell of the patch, along the radial direction
    const RayTable& rays = ray_table();
    for (int dy = -HALF; dy <= HALF; dy++) {
        for (int dx = -HALF; dx <= HALF; dx++) {
            if (std::abs(dx) != HALF && std::abs(dy) != HALF) continue;
            int32_t v[CH_RAY] = {0};
            int bx = cx + dx, by = cy + dy;
            if (g.inb(bx, by)) {
                const auto& path = rays.off[(dy + HALF) * PATCH + (dx + HALF)];
                // ids already counted on this ray (at most one per step)
                int seen_b[RAY_LEN], seen_u[RAY_LEN], nb = 0, nu = 0;
                auto seen = [](const int* a, int n, int x) { for (int i = 0; i < n; i++) if (a[i] == x) return true; return false; };
                int step = 0;
                for (auto& o : path) {
                    const int px = bx + o.first, py = by + o.second;
                    if (!g.inb(px, py)) break;   // stop at the map edge
                    step++;
                    int t = py * g.W + px;
                    int ter = m.terrain[t];
                    if (!v[0] && (ter == T_WALL || ter == T_VOID)) v[0] = step;
                    if (!v[1] && ter == T_UNKNOWN) v[1] = step;
                    if (ter == T_ORE_TI) v[2]++;
                    if (ter == T_ORE_VO) v[3]++;
                    if (ter == T_UNKNOWN) v[10]++;
                    int bid = m.bld_id[t];
                    if (bid >= 0 && !seen(seen_b, nb, bid)) {
                        seen_b[nb++] = bid;
                        bool own = m.bld_team[t] == team;
                        if (own) v[4]++; else v[5]++;
                        int bt = m.bld_type[t];
                        if (is_unit(bt)) { if (own) v[6]++; else v[7]++; }
                        if (bt == HARVESTER) { if (own) v[8]++; else v[9]++; }
                    }
                    int uid = m.bot_id[t];
                    if (uid >= 0 && !seen(seen_u, nu, uid)) {
                        seen_u[nu++] = uid;
                        if (m.bot_team[t] == team) v[6]++; else v[7]++;
                    }
                }
            }
            int cell = (dy + HALF) * PATCH + (dx + HALF);
            for (int k = 0; k < CH_RAY; k++) ch[(size_t)(C_RAY + k) * cs + cell] = v[k];
        }
    }

    // planned conveyor paths, route state and conveyors still needed (builders
    // only); economy scalars (every unit)
    OPA(OP_E_RAYS, op0);
    thread_local std::vector<int8_t> plan;
    thread_local std::vector<uint8_t> route, need, ec;
    int harv_known = 0, harv_conn = 0, broken = 0;
    m.route_info(plan, route, need, harv_known, harv_conn, broken);
    OPA(OP_E_ROUTE, op0);
    const bool ecore_known = m.enemy_core_tiles(ec);
    OPA(OP_E_ECORE, op0);
    for (int dy = -HALF; dy <= HALF; dy++)
        for (int dx = -HALF; dx <= HALF; dx++) {
            const int x = cx + dx, y = cy + dy;
            if (!g.inb(x, y)) continue;
            const int t = y * g.W + x, cell = (dy + HALF) * PATCH + (dx + HALF);
            if (e.type == BUILDER) {
                ch[(size_t)C_PATH * cs + cell] = plan[t];
                ch[(size_t)C_ROUTE * cs + cell] = route[t];
                ch[(size_t)C_NEED * cs + cell] = need[t];
            }
            ch[(size_t)C_ECORE * cs + cell] = ec[t];
            if (m.bot_id[t] >= 0 && m.bot_team[t] == team) {     // our builder: its intention (by tag)
                const int bid = m.bot_id[t];
                const int tag = (bid & (1 << 28)) ? (bid & 63) : int(uint32_t(bid) % 63u);
                const uint16_t msg = m.tag_msg[tag];
                for (int b = 0; b < MSG_BITS; b++) ch[(size_t)(C_MSG + b) * cs + cell] = (msg >> b) & 1;
            }
        }

    OPA(OP_E_PATCH2, op0);
    // scalars
    for (int k = 0; k < 6; k++) scalars[k] = (e.type == k) ? 1 : 0;
    scalars[6] = e.max_hp ? (100 * e.hp) / e.max_hp : 0;
    scalars[7] = e.acd;
    scalars[8] = e.mcd;
    scalars[9] = g.round;
    const Team& me = g.teams[team];
    scalars[10] = me.ti;
    scalars[11] = me.vo;
    scalars[12] = me.ammo;
    scalars[13] = me.scale;  // get_scale_percent()
    scalars[14] = me.units;
    // rounds since our core last raised the under-attack alarm (team bus), cap 15
    scalars[15] = m.core_alarm_round < 0 ? 15 : std::min(15, g.round - m.core_alarm_round);
    scalars[16] = 0;
    scalars[17] = 0;
    scalars[18] = 0;
    scalars[19] = 0;
    for (int i = 0; i < 16; i++) scalars[20 + i] = int32_t(me.store[i]);
    scalars[36] = friendly_reaches_enemy_core;
    scalars[37] = friendly_confirmed;
    scalars[38] = enemy_reaches_friendly_core;
    scalars[39] = enemy_confirmed;
    // current prices: conveyor, splitter, harvester, barrier, gunner, sentinel,
    // launcher, spike, mine, builder bot
    static const int COST_TYPES[10] = {CONVEYOR, SPLITTER, HARVESTER, BARRIER, GUNNER, SENTINEL, LAUNCHER, SPIKE, MINE, BUILDER};
    for (int i = 0; i < 10; i++) scalars[ACTOR_COSTS + i] = g.cost(team, COST_TYPES[i]);
    // walking steps inside the patch (builders): BFS from the builder over the
    // patch's walkable cells (as nav_field: unknown terrain walkable), value
    // steps + 1, 0 = not reachable inside the patch. Same in encoder.py.
    OPA(OP_E_SCAL, op0);
    if (e.type == BUILDER) {
        static const int NX[4] = {0, 1, 0, -1}, NY[4] = {-1, 0, 1, 0};
        int dist[PATCH * PATCH], q[PATCH * PATCH], qh = 0, qt = 0;
        for (int& d : dist) d = -1;
        auto walk = [&](int x, int y) {
            if (!g.inb(x, y)) return false;
            const int t = y * g.W + x;
            if (m.terrain[t] == T_WALL || m.terrain[t] == T_VOID) return false;
            if (m.bld_id[t] < 0) return true;
            const int bt = m.bld_type[t];
            return bt == CONVEYOR || bt == SPLITTER || bt == MINE;
        };
        const int c0 = HALF * PATCH + HALF;
        dist[c0] = 0; q[qt++] = c0;
        while (qh < qt) {
            const int c = q[qh++], px = c % PATCH, py = c / PATCH;
            for (int k = 0; k < 4; k++) {
                const int nx = px + NX[k], ny = py + NY[k];
                if (nx < 0 || ny < 0 || nx >= PATCH || ny >= PATCH) continue;
                const int nc = ny * PATCH + nx;
                if (dist[nc] >= 0 || !walk(cx + nx - HALF, cy + ny - HALF)) continue;
                dist[nc] = dist[c] + 1;
                q[qt++] = nc;
            }
        }
        for (int c = 0; c < PATCH * PATCH; c++) if (dist[c] >= 0) ch[(size_t)C_WALK * cs + c] = std::min(255, dist[c] + 1);
    }
    // v2: window clock (set by the trainer / bot), navigation, enemy core, economy, own intention
    OPA(OP_E_WALK, op0);
    scalars[S_CLOCK] = 0;
    for (int k = 0; k < NAV_TARGETS; k++) {
        int d = 255, f[4] = {0, 0, 0, 0};
        if (e.type == BUILDER) {
            thread_local std::vector<int> dist;
            m.nav_field(k, ec, dist);
            const int a = cy * g.W + cx;
            if (dist[a] >= 0) {
                d = std::min(254, dist[a]);
                static const int NX[4] = {0, 1, 0, -1}, NY[4] = {-1, 0, 1, 0};
                for (int j = 0; j < 4; j++) {
                    const int nx = cx + NX[j], ny = cy + NY[j];
                    if (!g.inb(nx, ny)) continue;
                    const int nd = dist[ny * g.W + nx];
                    f[j] = nd >= 0 && nd < dist[a];
                }
            }
        }
        scalars[S_NAV + 5 * k] = d;
        for (int j = 0; j < 4; j++) scalars[S_NAV + 5 * k + 1 + j] = f[j];
    }
    scalars[S_ECORE_KNOWN] = ecore_known;
    scalars[S_ECON] = harv_known; scalars[S_ECON + 1] = harv_conn; scalars[S_ECON + 2] = std::min(255, broken);
    for (int b = 0; b < MSG_BITS; b++) scalars[S_MYMSG + b] = (m.my_msg >> b) & 1;
    OPA(OP_E_NAV, op0);
}

// ===========================================================================
// encode_actor_fast: encode_actor's exact output, faster (see obs.hpp).
// ===========================================================================
struct EncCache {
    int N = -1;
    bool route_ok = false, nav_ok = false;
    std::vector<uint8_t> key_route, key_nav;      // per tile: the inputs' summary they were computed from
    std::vector<int8_t> plan;                     // route_info outputs
    std::vector<uint8_t> route, need;
    int harv_known = 0, harv_conn = 0, broken = 0;
    std::vector<int16_t> nav[NAV_TARGETS];        // nav_field outputs (walking distance, -1 unreachable)
};
void EncCacheHolder::reset() { delete p; p = nullptr; }

namespace {
constexpr int BB = 64;                            // bitboard rows: maps up to 64 x 64
// Multi-source BFS on row bitboards (bit x of row y = tile (x, y)): every tile
// reached from `seed` through `walk` tiles (4-neighbours) gets its distance,
// the others -1. The same distances as a queue BFS (shortest paths are unique).
template <class D>
void bb_bfs(int Wd, int Hd, const uint64_t* walk, const uint64_t* seed, D* dist) {
    std::fill(dist, dist + Wd * Hd, D(-1));
    uint64_t vis[BB + 2] = {}, fr[BB + 2] = {}, nf[BB + 2];   // index y + 1 (rows -1 and H stay 0)
    int lo = Hd, hi = -1;
    for (int y = 0; y < Hd; y++) { fr[y + 1] = vis[y + 1] = seed[y]; if (seed[y]) { lo = std::min(lo, y); hi = y; } }
    for (int d = 0; lo <= hi; d++) {
        for (int y = lo; y <= hi; y++)
            for (uint64_t b = fr[y + 1]; b; b &= b - 1) dist[y * Wd + __builtin_ctzll(b)] = D(d);
        const int a = std::max(0, lo - 1), z = std::min(Hd - 1, hi + 1);
        int l2 = Hd, h2 = -1;
        for (int y = a; y <= z; y++) {
            const uint64_t f = fr[y + 1];
            const uint64_t n = ((f << 1) | (f >> 1) | fr[y] | fr[y + 2]) & walk[y] & ~vis[y + 1];
            nf[y + 1] = n;
            if (n) { l2 = std::min(l2, y); h2 = y; }
        }
        for (int y = a; y <= z; y++) { fr[y + 1] = nf[y + 1]; vis[y + 1] |= nf[y + 1]; }
        lo = l2; hi = h2;
    }
}
inline uint64_t nb4(const uint64_t* r, int y, int Hd) {           // tiles with a 4-neighbour in r
    uint64_t v = (r[y] << 1) | (r[y] >> 1);
    if (y > 0) v |= r[y - 1];
    if (y + 1 < Hd) v |= r[y + 1];
    return v;
}

// plan_paths, with the BFS on bitboards (same distances, then the same walk).
// passable: terrain EMPTY and (no building, or our conveyor / splitter); seeds: our core tiles.
void plan_paths_fast(const ObsMemory& m, const uint8_t* kr, std::vector<int8_t>& plan, std::vector<int>& src_best) {
    const int Wd = m.W, Hd = m.H, N = Wd * Hd;
    plan.assign(N, 0);
    src_best.assign(N, -1);
    static const int NX[4] = {0, 1, 0, -1}, NY[4] = {-1, 0, 1, 0};
    static const int8_t NDIR[4] = {1, 3, 5, 7};
    thread_local std::vector<int> dist, owner, load, path;
    thread_local std::vector<char> blocked;
    dist.resize(N); owner.assign(N, -1); load.assign(N, 0); blocked.assign(N, 0);
    path.clear();
    // kr bits: 1 empty, 2 ore, 4 building, 8 own core, 16 own conveyor / splitter, 32 own harvester
    uint64_t pass[BB], core[BB];
    for (int y = 0; y < Hd; y++) {
        uint64_t p = 0, c = 0;
        const uint8_t* k = kr + y * Wd;
        for (int x = 0; x < Wd; x++) {
            p |= uint64_t((k[x] & 1) && (!(k[x] & 4) || (k[x] & 16))) << x;
            c |= uint64_t((k[x] >> 3) & 1) << x;
        }
        pass[y] = p; core[y] = c;
    }
    bb_bfs(Wd, Hd, pass, core, dist.data());
    for (int pass_i = 0; pass_i < 2; pass_i++)
    for (int s = 0; s < N; s++) {
        if (!(kr[s] & 2)) continue;
        const bool harv = (kr[s] & 32) != 0;
        if ((kr[s] & 4) && !harv) continue;
        if (harv != (pass_i == 0)) continue;
        const int sx = s % Wd, sy = s / Wd;
        int best = -1, bd = 1 << 30;
        for (int k = 0; k < 4; k++) {
            const int nx = sx + NX[k], ny = sy + NY[k];
            if (nx < 0 || ny < 0 || nx >= Wd || ny >= Hd) continue;
            const int nt = ny * Wd + nx;
            if (dist[nt] >= 0 && dist[nt] < bd) { best = nt; bd = dist[nt]; }
        }
        if (best < 0 || bd == 0) continue;
        src_best[s] = best;
        path.clear();
        int c = best, joined = -1;
        while (dist[c] > 0) {
            if (plan[c] != 0 && joined < 0) joined = owner[c];
            const int x = c % Wd, y = c / Wd;
            int nxt = -1, kk = -1;
            for (int k = 0; k < 4; k++) {
                const int nx = x + NX[k], ny = y + NY[k];
                if (nx < 0 || ny < 0 || nx >= Wd || ny >= Hd) continue;
                const int nt = ny * Wd + nx;
                if (dist[nt] == dist[c] - 1) { nxt = nt; kk = k; break; }
            }
            if (plan[c] == 0) { plan[c] = NDIR[kk]; path.push_back(c); }
            if (dist[c] == 1 && joined < 0) joined = c;
            c = nxt;
        }
        for (int t : path) owner[t] = joined;
        if (harv && ++load[joined] == LINE_CAP) {
            for (int t = 0; t < N; t++) if (owner[t] == joined) { blocked[t] = 1; pass[t / Wd] &= ~(uint64_t(1) << (t % Wd)); }
            bb_bfs(Wd, Hd, pass, core, dist.data());
        }
    }
}

// route_info on plan_paths_fast (same code otherwise); kr as above, bit 64 conv_lost.
void route_info_fast(const ObsMemory& m, const uint8_t* kr, EncCache& c) {
    const int Wd = m.W, Hd = m.H, N = Wd * Hd;
    thread_local std::vector<int> src, miss, chain;
    plan_paths_fast(m, kr, c.plan, src);
    const std::vector<int8_t>& plan = c.plan;
    c.route.assign(N, 0); c.need.assign(N, 0);
    int harv_known = 0, harv_connected = 0, broken = 0;
    auto own_conv = [&](int t) { return (kr[t] & 16) != 0; };
    auto next_of = [&](int t) {
        const int d = plan[t], x = t % Wd, y = t / Wd;
        const int nx = x + (d == 3) - (d == 7), ny = y + (d == 5) - (d == 1);
        if (nx < 0 || ny < 0 || nx >= Wd || ny >= Hd) return -1;
        return ny * Wd + nx;
    };
    miss.assign(N, -1);
    for (int t0 = 0; t0 < N; t0++) {
        if (!plan[t0] || miss[t0] >= 0) continue;
        chain.clear();
        int cc = t0, base = 0;
        while (cc >= 0 && plan[cc] && miss[cc] < 0 && int(chain.size()) <= N) { chain.push_back(cc); cc = next_of(cc); }
        if (cc >= 0 && plan[cc] && miss[cc] >= 0) base = miss[cc];
        for (int i = int(chain.size()) - 1; i >= 0; i--) { base += own_conv(chain[i]) ? 0 : 1; miss[chain[i]] = base; }
    }
    for (int t = 0; t < N; t++) {
        const bool lost = (kr[t] & 64) != 0;
        if (plan[t]) {
            c.route[t] = lost ? 3 : own_conv(t) ? 2 : 1;
            c.need[t] = uint8_t(std::min(NEED_CAP, miss[t]));
            broken += lost ? 1 : 0;
        }
        if (src[t] >= 0) c.need[t] = uint8_t(std::min(NEED_CAP, miss[src[t]]));
        if (kr[t] & 32) {
            harv_known++;
            bool conn = src[t] >= 0 && miss[src[t]] == 0;
            const int x = t % Wd, y = t / Wd;
            static const int NX[4] = {0, 1, 0, -1}, NY[4] = {-1, 0, 1, 0};
            for (int k = 0; k < 4 && !conn; k++) {
                const int nx = x + NX[k], ny = y + NY[k];
                if (nx < 0 || ny < 0 || nx >= Wd || ny >= Hd) continue;
                conn = (kr[ny * Wd + nx] & 8) != 0;
            }
            harv_connected += conn ? 1 : 0;
        }
    }
    c.harv_known = harv_known; c.harv_conn = harv_connected; c.broken = broken;
}
}  // namespace

long encode_actor_fast(const Game& g, const ObsMemory& m, int actor, uint8_t* sp, int32_t* scalars) {
    if (m.W > BB || m.H > BB || m.W != g.W || m.H != g.H) {       // not a bitboard size: the reference
        thread_local std::vector<int32_t> ch, sc;
        encode_actor(g, m, actor, ch, sc);
        long oob = 0;
        for (int i = 0; i < ACTOR_SPATIAL; i++) { const int32_t v = ch[i]; oob += uint32_t(v) > 255u; sp[i] = uint8_t(v < 0 ? 0 : v > 255 ? 255 : v); }
        std::copy(sc.begin(), sc.end(), scalars);
        return oob;
    }
    OPT(op0);
    std::memset(sp, 0, ACTOR_SPATIAL);
    std::fill(scalars, scalars + ACTOR_SCALARS, 0);
    long oob = 0;
    auto put = [&](int idx, int v) { oob += uint32_t(v) > 255u; sp[idx] = uint8_t(v < 0 ? 0 : v > 255 ? 255 : v); };
    OPA(OP_E_ZERO, op0);
    const Entity& e = g.ents[actor];
    const int team = e.team;
    const int cx = e.x, cy = e.y;
    const int cs = PATCH * PATCH;
    const int Wd = m.W, Hd = m.H, N = Wd * Hd;
    const bool builder = e.type == BUILDER;

    for (int dy = -HALF; dy <= HALF; dy++) {
        const int y = cy + dy;
        if (y < 0 || y >= Hd) continue;
        for (int dx = -HALF; dx <= HALF; dx++) {
            const int x = cx + dx;
            if (x < 0 || x >= Wd) continue;
            const int t = y * Wd + x;
            const int cell = (dy + HALF) * PATCH + (dx + HALF);
            const int ter = m.terrain[t];
            const int tc = ter == T_UNKNOWN ? CH_TERRAIN - 1 : ter - 1;
            put((C_TERRAIN + tc) * cs + cell, 1);
            const bool hb = m.bld_id[t] >= 0, hu = m.bot_id[t] >= 0;
            if (hb) {
                const int bt = m.bld_type[t];
                if (m.bld_team[t] == team) put((C_OWN + bt) * cs + cell, 1);
                else if (bt != MINE) put((C_ENEMY + bt) * cs + cell, 1);
            }
            if (hu) {
                const bool own = m.bot_team[t] == team;
                put(((own ? C_OWN : C_ENEMY) + BUILDER) * cs + cell, 1);
                put((C_OCC + (own ? 0 : 1)) * cs + cell, 1);
            }
            put(C_STALE * cs + cell, m.seen_round[t] < 0 ? 255 : std::min(255, g.round - m.seen_round[t]));
            put(C_VISIT * cs + cell, m.visit_round[t] < 0 ? 255 : std::min(255, g.round - m.visit_round[t]));
            put(C_HIT * cs + cell, m.hit_round[t] < 0 ? HIT_CAP : std::min(HIT_CAP, g.round - m.hit_round[t]));
            put(C_MINE * cs + cell, m.emine[t]);
            if (hb || hu) {
                const int age = m.attr_seen_round[t] < 0 ? 255 : std::min(255, g.round - m.attr_seen_round[t]);
                if (hb) {
                    const int dir = m.bld_dir[t];
                    if (dir >= 0 && dir < CH_DIR) put((C_DIR + dir) * cs + cell, 1);
                    put(C_HP * cs + cell, m.bld_hp[t]);
                    put(C_ATTR_STALE * cs + cell, age);
                }
                if (hu) {
                    put((C_HP + 1) * cs + cell, m.bot_hp[t]);
                    put((C_ATTR_STALE + 1) * cs + cell, age);
                }
            }
        }
    }
    OPA(OP_E_PATCH, op0);

    // one pass over the memory: the planner's / nav fields' inputs per tile, the turret tiles, the walk bitboard
    thread_local std::vector<uint8_t> kr, kn, ec, flg;
    thread_local std::vector<int> turret_tiles, own_core, enemy_core, ec_set;
    kr.resize(N); kn.resize(N); flg.resize(N + 64);
    if (int(ec.size()) != N) { ec.assign(N, 0); ec_set.clear(); }
    for (int t : ec_set) ec[t] = 0;                     // only the tiles the last call set
    ec_set.clear();
    turret_tiles.clear(); own_core.clear(); enemy_core.clear();
    {
        // branch-free per tile (vectorized): the planner's / nav fields' input summaries
        // (kn's enemy-core bit added below), and flags: 1 walkable, 2 turret (a gunner /
        // sentinel / spike with a direction), 4 our core, 8 an enemy core
        const uint8_t* __restrict TER = m.terrain.data(); const int32_t* __restrict BID = m.bld_id.data();
        const int8_t* __restrict BT = m.bld_type.data(); const int8_t* __restrict BTM = m.bld_team.data();
        const int8_t* __restrict BD = m.bld_dir.data(); const uint8_t* __restrict CL = m.conv_lost.data();
        uint8_t* __restrict KR = kr.data(); uint8_t* __restrict KN = kn.data(); uint8_t* __restrict FL = flg.data();
        const int8_t tm8 = int8_t(team);
#pragma GCC ivdep
        for (int t = 0; t < N; t++) {
            const uint8_t ter = TER[t];
            const uint8_t hb = BID[t] >= 0;
            const int8_t bt = BT[t];
            const uint8_t own = BTM[t] == tm8;
            const uint8_t ore = (ter == T_ORE_TI) | (ter == T_ORE_VO);
            const uint8_t conv = (bt == CONVEYOR) | (bt == SPLITTER);
            const uint8_t wk = uint8_t(!((ter == T_WALL) | (ter == T_VOID))) & uint8_t(!hb | conv | (bt == MINE));
            const uint8_t core = hb & (bt == CORE);
            const uint8_t ocore = core & own;
            KR[t] = uint8_t((ter == T_EMPTY) | ore << 1 | hb << 2 | ocore << 3 | (hb & own & conv) << 4 | (hb & own & (bt == HARVESTER)) << 5 | (CL[t] != 0) << 6);
            KN[t] = uint8_t(wk | (ore & !hb) << 1 | ocore << 2);
            const uint8_t tu = hb & (BD[t] > int8_t(C)) & (BD[t] <= int8_t(NW)) & ((bt == GUNNER) | (bt == SENTINEL) | (bt == SPIKE));
            FL[t] = uint8_t(wk | tu << 1 | ocore << 2 | (core & !own) << 3);
        }
    }
    uint64_t walk[BB];
    for (int y = 0; y < Hd; y++) {
        const uint8_t* fr = flg.data() + y * Wd;
#if defined(__AVX512BW__)
        const __mmask64 lm = Wd >= 64 ? ~__mmask64(0) : (__mmask64(1) << Wd) - 1;
        const __m512i fv = _mm512_maskz_loadu_epi8(lm, fr);
        walk[y] = _mm512_test_epi8_mask(fv, _mm512_set1_epi8(1));
        for (uint64_t b = _mm512_test_epi8_mask(fv, _mm512_set1_epi8(14)); b; b &= b - 1) {
            const int x = __builtin_ctzll(b), t = y * Wd + x;
            if (fr[x] & 2) turret_tiles.push_back(t);
            if (fr[x] & 4) own_core.push_back(t);
            if (fr[x] & 8) enemy_core.push_back(t);
        }
#else
        uint64_t r = 0;
        for (int x = 0; x < Wd; x++) {
            const int t = y * Wd + x;
            r |= uint64_t(fr[x] & 1) << x;
            if (fr[x] & 2) turret_tiles.push_back(t);
            if (fr[x] & 4) own_core.push_back(t);
            if (fr[x] & 8) enemy_core.push_back(t);
        }
        walk[y] = r;
#endif
    }
    // enemy core tiles (as ObsMemory::enemy_core_tiles): 2 known, else 1 the
    // never-seen mirrors of our core under the symmetries still possible
    const bool ecore_known = !enemy_core.empty();
    if (ecore_known) { for (int t : enemy_core) { ec[t] = 2; ec_set.push_back(t); } }
    else
        for (int sy = 0; sy < 3; sy++) {
            if (!(m.sym_alive >> sy & 1)) continue;
            for (int t : own_core) {
                const int mt = m.mirror(t, sy);
                if (m.seen_round[mt] < 0 && !ec[mt]) { ec[mt] = 1; ec_set.push_back(mt); }
            }
        }
    for (int t : ec_set) kn[t] |= 8;
    if (!m.enc_cache.p) m.enc_cache.p = new EncCache();
    EncCache& cache = *m.enc_cache.p;
    if (cache.N != N) { cache.N = N; cache.route_ok = cache.nav_ok = false; }
    OPA(OP_E_ECORE, op0);

    // remembered turret geometry (as encode_actor)
    bool friendly_reaches_enemy_core = false, friendly_confirmed = false;
    bool enemy_reaches_friendly_core = false, enemy_confirmed = false;
    {
        thread_local std::vector<int> turret_ids;
        thread_local std::vector<std::pair<int, int>> targets;
        turret_ids.clear();
        for (int t : turret_tiles) {
            const int id = m.bld_id[t], type = m.bld_type[t], dir = m.bld_dir[t];
            bool duplicate = false;
            for (int v : turret_ids) if (v == id) { duplicate = true; break; }
            if (duplicate) continue;
            turret_ids.push_back(id);
            const int tx = t % Wd, ty = t / Wd;
            g.attack_tiles(type, tx, ty, dir, targets);
            for (const auto& target : targets) {
                const int x = target.first, y = target.second;
                if (!g.inb(x, y)) continue;
                const int dx = x - cx, dy = y - cy;
                const bool friendly = m.bld_team[t] == team;
                bool confirmed = m.attr_seen_round[t] == g.round && m.seen_round[t] == g.round;
                bool blocked = false;
                if (type == GUNNER || type == SENTINEL) {
                    const int steps = std::max(std::abs(x - tx), std::abs(y - ty));
                    const int sx = (x == tx) ? 0 : (x > tx ? 1 : -1);
                    const int sy = (y == ty) ? 0 : (y > ty ? 1 : -1);
                    for (int k = 1; k < steps; k++) {
                        const int q = (ty + sy * k) * Wd + tx + sx * k;
                        const bool fresh = m.seen_round[q] == g.round;
                        if (type == GUNNER && !fresh) confirmed = false;
                        if (type == GUNNER) {
                            const bool static_block = m.terrain[q] == T_WALL || m.terrain[q] == T_VOID;
                            const bool dynamic_block = fresh && (m.bld_id[q] >= 0 || m.bot_id[q] >= 0);
                            if (static_block || dynamic_block) { blocked = true; break; }
                        }
                    }
                }
                if (blocked) continue;
                const int target_t = y * Wd + x;
                if (m.bld_id[target_t] >= 0 && m.bld_type[target_t] == CORE) {
                    const bool target_friendly = m.bld_team[target_t] == team;
                    const bool core_confirmed = confirmed && m.seen_round[target_t] == g.round;
                    if (friendly && !target_friendly) {
                        friendly_reaches_enemy_core = true;
                        if (core_confirmed) friendly_confirmed = true;
                    } else if (!friendly && target_friendly) {
                        enemy_reaches_friendly_core = true;
                        if (core_confirmed) enemy_confirmed = true;
                    }
                }
                if (std::abs(dx) <= HALF && std::abs(dy) <= HALF) {
                    const int cell = (dy + HALF) * PATCH + dx + HALF;
                    sp[(C_THREAT + (friendly ? 0 : 1)) * cs + cell] = 1;
                    if (confirmed) sp[(C_THREAT + (friendly ? 2 : 3)) * cs + cell] = 1;
                }
            }
        }
    }
    OPA(OP_E_TURRET, op0);

    // edge rays (as encode_actor)
    const RayTable& rays = ray_table();
    for (int dy = -HALF; dy <= HALF; dy++) {
        for (int dx = -HALF; dx <= HALF; dx++) {
            if (std::abs(dx) != HALF && std::abs(dy) != HALF) continue;
            int32_t v[CH_RAY] = {0};
            const int bx = cx + dx, by = cy + dy;
            if (g.inb(bx, by)) {
                const auto& path = rays.off[(dy + HALF) * PATCH + (dx + HALF)];
                int seen_b[RAY_LEN], seen_u[RAY_LEN], nb = 0, nu = 0;
                auto seen = [](const int* a, int n, int x) { for (int i = 0; i < n; i++) if (a[i] == x) return true; return false; };
                int step = 0;
                for (auto& o : path) {
                    const int px = bx + o.first, py = by + o.second;
                    if (!g.inb(px, py)) break;
                    step++;
                    const int t = py * Wd + px;
                    const int ter = m.terrain[t];
                    if (!v[0] && (ter == T_WALL || ter == T_VOID)) v[0] = step;
                    if (!v[1] && ter == T_UNKNOWN) v[1] = step;
                    if (ter == T_ORE_TI) v[2]++;
                    if (ter == T_ORE_VO) v[3]++;
                    if (ter == T_UNKNOWN) v[10]++;
                    const int bid = m.bld_id[t];
                    if (bid >= 0 && !seen(seen_b, nb, bid)) {
                        seen_b[nb++] = bid;
                        const bool own = m.bld_team[t] == team;
                        if (own) v[4]++; else v[5]++;
                        const int bt = m.bld_type[t];
                        if (is_unit(bt)) { if (own) v[6]++; else v[7]++; }
                        if (bt == HARVESTER) { if (own) v[8]++; else v[9]++; }
                    }
                    const int uid = m.bot_id[t];
                    if (uid >= 0 && !seen(seen_u, nu, uid)) {
                        seen_u[nu++] = uid;
                        if (m.bot_team[t] == team) v[6]++; else v[7]++;
                    }
                }
            }
            const int cell = (dy + HALF) * PATCH + (dx + HALF);
            for (int k = 0; k < CH_RAY; k++) put((C_RAY + k) * cs + cell, v[k]);
        }
    }
    OPA(OP_E_RAYS, op0);

    // conveyor planner: cached while its inputs are unchanged
    if (!cache.route_ok || std::memcmp(cache.key_route.data(), kr.data(), size_t(N)) != 0) {
        cache.key_route.assign(kr.begin(), kr.end());
        route_info_fast(m, kr.data(), cache);
        cache.route_ok = true;
    }
    OPA(OP_E_ROUTE, op0);
    for (int dy = -HALF; dy <= HALF; dy++) {
        const int y = cy + dy;
        if (y < 0 || y >= Hd) continue;
        for (int dx = -HALF; dx <= HALF; dx++) {
            const int x = cx + dx;
            if (x < 0 || x >= Wd) continue;
            const int t = y * Wd + x, cell = (dy + HALF) * PATCH + (dx + HALF);
            if (builder) {
                put(C_PATH * cs + cell, cache.plan[t]);
                put(C_ROUTE * cs + cell, cache.route[t]);
                put(C_NEED * cs + cell, cache.need[t]);
            }
            put(C_ECORE * cs + cell, ec[t]);
            if (m.bot_id[t] >= 0 && m.bot_team[t] == team) {
                const int bid = m.bot_id[t];
                const int tag = (bid & (1 << 28)) ? (bid & 63) : int(uint32_t(bid) % 63u);
                const uint16_t msg = m.tag_msg[tag];
                for (int b = 0; b < MSG_BITS; b++) put((C_MSG + b) * cs + cell, (msg >> b) & 1);
            }
        }
    }
    OPA(OP_E_PATCH2, op0);

    // scalars (as encode_actor)
    for (int k = 0; k < 6; k++) scalars[k] = (e.type == k) ? 1 : 0;
    scalars[6] = e.max_hp ? (100 * e.hp) / e.max_hp : 0;
    scalars[7] = e.acd;
    scalars[8] = e.mcd;
    scalars[9] = g.round;
    const Team& me = g.teams[team];
    scalars[10] = me.ti;
    scalars[11] = me.vo;
    scalars[12] = me.ammo;
    scalars[13] = me.scale;
    scalars[14] = me.units;
    scalars[15] = m.core_alarm_round < 0 ? 15 : std::min(15, g.round - m.core_alarm_round);
    for (int i = 0; i < 16; i++) scalars[20 + i] = int32_t(me.store[i]);
    scalars[36] = friendly_reaches_enemy_core;
    scalars[37] = friendly_confirmed;
    scalars[38] = enemy_reaches_friendly_core;
    scalars[39] = enemy_confirmed;
    static const int COST_TYPES[10] = {CONVEYOR, SPLITTER, HARVESTER, BARRIER, GUNNER, SENTINEL, LAUNCHER, SPIKE, MINE, BUILDER};
    for (int i = 0; i < 10; i++) scalars[ACTOR_COSTS + i] = g.cost(team, COST_TYPES[i]);
    OPA(OP_E_SCAL, op0);

    if (builder) {
        // walking steps inside the patch: BFS from the builder over the patch's walkable cells (bitboard rows of 17)
        constexpr uint32_t ROW = (1u << PATCH) - 1;
        uint32_t pw[PATCH], vis[PATCH + 2] = {}, fr[PATCH + 2] = {}, nf[PATCH + 2] = {};
        for (int py = 0; py < PATCH; py++) {
            const int y = cy + py - HALF;
            if (y < 0 || y >= Hd) { pw[py] = 0; continue; }
            const int sh = cx - HALF;                    // patch bit 0 = map column cx - HALF
            const uint64_t r = walk[y];
            pw[py] = uint32_t((sh >= 0 ? r >> sh : r << -sh) & ROW);
        }
        fr[HALF + 1] = vis[HALF + 1] = 1u << HALF;
        for (int d = 0;; d++) {
            bool any = false;
            for (int py = 0; py < PATCH; py++)
                for (uint32_t b = fr[py + 1]; b; b &= b - 1) put(C_WALK * cs + py * PATCH + __builtin_ctz(b), std::min(255, d + 1));
            for (int py = 0; py < PATCH; py++) {
                const uint32_t f = fr[py + 1];
                const uint32_t n = (((f << 1) | (f >> 1)) & ROW | fr[py] | fr[py + 2]) & pw[py] & ~vis[py + 1];
                nf[py + 1] = n; any |= n != 0;
            }
            if (!any) break;
            for (int py = 0; py < PATCH; py++) { fr[py + 1] = nf[py + 1]; vis[py + 1] |= nf[py + 1]; }
        }
    }
    OPA(OP_E_WALK, op0);

    // navigation: the three distance fields, cached while their inputs are unchanged
    scalars[S_CLOCK] = 0;
    if (builder && (!cache.nav_ok || std::memcmp(cache.key_nav.data(), kn.data(), size_t(N)) != 0)) {
        cache.key_nav.assign(kn.begin(), kn.end());
        uint64_t tg[BB], seed[BB];
        for (int k = 0; k < NAV_TARGETS; k++) {
            const uint8_t bit = uint8_t(2u << k);        // kn bits: 2 free ore, 4 our core, 8 enemy core (ec)
            for (int y = 0; y < Hd; y++) {
                uint64_t r = 0;
                const uint8_t* kk = kn.data() + y * Wd;
                for (int x = 0; x < Wd; x++) r |= uint64_t((kk[x] & bit) != 0) << x;
                tg[y] = r;
            }
            for (int y = 0; y < Hd; y++) seed[y] = walk[y] & nb4(tg, y, Hd);
            cache.nav[k].resize(N);
            bb_bfs(Wd, Hd, walk, seed, cache.nav[k].data());
        }
        cache.nav_ok = true;
    }
    for (int k = 0; k < NAV_TARGETS; k++) {
        int d = 255, f[4] = {0, 0, 0, 0};
        if (builder) {
            const int16_t* dist = cache.nav[k].data();
            const int a = cy * Wd + cx;
            if (dist[a] >= 0) {
                d = std::min(254, int(dist[a]));
                static const int NX[4] = {0, 1, 0, -1}, NY[4] = {-1, 0, 1, 0};
                for (int j = 0; j < 4; j++) {
                    const int nx = cx + NX[j], ny = cy + NY[j];
                    if (!g.inb(nx, ny)) continue;
                    const int nd = dist[ny * Wd + nx];
                    f[j] = nd >= 0 && nd < dist[a];
                }
            }
        }
        scalars[S_NAV + 5 * k] = d;
        for (int j = 0; j < 4; j++) scalars[S_NAV + 5 * k + 1 + j] = f[j];
    }
    scalars[S_ECORE_KNOWN] = ecore_known;
    scalars[S_ECON] = cache.harv_known; scalars[S_ECON + 1] = cache.harv_conn; scalars[S_ECON + 2] = std::min(255, cache.broken);
    for (int b = 0; b < MSG_BITS; b++) scalars[S_MYMSG + b] = (m.my_msg >> b) & 1;
    OPA(OP_E_NAV, op0);
    return oob;
}

// ---------------------------------------------------------------- critic
static void critic_scalars(const Game& g, std::vector<int32_t>& scalars) {
    scalars.assign(CRITIC_SCALARS, 0);
    scalars[0] = g.round;
    for (int t = 0; t < 2; t++) {
        const Team& m = g.teams[t];
        int o = 1 + 5 * t;
        scalars[o] = m.ti;
        scalars[o + 1] = m.vo;
        scalars[o + 2] = m.ammo;
        scalars[o + 3] = m.scale;
        scalars[o + 4] = m.units;
    }
    int base = 11;
    for (auto& ent : g.ents) {
        if (!ent.alive) continue;
        scalars[base + ent.team * NTYPES + ent.type]++;
    }
    const int e = base + 2 * NTYPES;
    scalars[e + 0] = std::max(0, g.max_turns - g.round);                  // rounds left
    scalars[e + 1] = g.teams[0].ti_collected;
    scalars[e + 2] = g.teams[1].ti_collected;
    scalars[e + 3] = g.teams[0].vo_collected;
    scalars[e + 4] = g.teams[1].vo_collected;
    scalars[e + 5] = g.teams[0].ti_collected - g.teams[1].ti_collected;   // first tie-break
    scalars[e + 6] = g.teams[0].ti - g.teams[1].ti;                        // third tie-break
    for (int t = 0; t < 2; t++) {                                          // core HP per team
        const int c = g.teams[t].core;
        scalars[CRITIC_CORE_HP + t] = (c >= 0 && c < int(g.ents.size()) && g.ents[c].alive) ? g.ents[c].hp : 0;
    }
}

void encode_critic(const Game& g, std::vector<int32_t>& ch, std::vector<int32_t>& scalars) {
    ch.assign(CRITIC_SPATIAL, 0);
    const int cs = CRITIC_PAD * CRITIC_PAD;
    for (int y = 0; y < g.H && y < CRITIC_PAD; y++) {
        for (int x = 0; x < g.W && x < CRITIC_PAD; x++) {
            int t = y * g.W + x;
            int cell = y * CRITIC_PAD + x;
            int e = g.env[t];
            int tc = e == EMPTY ? 0 : e == WALL ? 1 : e == ORE_TI ? 2 : e == ORE_VO ? 3 : 4;
            ch[(size_t)(0 + tc) * cs + cell] = 1;
            int b = g.bld[t];
            if (b >= 0) {
                const Entity& eb = g.ents[b];
                int bt = eb.type, tm = eb.team;
                ch[(size_t)(CC_TERRAIN + (tm == 0 ? 0 : CC_OWN) + bt) * cs + cell] = 1;
                ch[(size_t)(CC_BHP + 0) * cs + cell] = eb.max_hp ? (100 * eb.hp) / eb.max_hp : 0;
                ch[(size_t)(CC_BHP + 2) * cs + cell] = eb.dir <= 8 ? eb.dir : 0;
                ch[(size_t)(CC_BHP + 3) * cs + cell] = bt == HARVESTER ? eb.hcd : eb.acd;
                ch[(size_t)(CC_BHP + 6) * cs + cell] = (bt == CONVEYOR || bt == SPLITTER) ? eb.stored : 0;
            }
            int u = g.bot[t];
            if (u >= 0) {
                const Entity& eu = g.ents[u];
                int tm = eu.team;
                ch[(size_t)(CC_TERRAIN + (tm == 0 ? 0 : CC_OWN) + BUILDER) * cs + cell] = 1;
                ch[(size_t)(CC_TERRAIN + CC_OWN + CC_ENEMY + tm) * cs + cell] = 1;
                ch[(size_t)(CC_BHP + 1) * cs + cell] = eu.max_hp ? (100 * eu.hp) / eu.max_hp : 0;
                ch[(size_t)(CC_BHP + 4) * cs + cell] = eu.acd;
                ch[(size_t)(CC_BHP + 5) * cs + cell] = eu.mcd;
            }
        }
    }
    critic_scalars(g, scalars);
}

void encode_critic_packed(const Game& g, std::vector<uint32_t>& pk, std::vector<int32_t>& scalars) {
    // (channel, cell, value) in cell order, then a stable counting sort by channel:
    // the entries in position order, as packing encode_critic's board
    constexpr int cs = CRITIC_PAD * CRITIC_PAD;
    thread_local std::vector<uint32_t> raw;       // channel << 24 | cell << 8 | uint8 value
    raw.clear();
    int cnt[CRITIC_CH + 1] = {};
    auto put = [&](int c, int cell, int v) {
        const uint8_t b = uint8_t(v);
        if (!b) return;
        raw.push_back(uint32_t(c) << 24 | uint32_t(cell) << 8 | b);
        cnt[c + 1]++;
    };
    for (int y = 0; y < g.H && y < CRITIC_PAD; y++) {
        for (int x = 0; x < g.W && x < CRITIC_PAD; x++) {
            const int t = y * g.W + x;
            const int cell = y * CRITIC_PAD + x;
            const int e = g.env[t];
            put(e == EMPTY ? 0 : e == WALL ? 1 : e == ORE_TI ? 2 : e == ORE_VO ? 3 : 4, cell, 1);
            const int b = g.bld[t];
            if (b >= 0) {
                const Entity& eb = g.ents[b];
                const int bt = eb.type, tm = eb.team;
                put(CC_TERRAIN + (tm == 0 ? 0 : CC_OWN) + bt, cell, 1);
                put(CC_BHP + 0, cell, eb.max_hp ? (100 * eb.hp) / eb.max_hp : 0);
                put(CC_BHP + 2, cell, eb.dir <= 8 ? eb.dir : 0);
                put(CC_BHP + 3, cell, bt == HARVESTER ? eb.hcd : eb.acd);
                put(CC_BHP + 6, cell, (bt == CONVEYOR || bt == SPLITTER) ? eb.stored : 0);
            }
            const int u = g.bot[t];
            if (u >= 0) {
                const Entity& eu = g.ents[u];
                const int tm = eu.team;
                put(CC_TERRAIN + (tm == 0 ? 0 : CC_OWN) + BUILDER, cell, 1);
                put(CC_TERRAIN + CC_OWN + CC_ENEMY + tm, cell, 1);
                put(CC_BHP + 1, cell, eu.max_hp ? (100 * eu.hp) / eu.max_hp : 0);
                put(CC_BHP + 4, cell, eu.acd);
                put(CC_BHP + 5, cell, eu.mcd);
            }
        }
    }
    for (int c = 0; c < CRITIC_CH; c++) cnt[c + 1] += cnt[c];
    pk.resize(raw.size());
    for (uint32_t r : raw) {
        const int c = int(r >> 24);
        pk[cnt[c]++] = uint32_t(c * cs + int(r >> 8 & 0xFFFF)) << 8 | (r & 255u);
    }
    critic_scalars(g, scalars);
}

}  // namespace fe
