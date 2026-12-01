"""Factorized action heads, production side. Mirrors rl/sim/florent_heads.cpp
exactly (rl/tests/heads_parity.py checks masks, choices and actions).

Each acting type has a mode head plus sub-heads used only for the chosen mode;
each head is its own masked categorical. Only the standard library and the
official controller API are used.
"""
import math

# head ids and sizes (checkpoint ABI, same order as the C++ enum)
(HC_SPAWN, HC_CONVERT, HB_MODE, HB_MOVE, HB_BTYPE, HB_BTILE, HB_BDIR, HB_ATTACK, HB_HEAL,
 HB_DESTROY, HG_MODE, HG_FIRE, HG_ROTATE, HS_MODE, HS_FIRE, HL_MODE, HL_BOT, HL_DEST) = range(18)
HB_MSG = 18                       # builder intention: one head, 10 options (msg = 1 << choice)
DESTRUCT_PERIOD = 3               # turret self-destruct decisions (as C++ destruct_turn)
MSG_BITS, MSG_PERIOD = 10, 5
HEAD_SIZE = [13, 5, 6, 4, 9, 4, 8, 4, 4, 4, 3, 5, 8, 2, 5, 2, 8, 120, MSG_BITS]
P_CORE, P_BUILDER, P_GUNNER, P_SENTINEL, P_LAUNCHER = range(5)
POLICY_HEADS = [
    [HC_SPAWN, HC_CONVERT],
    [HB_MODE, HB_MOVE, HB_BTYPE, HB_BTILE, HB_BDIR, HB_ATTACK, HB_HEAL, HB_DESTROY, HB_MSG],
    [HG_MODE, HG_FIRE, HG_ROTATE],
    [HS_MODE, HS_FIRE],
    [HL_MODE, HL_BOT, HL_DEST],
]

# engine enums
C, N, NE, E, SE, S, SW, W, NW = range(9)
DXY = [(0, 0), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1)]
CARD4 = (N, E, S, W)
BUILDER, CORE, GUNNER, SENTINEL, LAUNCHER, SPIKE = range(6)
CONVEYOR, SPLITTER, HARVESTER, BARRIER, MINE = range(6, 11)
MAX_LAUNCHERS = 3   # launcher cap (as florent_heads.hpp)
BUILD_ORDER = (CONVEYOR, SPLITTER, HARVESTER, GUNNER, SENTINEL, LAUNCHER, SPIKE, BARRIER, MINE)
DIRECTIONAL = frozenset((CONVEYOR, SPLITTER, GUNNER, SENTINEL))
CONVERT_PCT = (0, 10, 25, 50, 100)
TYPE_NAMES = ["BUILDER_BOT", "CORE", "GUNNER", "SENTINEL", "LAUNCHER", "SPIKE",
              "CONVEYOR", "SPLITTER", "HARVESTER", "BARRIER", "MINE"]
POLICY_OF_TYPE = {CORE: P_CORE, BUILDER: P_BUILDER, GUNNER: P_GUNNER, SENTINEL: P_SENTINEL, LAUNCHER: P_LAUNCHER}


def head_offset(policy, head):
    off = 0
    for h in POLICY_HEADS[policy]:
        if h == head:
            return off
        off += HEAD_SIZE[h]
    return -1


def policy_logit_count(policy):
    return sum(HEAD_SIZE[h] for h in POLICY_HEADS[policy])


# ---- controller adapter (official fcode types) -------------------------------
class Api:
    def __init__(self, ct):
        from fcode import Direction, EntityType, Position
        self.ct, self.P = ct, Position
        self.D = {}
        for d in Direction:
            dd = d.delta()
            if dd in DXY:
                self.D[DXY.index(dd)] = d
        self.T = {i: getattr(EntityType, n) for i, n in enumerate(TYPE_NAMES)}
        self.Dinv = {v: k for k, v in self.D.items()}
        self.Tinv = {v: k for k, v in self.T.items()}

        self.cache = {}
        # Conveyor planner mask (docs/rl-layout.md): planned conveyor direction
        # (Dir code, 0 none) of the 4 adjacent tiles N E S W, from the actor
        # observation's path channel (encoder C_PATH). None: no restriction.
        self.plan4 = None
        # launcher cap: own launchers known to the unit (encoder memory + team bus);
        # a launcher may be built only while fewer than MAX_LAUNCHERS. None: no cap.
        self.own_launchers = None
        # target knowledge (docs/masks.md, Targets in florent_heads.hpp): None, or
        # dict(core=set of (x, y), bld=set of (x, y), own_turrets=int). Sentinels
        # only facing a line reaching a known enemy core tile, gunners only facing
        # a known enemy building before any wall, convert only with own turrets.
        self.targets = None

    def once(self, key, fn):
        """Legal-option tables are computed once per turn and shared."""
        if key not in self.cache:
            self.cache[key] = fn()
        return self.cache[key]

    def call(self, name, *args):
        try:
            return bool(getattr(self.ct, name)(*args))
        except Exception:
            return False

    def inb(self, x, y):
        return 0 <= x < self.ct.get_map_width() and 0 <= y < self.ct.get_map_height()


def _type(api):
    return api.Tinv[api.ct.get_entity_type()]


# ---- legal options -------------------------------------------------------------
def core_opts(api):
    return api.once('core_opts', lambda: _core_opts(api))


def _core_opts(api):
    ct = api.ct
    p = ct.get_position()
    spawn, sx = [1], [None]
    for dy in range(-1, 3):
        for dx in range(-1, 3):
            if 0 <= dx <= 1 and 0 <= dy <= 1:
                continue
            x, y = p.x + dx, p.y + dy
            sx.append((x, y))
            spawn.append(int(api.inb(x, y) and api.call("can_spawn", api.P(x, y))))
    vo = ct.get_global_voltium()
    conv, amount = [1], [0]
    for pct in CONVERT_PCT[1:]:
        a = (vo * pct + 99) // 100
        amount.append(a)
        conv.append(int(vo > 0 and a > 0 and api.call("can_convert_ammo", a)))
    # Voltium has no other use than ammo: always convert all of it (as in C++)
    conv = [0, 0, 0, 0, 1] if conv[4] else [1, 0, 0, 0, 0]
    return spawn, sx, conv, amount


def builder_opts(api):
    return api.once('builder_opts', lambda: _builder_opts(api))


def _builder_opts(api):
    p = api.ct.get_position()
    tiles = [(p.x + DXY[d][0], p.y + DXY[d][1]) for d in CARD4]
    move = [int(api.call("can_move", api.D[d])) for d in CARD4]
    attack, heal, destroy = [], [], []
    ct = api.ct
    build = [[[0] * 8 for _ in range(4)] for _ in range(9)]
    for i, (x, y) in enumerate(tiles):
        inb = api.inb(x, y)
        q = api.P(x, y)
        # hidden enemy mine: no building visible to us, yet can_fire is True (the
        # official can_fire only needs a building on the tile; checked in fcode).
        # Probed before acting (can_fire needs a builder that can still act and 2 Ti).
        can_hit = inb and api.call("can_fire", q)
        hidden_mine = can_hit and _safe(lambda: ct.get_tile_building_id(q)) is None
        if hidden_mine:
            move[i] = 0                          # never step on it
        # attack a hidden mine only where it blocks the conveyor plan (as in C++)
        mine_blocks = hidden_mine and api.plan4 is not None and api.plan4[i] != 0
        attack.append(int(can_hit and (mine_blocks or _enemy_building_on(api, x, y))))
        # next to an enemy spike: no heal there, and the only build there is a spike
        spiked = inb and _enemy_spike_near(api, x, y)
        # (except healing our own spike there: a spike duel)
        no_heal = spiked
        if spiked:
            hb = _safe(lambda: ct.get_tile_building_id(q))
            no_heal = not (hb is not None and ct.get_team(hb) == ct.get_team() and api.Tinv[ct.get_entity_type(hb)] == SPIKE)
        heal.append(int(inb and not no_heal and api.call("can_heal", q)))
        destroy.append(0)                        # builders never destroy (turrets self-destruct: decide_destruct)
        if not inb:
            continue
        for t, typ in enumerate(BUILD_ORDER):
            if spiked and typ != SPIKE:
                continue
            if typ == LAUNCHER and api.own_launchers is not None and api.own_launchers >= MAX_LAUNCHERS:
                continue
            if typ == GUNNER:                    # gunners removed
                continue
            if typ == SENTINEL and api.targets is None:
                continue                         # only aimed at a known enemy core; the gate decides (as in C++)
            if typ in DIRECTIONAL:
                planned = api.plan4 is not None and typ in (CONVEYOR, SPLITTER)
                for d in range(8):
                    if planned and api.plan4[i] != d + 1:
                        continue
                    if typ in (CONVEYOR, SPLITTER) and not conveyor_end_ok(api, x, y, d + 1):
                        continue
                    if api.targets is not None and typ in (GUNNER, SENTINEL) and not _aims(api, typ, x, y, d + 1):
                        continue
                    build[t][i][d] = int(api.call("can_build", api.T[typ], q, api.D[d + 1]))
            else:
                build[t][i][0] = int(api.call("can_build", api.T[typ], q, None))
    return move, attack, heal, destroy, build, tiles


def _aims(api, typ, x, y, d):
    """A sentinel / gunner built at (x, y) facing Dir d aims at a target (as aims in C++)."""
    from fcode import Environment
    tg = api.targets
    diag = d % 2 == 0
    n = (4 if diag else 5) if typ == SENTINEL else (2 if diag else 3)
    dx, dy = DXY[d]
    for k in range(1, n + 1):
        xx, yy = x + dx * k, y + dy * k
        if not api.inb(xx, yy):
            return False
        if typ == SENTINEL:
            if (xx, yy) in tg["core"]:
                return True
            continue
        if (xx, yy) in tg["bld"]:
            return True
        if _safe(lambda: api.ct.get_tile_env(api.P(xx, yy))) == Environment.WALL:
            return False
    return False


def line_opts(api, typ):
    return api.once('line_opts', lambda: _line_opts(api, typ))


_T_UNKNOWN, _T_WALL, _T_VOID = 0, 2, 5   # encoder.py ObsTerrain codes


def _crossing_launcher(api, lx, ly):
    """A launcher that throws across terrain a builder cannot walk (as crossing_launcher in C++)."""
    tg = api.targets
    if tg is None or tg.get("terrain") is None:
        return True
    ter, W, H, R = tg["terrain"], tg["W"], tg["H"], 8
    S = 2 * R + 1

    def walk(x, y):
        t = ter[y * W + x]
        return t != _T_WALL and t != _T_VOID
    seen = bytearray(S * S)
    q = []
    for k in range(1, 9):
        x, y = lx + DXY[k][0], ly + DXY[k][1]
        if x < 0 or y < 0 or x >= W or y >= H or not walk(x, y):
            continue
        c = (y - ly + R) * S + (x - lx + R)
        if not seen[c]:
            seen[c] = 1
            q.append(c)
    h = 0
    while h < len(q):
        cx, cy = q[h] % S, q[h] // S
        h += 1
        for nx, ny in ((cx, cy - 1), (cx + 1, cy), (cx, cy + 1), (cx - 1, cy)):
            if nx < 0 or ny < 0 or nx >= S or ny >= S:
                continue
            x, y = lx + nx - R, ly + ny - R
            if x < 0 or y < 0 or x >= W or y >= H or (x == lx and y == ly) or not walk(x, y):
                continue
            c = ny * S + nx
            if not seen[c]:
                seen[c] = 1
                q.append(c)
    for dy in range(-5, 6):
        for dx in range(-5, 6):
            if dx * dx + dy * dy > 26 or (dx == 0 and dy == 0):
                continue
            x, y = lx + dx, ly + dy
            if x < 0 or y < 0 or x >= W or y >= H:
                continue
            t = ter[y * W + x]
            if t in (_T_UNKNOWN, _T_WALL, _T_VOID):
                continue
            if not seen[(dy + R) * S + (dx + R)]:
                return True
    return False


def _destroyable(api, x, y):
    """What a builder may destroy on (x, y): our own barrier or mine, our own launcher
    that does not cross unwalkable terrain, or our own spike with no visible enemy
    building or builder on its 8 neighbours (as destroyable in C++)."""
    ct = api.ct
    b = _safe(lambda: ct.get_tile_building_id(api.P(x, y)))
    if b is None or ct.get_team(b) != ct.get_team():
        return False
    bt = api.Tinv[ct.get_entity_type(b)]
    if bt in (BARRIER, MINE):                     # our barriers / mines: always
        return True
    if bt == LAUNCHER:
        return not _crossing_launcher(api, x, y)
    if bt != SPIKE:
        return False
    for d in range(1, 9):
        xx, yy = x + DXY[d][0], y + DXY[d][1]
        if not api.inb(xx, yy):
            continue
        q = api.P(xx, yy)
        u = _safe(lambda: ct.get_tile_builder_bot_id(q))
        c = _safe(lambda: ct.get_tile_building_id(q))
        if (u is not None and ct.get_team(u) != ct.get_team()) or (c is not None and ct.get_team(c) != ct.get_team()):
            return False
    return True


def _enemy_spike_near(api, x, y):
    """A visible enemy spike on one of the 8 tiles around (x, y) (as enemy_spike_near in C++)."""
    ct = api.ct
    for d in range(1, 9):
        xx, yy = x + DXY[d][0], y + DXY[d][1]
        if not api.inb(xx, yy):
            continue
        b = _safe(lambda: ct.get_tile_building_id(api.P(xx, yy)))
        if b is not None and ct.get_team(b) != ct.get_team() and api.Tinv[ct.get_entity_type(b)] == SPIKE:
            return True
    return False


def _enemy_building_on(api, x, y):
    """A visible enemy building on (x, y): what a builder attack damages (as enemy_building_on in C++)."""
    if not api.inb(x, y):
        return False
    ct = api.ct
    b = _safe(lambda: ct.get_tile_building_id(api.P(x, y)))
    return b is not None and ct.get_team(b) != ct.get_team()


def _enemy_hit(api, x, y):
    """What a turret shot on (x, y) hits (the builder bot, else the building) is a
    visible enemy (as enemy_hit in C++)."""
    if not api.inb(x, y):
        return False
    ct = api.ct
    q = api.P(x, y)
    u = _safe(lambda: ct.get_tile_builder_bot_id(q))
    hit = u if u is not None else _safe(lambda: ct.get_tile_building_id(q))
    return hit is not None and ct.get_team(hit) != ct.get_team()


def _line_opts(api, typ):
    """Fire only at a visible enemy; a gunner rotates only to a direction whose
    line (3 straight, 2 diagonal) first meets an enemy. As line_opts in C++."""
    ct = api.ct
    p = ct.get_position()
    dd = ct.get_direction().delta()
    fire, fxy = [], []
    for k in range(1, 6):
        x, y = p.x + dd[0] * k, p.y + dd[1] * k
        fxy.append((x, y))
        fire.append(int(api.inb(x, y) and _enemy_hit(api, x, y) and api.call("can_fire", api.P(x, y))))
    rot = [0] * 8
    if typ == GUNNER:
        from fcode import Environment
        for d in range(8):
            if not api.call("can_rotate", api.D[d + 1]):
                continue
            dx, dy = DXY[d + 1]
            for k in range(1, (3 if d % 2 == 0 else 2) + 1):
                x, y = p.x + dx * k, p.y + dy * k
                if not api.inb(x, y):
                    break
                q = api.P(x, y)
                if _safe(lambda: ct.get_tile_env(q)) == Environment.WALL:
                    break
                if _enemy_hit(api, x, y):
                    rot[d] = 1
                    break
                if _safe(lambda: ct.get_tile_builder_bot_id(q)) is not None or _safe(lambda: ct.get_tile_building_id(q)) is not None:
                    break
    return fire, fxy, rot


def launcher_opts(api):
    return api.once('launcher_opts', lambda: _launcher_opts(api))


def _launcher_opts(api):
    ct = api.ct
    p = ct.get_position()
    dests = [(p.x + dx, p.y + dy) for dy in range(-5, 6) for dx in range(-5, 6) if dx or dy]
    bots, ok, botm = [], [], []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if not dx and not dy:
                continue
            bx, by = p.x + dx, p.y + dy
            bots.append((bx, by))
            row = [0] * 120
            has = api.inb(bx, by) and _safe(lambda: ct.get_tile_builder_bot_id(api.P(bx, by))) is not None
            if has:
                for k, (tx, ty) in enumerate(dests):
                    if api.inb(tx, ty) and api.call("can_launch", api.P(bx, by), api.P(tx, ty)):
                        row[k] = 1
            ok.append(row)
            botm.append(int(any(row)))
    # pit launcher: on the edge of a pit 1-2 wide it only throws our own builder
    # (the first one next to it) across the pit, to any legal tile there (as launcher_opts in C++)
    pit = _safe(lambda: ct.get_pit())
    if pit and 1 <= pit[2] <= 2:
        axis, at, w = pit
        c = p.x if axis == "x" else p.y
        west, east = c == at - 1, c == at + w
        if west or east:
            me = ct.get_team()
            taken = False
            for b, (bx, by) in enumerate(bots):
                u = _safe(lambda: ct.get_tile_builder_bot_id(api.P(bx, by))) if api.inb(bx, by) else None
                mine = not taken and u is not None and ct.get_team(u) == me
                row = []
                for k, (tx, ty) in enumerate(dests):
                    tc = tx if axis == "x" else ty
                    across = (tc >= at + w) if west else (tc < at)
                    row.append(int(mine and across and ok[b][k]))
                ok[b] = row
                botm[b] = int(any(row))
                if any(row):
                    taken = True
    return botm, ok, bots, dests


def _safe(fn):
    try:
        return fn()
    except Exception:
        return None


def has_choice(api):
    t = _type(api)
    if t == CORE:
        spawn, _, conv, _ = core_opts(api)
        return any(spawn[1:]) or any(conv[1:])
    if t == BUILDER:
        move, attack, heal, destroy, build, _ = builder_opts(api)
        return any(move) or any(attack) or any(heal) or any(destroy) or any(any(any(r) for r in tt) for tt in build)
    if t in (GUNNER, SENTINEL):
        fire, _, rot = line_opts(api, t)
        return any(fire) or any(rot)
    if t == LAUNCHER:
        return any(launcher_opts(api)[0])
    return False


def sentinel_gate(api):
    """('build', SENTINEL, x, y, dir) a builder can do, aimed at a known enemy core
    tile (the first legal tile / direction), else None. As sentinel_gate in C++."""
    if _type(api) != BUILDER or api.targets is None:
        return None
    if api.ct.get_global_ammo() < 10:        # no ammo for one shot: no gate call (as C++)
        return None
    _, _, _, _, build, tiles = builder_opts(api)
    st = BUILD_ORDER.index(SENTINEL)
    for i, (x, y) in enumerate(tiles):
        for dd in range(8):
            if build[st][i][dd]:
                return ("build", SENTINEL, x, y, dd + 1)
    return None


def conveyor_end_ok(api, x, y, d):
    """A conveyor / splitter on (x, y) facing Dir d grows a line from one of its
    ends: the faced tile holds our core / conveyor / splitter, or a neighbour holds
    ore with no building or our harvester, or our conveyor / splitter facing (x, y).
    As conveyor_end_ok in C++."""
    from fcode import Environment
    ct = api.ct
    me = ct.get_team()

    def bld(xx, yy):
        if not api.inb(xx, yy):
            return None
        return _safe(lambda: ct.get_tile_building_id(api.P(xx, yy)))

    def own(xx, yy):
        b = bld(xx, yy)
        return b if b is not None and ct.get_team(b) == me else None

    dx, dy = DXY[d]
    f = own(x + dx, y + dy)
    if f is not None and api.Tinv[ct.get_entity_type(f)] in (CORE, CONVEYOR, SPLITTER):
        return True
    for k in CARD4:
        nx, ny = x + DXY[k][0], y + DXY[k][1]
        if not api.inb(nx, ny):
            continue
        env = _safe(lambda: ct.get_tile_env(api.P(nx, ny)))
        if env in (Environment.ORE_TITANIUM, Environment.ORE_VOLTIUM) and bld(nx, ny) is None:
            return True
        b = own(nx, ny)
        if b is None:
            continue
        bt = api.Tinv[ct.get_entity_type(b)]
        if bt == HARVESTER:
            return True
        if bt in (CONVEYOR, SPLITTER):
            bd = api.Dinv.get(_safe(lambda: ct.get_direction(b)), 0)
            if 1 <= bd <= 8 and nx + DXY[bd][0] == x and ny + DXY[bd][1] == y:
                return True
    return False


def msg_turn(rnd, entity_id):
    """A builder chooses its intention on rounds where (round + id) % MSG_PERIOD == 0 (as msg_turn in C++)."""
    return (rnd + entity_id) % MSG_PERIOD == 0


def decide_msg(builder_logits, choose=None):
    """One of 10 intentions from the builder logit row: (msg = 1 << choice, records). As decide_msg in C++."""
    choose = choose or (lambda head, l, m: argmax_choice(l, m))
    off = head_offset(P_BUILDER, HB_MSG)
    mask = [1] * MSG_BITS
    c, lp = choose(HB_MSG, list(builder_logits[off:off + MSG_BITS]), mask)
    return 1 << c, [(HB_MSG, mask, c, lp)]


def needs_forward(api, has_choice):
    """A learned unit needs a forward when it has a choice, or it is a builder on its
    intention turn (as needs_forward in C++)."""
    if has_choice:
        return True
    return _type(api) == BUILDER and msg_turn(api.ct.get_current_round(), api.ct.get_id())


def decide_turn(api, logits, msg_only=False, choose=None):
    """decide() (skipped when msg_only), then on a builder's intention turn the 10
    intention bits from the same logit row: (actions, records, msg or None).
    As decide_turn in C++."""
    if callable(logits):
        logits = logits()
    actions, records = ([], []) if msg_only else decide(api, logits, choose)
    msg = None
    if (_type(api) == BUILDER and msg_turn(api.ct.get_current_round(), api.ct.get_id())
            and len(logits) >= policy_logit_count(P_BUILDER)):   # (a student from before the intention heads has none)
        msg, mrec = decide_msg(logits, choose)
        records = records + mrec
    return actions, records, msg


def decide_gate(gate_logits, build, choose=None):
    """The gate's 2-option head (HS_MODE: 0 no, 1 place). Returns (actions, records). As decide_gate in C++."""
    choose = choose or (lambda head, l, m: argmax_choice(l, m))
    c, lp = choose(HS_MODE, list(gate_logits[:2]), [1, 1])
    return ([build] if c == 1 else []), [(HS_MODE, [1, 1], c, lp)]


def spike_action(api, first_turn=False):
    """Scripted turrets (as spike_action in C++). Spike: fire only when a visible
    enemy (builder or building) is on a neighbour (the shot hits every enemy
    around, hidden mines included). Sentinel: fire only at a visible enemy core
    tile on its line. On its first turn a spike fires once anyway.
    Returns ('fire', x, y) or None (then maybe a destruct_turn)."""
    ct = api.ct
    if _type(api) == SENTINEL:
        fire, fxy, _ = line_opts(api, SENTINEL)
        me = ct.get_team()
        for k in range(5):
            if not fire[k]:
                continue
            x, y = fxy[k]
            b = _safe(lambda: ct.get_tile_building_id(api.P(x, y)))
            if b is not None and ct.get_team(b) != me and api.Tinv.get(ct.get_entity_type(b)) == CORE:
                return ("fire", x, y)
        return None
    p = ct.get_position()
    me = ct.get_team()
    if first_turn:                               # first turn: fire once anyway (clears hidden mines)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if not dx and not dy:
                    continue
                x, y = p.x + dx, p.y + dy
                if api.inb(x, y) and api.call("can_fire", api.P(x, y)):
                    return ("fire", x, y)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if not dx and not dy:
                continue
            x, y = p.x + dx, p.y + dy
            if not api.inb(x, y):
                continue
            q = api.P(x, y)
            u = _safe(lambda: ct.get_tile_builder_bot_id(q))
            b = _safe(lambda: ct.get_tile_building_id(q))
            enemy = (u is not None and ct.get_team(u) != me) or (b is not None and ct.get_team(b) != me)
            if enemy and api.call("can_fire", q):
                return ("fire", x, y)
    return None


def destruct_turn(api, first_turn=False):
    """A launcher, or a spike with no visible enemy within 2 tiles (not on its first
    turn), every DESTRUCT_PERIOD rounds: the turret network decides whether it
    self-destructs (as destruct_turn in C++)."""
    ct = api.ct
    t = _type(api)
    if t not in (SPIKE, LAUNCHER) or (ct.get_current_round() + ct.get_id()) % DESTRUCT_PERIOD:
        return False
    if t == LAUNCHER:
        # the pit launcher (on the pit's edge, as the one the builders must build) never self-destructs
        pit = _safe(lambda: ct.get_pit())
        if pit and pit[2] >= 1:
            p = ct.get_position()
            c = p.x if pit[0] == "x" else p.y
            if c == pit[1] - 1 or c == pit[1] + pit[2]:
                return False
        # only an idle launcher: no own builder on its 8 neighbours (nothing to throw)
        p, me = ct.get_position(), ct.get_team()
        for k in range(1, 9):
            x, y = p.x + DXY[k][0], p.y + DXY[k][1]
            if not api.inb(x, y):
                continue
            u = _safe(lambda: ct.get_tile_builder_bot_id(api.P(x, y)))
            if u is not None and ct.get_team(u) == me:
                return False
        return True
    if first_turn:
        return False
    p, me = ct.get_position(), ct.get_team()
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            x, y = p.x + dx, p.y + dy
            if (not dx and not dy) or not api.inb(x, y):
                continue
            q = api.P(x, y)
            u = _safe(lambda: ct.get_tile_builder_bot_id(q))
            b = _safe(lambda: ct.get_tile_building_id(q))
            if (u is not None and ct.get_team(u) != me) or (b is not None and ct.get_team(b) != me):
                return False
    return True


def decide_destruct(gunner_logits, choose=None):
    """The turret network's head HG_MODE with only {0 keep, 1 self-destruct} legal
    (as decide_destruct in C++). Returns (actions, records)."""
    choose = choose or (lambda head, l, m: argmax_choice(l, m))
    off = head_offset(P_GUNNER, HG_MODE)
    mask = [1, 1, 0]
    c, lp = choose(HG_MODE, list(gunner_logits[off:off + HEAD_SIZE[HG_MODE]]), mask)
    return ([("self_destruct",)] if c == 1 else []), [(HG_MODE, mask, c, lp)]


# ---- masked softmax -------------------------------------------------------------
def masked_logp(l, m, c):
    mx = max(l[i] for i in range(len(m)) if m[i])
    z = sum(math.exp(l[i] - mx) for i in range(len(m)) if m[i])
    return l[c] - mx - math.log(z)


def argmax_choice(l, m):
    best = -1
    for i in range(len(m)):
        if m[i] and (best < 0 or l[i] > l[best]):
            best = i
    return best, (masked_logp(l, m, best) if best >= 0 else 0.0)


# ---- decode ----------------------------------------------------------------------
def decide(api, logits, choose=None):
    """Returns (actions, records). actions: list of tuples
    ('spawn',x,y) ('convert',a) ('move',dir) ('build',type,x,y,dir) ('attack',x,y)
    ('heal',x,y) ('destroy',x,y) ('fire',x,y) ('rotate',dir) ('launch',bx,by,tx,ty);
    records: list of (head, mask, choice, logp)."""
    choose = choose or (lambda head, l, m: argmax_choice(l, m))
    if callable(logits):
        logits = logits()
    t = _type(api)
    p = POLICY_OF_TYPE[t]
    actions, records = [], []

    def run(head, mask):
        off = head_offset(p, head)
        c, lp = choose(head, logits[off:off + HEAD_SIZE[head]], mask)
        records.append((head, list(mask), c, lp))
        return c

    if p == P_CORE:
        spawn, sxy, conv, amount = core_opts(api)
        s = run(HC_SPAWN, spawn)
        if s > 0:
            actions.append(("spawn",) + sxy[s])
        c = run(HC_CONVERT, conv)
        if c > 0:
            actions.append(("convert", amount[c]))
    elif p == P_BUILDER:
        move, attack, heal, destroy, build, tiles = builder_opts(api)
        # crossable pit (1-2 wide) and no own launcher: build one on the pit's edge (as in C++)
        pit = _safe(lambda: api.ct.get_pit())
        if api.own_launchers == 0 and pit and 1 <= pit[2] <= 2:
            lt = BUILD_ORDER.index(LAUNCHER)
            for i, (x, y) in enumerate(tiles):
                c = x if pit[0] == "x" else y
                if (c == pit[1] - 1 or c == pit[1] + pit[2]) and build[lt][i][0]:
                    return [("build", LAUNCHER, x, y, C)], []
        # sentinels are the gate's decision (decide_gate), never the builder heads' (as in C++)
        st = BUILD_ORDER.index(SENTINEL)
        build = [[list(r) for r in tt] for tt in build]
        build[st] = [[0] * 8 for _ in range(4)]
        bt = [int(any(any(r) for r in build[t2])) for t2 in range(9)]
        mode = [1, int(any(move)), int(any(bt)), int(any(attack)), int(any(heal)), int(any(destroy))]
        m = run(HB_MODE, mode)
        if m == 1:
            actions.append(("move", CARD4[run(HB_MOVE, move)]))
        elif m == 2:
            t2 = run(HB_BTYPE, bt)
            i = run(HB_BTILE, [int(any(build[t2][k])) for k in range(4)])
            d = run(HB_BDIR, build[t2][i]) + 1 if BUILD_ORDER[t2] in DIRECTIONAL else C
            actions.append(("build", BUILD_ORDER[t2]) + tiles[i] + (d,))
        elif m == 3:
            actions.append(("attack",) + tiles[run(HB_ATTACK, attack)])
        elif m == 4:
            actions.append(("heal",) + tiles[run(HB_HEAL, heal)])
        elif m == 5:
            actions.append(("destroy",) + tiles[run(HB_DESTROY, destroy)])
    elif p == P_GUNNER:
        fire, fxy, rot = line_opts(api, t)
        m = run(HG_MODE, [1, int(any(fire)), int(any(rot))])
        if m == 1:
            actions.append(("fire",) + fxy[run(HG_FIRE, fire)])
        elif m == 2:
            actions.append(("rotate", run(HG_ROTATE, rot) + 1))
    elif p == P_SENTINEL:
        fire, fxy, _ = line_opts(api, t)
        if run(HS_MODE, [1, int(any(fire))]) == 1:
            actions.append(("fire",) + fxy[run(HS_FIRE, fire)])
    elif p == P_LAUNCHER:
        botm, ok, bots, dests = launcher_opts(api)
        if run(HL_MODE, [1, int(any(botm))]) == 1:
            i = run(HL_BOT, botm)
            k = run(HL_DEST, ok[i])
            actions.append(("launch",) + bots[i] + dests[k])
    return actions, records


def apply(api, action):
    """Execute one decoded action through the official controller."""
    ct, P, D = api.ct, api.P, api.D
    k = action[0]
    if k == "spawn":
        return ct.spawn_builder(P(action[1], action[2]))
    if k == "convert":
        return ct.convert_ammo(action[1])
    if k == "move":
        return ct.move(D[action[1]])
    if k == "build":
        typ, x, y, d = action[1:]
        return ct.build(api.T[typ], P(x, y), D[d] if typ in DIRECTIONAL else None)
    if k in ("attack", "fire"):
        return ct.fire(P(action[1], action[2]))
    if k == "heal":
        return ct.heal(P(action[1], action[2]))
    if k == "destroy":
        return ct.destroy(P(action[1], action[2]))
    if k == "rotate":
        return ct.rotate(D[action[1]])
    if k == "self_destruct":
        return ct.self_destruct()
    if k == "launch":
        return ct.launch(P(action[1], action[2]), P(action[3], action[4]))
    raise ValueError(k)


def plan4_from_obs(spatial):
    """The 4 adjacent tiles' planned conveyor directions (N E S W) from the
    actor observation's path channel; same cells as plan4_from_obs in C++."""
    from encoder import C_PATH, PATCH, HALF
    base, c = C_PATH * PATCH * PATCH, HALF
    return [spatial[base + (c - 1) * PATCH + c], spatial[base + c * PATCH + c + 1],
            spatial[base + (c + 1) * PATCH + c], spatial[base + c * PATCH + c - 1]]
