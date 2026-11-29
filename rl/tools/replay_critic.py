"""How good is the critic? Its value over an official replay, round by round.

    python rl/tools/replay_critic.py MODEL.pt GAME.replay26 [CRITIC_EVAL] [--rounds-trained 400]

Rebuilds, from the replay alone, the critic's input (fe::encode_critic: board
one-hots, HP / dir / cooldowns / stored planes, core HP, per team Ti / Vo / ammo / price scale / units, entity counts, rounds
left, collected totals) at the start of every round, runs the C++ critic on it
(rl/tools/critic_eval.cpp, default build/critic_eval) and prints the value from
OUR side (the team whose store words carry our bus marker, else team A):
  * the curve every 50 rounds, twice: with the server's clock (round t of
    1000) and with the bot's time scaling (round and rounds left / 2.5: the
    critic was trained on 400-round games);
  * when it settled on the actual winner, its largest drops and the replay
    events around them (harvesters / builders lost, core damage).
"""
import argparse
import collections
import os
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "engine", "tools"))
from replay import Replay  # noqa: E402

PAD, CH = 48, 36                       # fe::CRITIC_PAD, CRITIC_CH
CC_TERRAIN, CC_OWN = 5, 11
CC_BHP = 29                            # hp / dir / cooldowns / stored planes
NTYPES = 11
CORE_HP = 1 + 10 + 2 * NTYPES + 7      # fe::CRITIC_CORE_HP
SCALARS = CORE_HP + 2                  # fe::CRITIC_SCALARS
MAX_HP = (40, 500, 25, 40, 30, 40, 20, 20, 30, 30, 5)
DIR = {d: i for i, d in enumerate(["C", "N", "NE", "E", "SE", "S", "SW", "W", "NW"])}
STORED = {None: 0, "Ti": 1, "Vo": 4}
TYPE = {"builder": 0, "core": 1, "gunner": 2, "sentinel": 3, "launcher": 4, "spike": 5,
        "conveyor": 6, "splitter": 7, "harvester": 8, "barrier": 9, "mine": 10}
SCALE_INC = (20, 0, 20, 20, 10, 10, 1, 1, 5, 1, 1)
TERRAIN = {0: 0, 1: 1, 2: 2, 4: 3, 5: 4}   # replay grid code -> critic terrain channel
W_MARK = 1 << 31


def rows_from_replay(r, max_turns, div):
    """One (spatial bytes, scalars) per round start; round / rounds left divided by div."""
    ents = {}                          # id -> dict(type, team, pos)
    for cid, team, pos in r.cores:
        ents[cid] = {"type": TYPE["core"], "team": team, "pos": pos, "hp": MAX_HP[1], "max_hp": MAX_HP[1],
                     "dir": 0, "stored": 0, "acd": 0, "mcd": 0}
    res = {0: {"ti": 500, "vo": 0, "ammo": 0, "ti_collected": 0, "vo_collected": 0},
           1: {"ti": 500, "vo": 0, "ammo": 0, "ti_collected": 0, "vo_collected": 0}}
    out = []
    cs = PAD * PAD
    for t, ups in enumerate(r.turns):
        # the state at the start of round t (after rounds 0..t-1)
        sp = bytearray(CH * cs)
        for y in range(min(r.H, PAD)):
            row = r.grid[y]
            for x in range(min(r.W, PAD)):
                sp[TERRAIN.get(row[x], 0) * cs + y * PAD + x] = 1
        counts = [[0] * NTYPES for _ in range(2)]
        scale, units = [100, 100], [0, 0]
        for e in ents.values():
            ty, tm, (x, y) = e["type"], e["team"], e["pos"]
            counts[tm][ty] += 1
            scale[tm] += SCALE_INC[ty]
            units[tm] += ty <= 5
            base = CC_TERRAIN + (0 if tm == 0 else CC_OWN)
            tiles = [(x + dx, y + dy) for dy in (0, 1) for dx in (0, 1)] if ty == 1 else [(x, y)]
            for xx, yy in tiles:
                if 0 <= xx < PAD and 0 <= yy < PAD:
                    cell = yy * PAD + xx
                    sp[(base + ty) * cs + cell] = 1
                    hp = min(100, max(0, 100 * e["hp"] // e["max_hp"])) if e["max_hp"] else 0
                    if ty == 0:
                        sp[(CC_TERRAIN + 2 * CC_OWN + tm) * cs + cell] = 1
                        sp[(CC_BHP + 1) * cs + cell] = hp
                        sp[(CC_BHP + 4) * cs + cell] = min(255, e["acd"])
                        sp[(CC_BHP + 5) * cs + cell] = min(255, e["mcd"])
                    else:
                        sp[(CC_BHP + 0) * cs + cell] = hp
                        sp[(CC_BHP + 2) * cs + cell] = e["dir"]
                        sp[(CC_BHP + 3) * cs + cell] = min(255, e["acd"])
                        sp[(CC_BHP + 6) * cs + cell] = e["stored"]
        sc = [0] * SCALARS
        sc[0] = int(t / div)
        for tm in (0, 1):
            o = 1 + 5 * tm
            sc[o:o + 5] = [res[tm]["ti"], res[tm]["vo"], res[tm]["ammo"], scale[tm], units[tm]]
            for ty in range(NTYPES):
                sc[11 + tm * NTYPES + ty] = counts[tm][ty]
        e = 11 + 2 * NTYPES
        sc[e] = int(max(0, max_turns - t) / div)
        sc[e + 1], sc[e + 2] = res[0]["ti_collected"], res[1]["ti_collected"]
        sc[e + 3], sc[e + 4] = res[0]["vo_collected"], res[1]["vo_collected"]
        sc[e + 5] = res[0]["ti_collected"] - res[1]["ti_collected"]
        sc[e + 6] = res[0]["ti"] - res[1]["ti"]
        for e in ents.values():
            if e["type"] == 1:
                sc[CORE_HP + e["team"]] = max(0, e["hp"])
        out.append((bytes(sp), sc))
        for e in ents.values():                    # cooldowns tick down once per round
            e["acd"] = max(0, e["acd"] - 1)
            e["mcd"] = max(0, e["mcd"] - 1)
        # apply this round's updates
        for u in ups:
            k = u[0]
            if k == "place" and u[1].get("kind") in TYPE:
                d = u[1]
                ents[d["id"]] = {"type": TYPE[d["kind"]], "team": d["team"], "pos": d["pos"],
                                 "hp": d.get("hp") or MAX_HP[TYPE[d["kind"]]], "max_hp": d.get("max_hp") or MAX_HP[TYPE[d["kind"]]],
                                 "dir": DIR.get(d.get("dir"), 0), "stored": STORED.get(d.get("stored"), 0),
                                 "acd": d.get("acd", d.get("cooldown", 0)), "mcd": d.get("mcd", 0)}
            elif k == "hp" and u[1] in ents:
                ents[u[1]]["hp"] += u[2]
            elif k in ("acd", "mcd") and u[1] in ents:
                ents[u[1]][k] = max(0, u[2])
            elif k == "move" and u[1] in ents:
                ents[u[1]]["pos"] = u[2]
            elif k == "remove":
                ents.pop(u[1], None)
            elif k == "players":
                for tm, d in ((0, u[1]), (1, u[2])):
                    for key in ("ti", "vo", "ammo", "ti_collected", "vo_collected"):
                        if key in d:
                            res[tm][key] = d[key]
    return out


def our_team(r):
    marked = [0, 0]
    for ups in r.turns:
        for u in ups:
            if u[0] == "players":
                for tm, d in ((0, u[1]), (1, u[2])):
                    marked[tm] += sum(1 for w in d.get("comm", []) if (w & 0xFFFFFFFF) & W_MARK)
    if marked[0] == marked[1]:
        return 0, False
    return (0 if marked[0] > marked[1] else 1), True


def critic_values(exe, model, rows):
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
        f.write(struct.pack("<i", len(rows)))
        for sp, sc in rows:
            f.write(sp)
            f.write(struct.pack("<%di" % SCALARS, *sc))
        path = f.name
    try:
        out = subprocess.run([exe, model, path], capture_output=True, text=True, check=True).stdout
    finally:
        os.unlink(path)
    return [float(x) for x in out.split()]


def events(r, ours):
    """Per round: our / their harvesters and builders lost, our / their core HP lost."""
    ents, ev = {}, collections.defaultdict(collections.Counter)
    core_ids = {cid: team for cid, team, _ in r.cores}
    for t, ups in enumerate(r.turns):
        for u in ups:
            if u[0] == "place":
                ents[u[1]["id"]] = u[1]
            elif u[0] == "remove" and u[1] in ents and ents[u[1]]["kind"] in ("harvester", "builder"):
                side = "our" if ents[u[1]]["team"] == ours else "their"
                ev[t][side + " " + ents[u[1]]["kind"] + " lost"] += 1
            elif u[0] == "hp" and u[1] in core_ids and u[2] < 0:
                side = "our" if core_ids[u[1]] == ours else "their"
                ev[t][side + " core hp"] += u[2]
    return ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("replay")
    ap.add_argument("critic_eval", nargs="?", default=os.path.join(ROOT, "build", "critic_eval"))
    ap.add_argument("--max-turns", type=int, default=1000)
    ap.add_argument("--rounds-trained", type=int, default=400)
    a = ap.parse_args()
    r = Replay(a.replay)
    ours, sure = our_team(r)
    winner = getattr(r, "winner", None)
    print(f"{a.replay}: {r.W}x{r.H}, {len(r.turns)} rounds, winner team {winner} ({getattr(r, 'win_condition', '')}), "
          f"our team {ours}{'' if sure else ' (no bus marker found: assumed)'} -> we {'WON' if winner == ours else 'LOST'}")
    sign = 1.0 if ours == 0 else -1.0
    curves = {}
    for name, div in (("server clock", 1.0), ("scaled /%.1f" % (a.max_turns / a.rounds_trained), a.max_turns / a.rounds_trained)):
        rows = rows_from_replay(r, a.max_turns, div)
        curves[name] = [sign * v for v in critic_values(a.critic_eval, a.model, rows)]
    n = len(r.turns)
    print("\nvalue for OUR side (+1 we win, -1 we lose), every 50 rounds:")
    print("round  " + "  ".join(f"{k:>14}" for k in curves))
    for t in list(range(0, n, 50)) + [n - 1]:
        print(f"{t:5d}  " + "  ".join(f"{curves[k][t]:14.3f}" for k in curves))
    won = winner == ours
    ev = events(r, ours)
    for k, c in curves.items():
        right = [(v > 0) == won for v in c]
        settle = next((t for t in range(n) if all(right[t:])), None)
        print(f"\n[{k}] final value {c[-1]:+.3f} ({'right side' if right[-1] else 'WRONG side'}); "
              f"on the right side {100 * sum(right) / n:.0f}% of the rounds; "
              f"settled on the winner from round {settle if settle is not None else 'never'}")
        drops = sorted(((c[t + 10] - c[t], t) for t in range(n - 10)), key=lambda x: x[0])[:3]
        rises = sorted(((c[t + 10] - c[t], t) for t in range(n - 10)), key=lambda x: -x[0])[:3]
        for label, lst in (("largest 10-round drops", drops), ("largest 10-round rises", rises)):
            print("  " + label + ":")
            for d, t in lst:
                evs = collections.Counter()
                for tt in range(t, t + 10):
                    evs.update(ev.get(tt, {}))
                print(f"    rounds {t}-{t + 10}: {d:+.3f}   events: {dict(evs) if evs else '-'}")


if __name__ == "__main__":
    main()
