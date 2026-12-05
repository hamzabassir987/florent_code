"""Int8 student policy, deployed side: pure-Python SWAR inference that matches
rl/train/student.hpp bit for bit (rl/tests/student_exact.py checks it).

Inputs and activations 0..255, weights int8 (-127..127), integer biases.
Each 17x17 channel is one big integer: 32-bit slots on a 19x19 grid with a
zero border, so one Python int operation updates every cell. Convolutions
accumulate positive and negative weight parts separately (each below 2^31 per
slot) and finish with ReLU / shift / clamp per slot. Integer logits; divide by
2^logit_shift for softmax. Only the standard library is used.
"""
import json
import sys
from array import array

PATCH, HALF = 17, 8
# The encoder's layout (bots/econ/encoder.py): 76 channels, 80 scalars (v2). A
# student trained on an older layout (61 / 62 channels, 50 scalars) gets the
# first actor_ch channels and the first `scalars` scalars (both appended last).
ACTOR_CH, ENC_SCALARS = 76, 80
LEGACY_SCALARS = 50
COSTS = 40
BITS = 32
AMAX = 255                   # activations / inputs: 0..255
# 4 residual blocks x 2 (1x1 -> depthwise 3x3) layers = 8 depthwise convs:
# receptive field 17x17, exactly the patch.
LAYERS = 8
RADIUS = 8
SLOT = (1 << BITS) - 1
HALF_SLOT = 1 << (BITS - 1)


class Geo:
    """Slot layout for a (2r+1)^2 window with a zero border.

    The heads read only the centre tile, so block b (2 depthwise layers) only
    needs its input within radius 8 - 2b: windows 17, 13, 9, 5. Edge cells of a
    window go wrong inside the block, but those are exactly the cells the next
    (smaller) window drops, so the centre output stays exact."""
    def __init__(self, r):
        self.r = r
        self.win = 2 * r + 1
        self.s = S = self.win + 2
        n = S * S
        self.ones = sum(1 << (i * BITS) for i in range(n))
        inner = 0
        for y in range(1, self.win + 1):
            inner |= ((1 << (self.win * BITS)) - 1) << ((y * S + 1) * BITS)
        self.inner = inner
        self.off = self.ones * HALF_SLOT
        self.full = (1 << (n * BITS)) - 1
        self.amax1 = self.ones * (AMAX + 1)
        self.centre = (r + 1) * S + (r + 1)
        self.dw = [((k // 3 - 1) * S + (k % 3 - 1)) * BITS for k in range(9)]

    def crop(self, v, g):
        """Central window of geometry g from big int v (laid out in self)."""
        d, out, rowmask = self.r - g.r, 0, (1 << (g.win * BITS)) - 1
        for y in range(g.win):
            row = (v >> (((y + d + 1) * self.s + d + 1) * BITS)) & rowmask
            if row:
                out |= row << (((y + 1) * g.s + 1) * BITS)
        return out


GEOS = [Geo(RADIUS - 2 * b) for b in range(LAYERS // 2)]
G0 = GEOS[0]
WIN, S = G0.win, G0.s
# encoder channel layout (bots/econ/encoder.py)
C_STALE, C_VISIT, C_ATTR_STALE, C_HP, C_RAY, C_PATH, C_HIT = 29, 30, 31, 42, 48, 59, 60
C_ROUTE, C_NEED, C_ECORE, C_WALK = 62, 63, 64, 75
S_CLOCK, S_NAV, S_ECORE_KNOWN, S_ECON, S_MYMSG = 50, 51, 66, 67, 70


def _tdiv(a, b):
    """C++ integer division (truncates toward zero)."""
    return a // b if a >= 0 else -((-a) // b)


_QK = {C_STALE: 1, C_VISIT: 1, C_ATTR_STALE: 1, C_ATTR_STALE + 1: 1, C_HP: -1, C_HP + 1: -1,
       C_HIT: 25, C_PATH: 32, C_ROUTE: 64, C_NEED: 4, C_ECORE: 127, C_WALK: 4}
_QK.update({C_RAY + i: 8 for i in range(11)})


def quantize(raw, nsc=ENC_SCALARS):
    """Raw ints (spatial channel-major, then nsc scalars) -> 0..255 (as quantize_actor in C++;
    nsc = 50: the layout before v2)."""
    P2 = PATCH * PATCH
    nch = (len(raw) - nsc) // P2              # the input's channel count
    q = []
    for c in range(nch):
        seg = raw[c * P2:(c + 1) * P2]
        if not any(seg):
            q += seg
            continue
        k = _QK.get(c, 0)
        if k == 0:                            # presence: 255
            q += [255 if v else 0 for v in seg]
        elif k == -1:                         # hp: v * 255 / 100 (truncating)
            q += [0 if v <= 0 else min(AMAX, v * 255 // 100) for v in seg]
        else:
            q += [0 if v <= 0 else min(AMAX, v * k) for v in seg]
    q += [0] * nsc
    s0 = nch * P2
    v2 = nsc > LEGACY_SCALARS
    for i in range(nsc):
        v = raw[s0 + i]
        o = 0
        if i <= 5 or 36 <= i <= 39:
            o = 255 if v else 0
        elif i == 6:
            o = _tdiv(v * 255, 100)
        elif i in (7, 8):
            o = v * 32
        elif i == 9 and v2:
            o = v
        elif i in (9, 10, 11, 16):
            o = _tdiv(v, 4)
        elif i in (12, 17):
            o = _tdiv(v, 2)
        elif i in (13, 18):
            o = _tdiv(v - 100, 2)
        elif i in (14, 19):
            o = v * 4
        elif i == 15:
            o = v * 16
        elif COSTS <= i < COSTS + 10:
            o = _tdiv(v, 2)
        elif i == S_CLOCK:
            o = v
        elif S_NAV <= i < S_ECORE_KNOWN:
            o = v if (i - S_NAV) % 5 == 0 else (255 if v else 0)
        elif i == S_ECORE_KNOWN or i >= S_MYMSG:
            o = 255 if v else 0
        elif S_ECON <= i < S_ECON + 3:
            o = v * 16
        q[s0 + i] = 0 if o < 0 else (AMAX if o > AMAX else o)
    return q


_U32 = "I" if array("I").itemsize == 4 else "L"
assert array(_U32).itemsize == 4


def _pack(q, c):
    """Channel c (the full 17x17 patch) into a bordered big int (C-level copies)."""
    base = c * PATCH * PATCH
    seg = q[base:base + PATCH * PATCH]
    if not any(seg):
        return 0
    buf = [0] * (S * S)
    for y in range(PATCH):
        o = (y + 1) * S + 1
        buf[o:o + PATCH] = seg[y * PATCH:(y + 1) * PATCH]
    return int.from_bytes(array(_U32, buf).tobytes(), sys.byteorder)


_ZB = array(_U32, [0]).tobytes()
_ROWB = PATCH * len(_ZB)


def quantize_packed(raw, nsc=ENC_SCALARS):
    """(xs, scalars): each spatial channel quantized straight into its bordered big int
    (as _pack(quantize(raw), c)), and the quantized scalars."""
    P2 = PATCH * PATCH
    nch = (len(raw) - nsc) // P2
    head = _ZB * (S + 1)
    sep = _ZB * 2
    xs = []
    for c in range(nch):
        seg = raw[c * P2:(c + 1) * P2]
        if not any(seg):
            xs.append(0)
            continue
        k = _QK.get(c, 0)
        if k == 0:
            qs = [255 if v else 0 for v in seg]
        elif k == -1:
            qs = [0 if v <= 0 else min(AMAX, v * 255 // 100) for v in seg]
        else:
            qs = [0 if v <= 0 else min(AMAX, v * k) for v in seg]
        if not any(qs):
            xs.append(0)
            continue
        b = array(_U32, qs).tobytes()
        xs.append(int.from_bytes(head + sep.join([b[y * _ROWB:(y + 1) * _ROWB] for y in range(PATCH)]) + head, sys.byteorder))
    s0 = nch * P2
    sc = quantize(list(raw[s0:s0 + nsc]), nsc) if nsc else []
    return xs, sc


def _col_pack(cols):
    """Weight columns -> per input (pos, neg) big ints, slot j = |w[j]| of output j (32-bit slots)."""
    out = []
    for col in cols:
        out.append((int.from_bytes(array(_U32, [w if w > 0 else 0 for w in col]).tobytes(), sys.byteorder),
                    int.from_bytes(array(_U32, [-w if w < 0 else 0 for w in col]).tobytes(), sys.byteorder)))
    return out


def _col_dot(x, cols, n):
    """[sum_i x[i] * W[j][i] for j < n] from packed columns (every per-slot sum < 2^32)."""
    p = q = 0
    for xi, (cp, cn) in zip(x, cols):
        if xi:
            p += xi * cp
            q += xi * cn
    nb = 4 * n
    pa = array(_U32); pa.frombytes(p.to_bytes(nb, sys.byteorder))
    na = array(_U32); na.frombytes(q.to_bytes(nb, sys.byteorder))
    return [u - v for u, v in zip(pa, na)]


def _finish(g, p, n, shift):
    """clamp(floor((p - n) / 2^shift), 0, 255) per slot, border cleared."""
    ones = g.ones
    r = (p + g.off - n) & g.full
    sign = (r >> (BITS - 1)) & ones                     # 1 where p - n >= 0
    r &= sign * (HALF_SLOT - 1)                          # ReLU, drop the offset
    if shift:
        r = (r >> shift) & (ones * ((1 << (BITS - 1 - shift)) - 1))
    over = (((r + g.off - g.amax1) >> (BITS - 1)) & ones)    # 1 where r > 255
    r = (r & ~(over * SLOT)) | (over * AMAX)
    return r & g.inner


def _bias(g, p, n, b):
    if b > 0:
        p += b * g.ones
    elif b < 0:
        n += (-b) * g.ones
    return p, n


class StudentPolicy:
    def __init__(self, path=None, text=None, data=None):
        """From a student.json path, or from its text (the submission embeds it: student_weights.py)."""
        if data is None:
            data = json.loads(text if text is not None else open(path).read())
        assert data["format"] == "florent-student-v2", "student.json from an older (int4) distill"
        self.logit_shift = data["logit_shift"]
        self.hidden = data["hidden"]
        self.pol = {}
        C = data["channels"]
        # input channels the student was trained on: 61 (before the mine channel) or 62;
        # extra encoder channels (appended last) are dropped in logits()
        self.actor_ch = AC = data.get("actor_ch", 61)
        self.nsc = NS = data.get("scalars", LEGACY_SCALARS)
        self.turret_destruct = bool(data.get("turret_destruct", 0))   # spikes / launchers self-destruct decisions
        for pd in data["policies"]:
            p = pd["policy"]
            P = {"shifts": pd["shifts"], "n": pd["nlogits"]}
            sw = pd["stem_w"]                      # [C][actor_ch][1][1]
            P["stem"] = [[sw[co * AC + ci] for ci in range(AC)] for co in range(C)]
            P["stem_b"] = pd["stem_b"]
            for b in range(LAYERS):
                pw = pd[f"pw_w{b}"]
                P[f"pw{b}"] = [[pw[co * C + ci] for ci in range(C)] for co in range(C)]
                P[f"pwb{b}"] = pd[f"pw_b{b}"]
                dw = pd[f"dw_w{b}"]
                P[f"dw{b}"] = [[dw[c * 9 + k] for k in range(9)] for c in range(C)]
                P[f"dwb{b}"] = pd[f"dw_b{b}"]
            F = C + NS
            fw = pd["fc_w"]
            P["fc"] = [[fw[j * F + i] for i in range(F)] for j in range(self.hidden)]
            P["fc_b"] = pd["fc_b"]
            ow = pd["out_w"]
            P["out"] = [[ow[j * self.hidden + i] for i in range(self.hidden)] for j in range(P["n"])]
            P["out_b"] = pd["out_b"]
            P["fcT"] = [list(c) for c in zip(*P["fc"])]
            P["fcC"] = _col_pack(zip(*P["fc"]))
            P["outC"] = _col_pack(zip(*P["out"]))
            P["stem_g"] = self._groups(P["stem"])
            for b in range(LAYERS):
                P[f"pwg{b}"] = self._groups(P[f"pw{b}"])
            self.pol[p] = P

    # ---- SWAR trunk ----------------------------------------------------------
    @staticmethod
    def _pointwise(g, xs, W, B, shift):
        # W[co] = (pos, neg): lists of (input index, |w|); zero inputs skipped
        out = []
        for co, (pos, neg) in enumerate(W):
            p = n = 0
            for ci, w in pos:
                x = xs[ci]
                if x:
                    p += w * x
            for ci, w in neg:
                x = xs[ci]
                if x:
                    n += w * x
            p, n = _bias(g, p, n, B[co])
            out.append(_finish(g, p, n, shift))
        return out

    @staticmethod
    def _depthwise(g, ts, hs, W, B, shift):
        out = []
        for c, x in enumerate(ts):
            p = n = 0
            for k, w in enumerate(W[c]):
                if not w:
                    continue
                s = g.dw[k]
                v = x >> s if s > 0 else x << -s
                if w > 0:
                    p += w * v
                else:
                    n -= w * v
            p, n = _bias(g, p, n, B[c])
            if hs is not None:
                p += hs[c] << shift                 # residual at accumulator scale
            out.append(_finish(g, p, n, shift))
        return out

    @staticmethod
    def _groups(W):
        """Dense rows -> (pos, neg): (input index, |w|) lists."""
        return [([(ci, w) for ci, w in enumerate(row) if w > 0], [(ci, -w) for ci, w in enumerate(row) if w < 0]) for row in W]

    def features(self, policy, q):
        nch = (len(q) - self.nsc) // (PATCH * PATCH)
        s0 = nch * PATCH * PATCH
        return self.features_x(policy, [_pack(q, c) for c in range(nch)], list(q[s0:s0 + self.nsc]))

    def features_x(self, policy, xs, sc):
        """Hidden layer from the packed input channels xs and the quantized scalars sc."""
        P = self.pol[policy]
        sh = P["shifts"]
        g = G0
        h = self._pointwise(g, xs, P["stem_g"], P["stem_b"], sh[0])
        for blk in range(LAYERS // 2):
            if blk:
                ng = GEOS[blk]
                h = [g.crop(v, ng) for v in h]
                g = ng
            hb = h
            for b in (2 * blk, 2 * blk + 1):
                t = self._pointwise(g, h, P[f"pwg{b}"], P[f"pwb{b}"], sh[1 + 2 * b])
                h = self._depthwise(g, t, hb if b % 2 else None, P[f"dw{b}"], P[f"dwb{b}"], sh[2 + 2 * b])
        cs = g.centre * BITS
        f = [(v >> cs) & SLOT for v in h] + sc
        s9 = sh[-1]
        out = []
        for bias, d in zip(P["fc_b"], _col_dot(f, P["fcC"], self.hidden)):
            v = (bias + d) >> s9
            out.append(0 if v < 0 else (AMAX if v > AMAX else v))
        return out

    def _out_all(self, P, hid):
        return [b + d for b, d in zip(P["out_b"], _col_dot(hid, P["outC"], P["n"]))]

    def logits_int(self, policy, q, indices=None):
        """Integer logits (all, or only `indices`)."""
        P = self.pol[policy]
        out = self._out_all(P, self.features(policy, q))
        return out if indices is None else [out[j] for j in indices]

    def _raw_in(self, raw):
        P2 = PATCH * PATCH
        nch = (len(raw) - ENC_SCALARS) // P2
        if nch != self.actor_ch or self.nsc != ENC_SCALARS:   # an older student: the channels / scalars it saw (appended last)
            s0 = nch * P2
            raw = list(raw[:self.actor_ch * P2]) + list(raw[s0:s0 + self.nsc])
        return raw

    def lazy(self, policy, raw):
        """Float logits (kept for main.py; computes the full row)."""
        return self.logits(policy, raw)

    def logits(self, policy, raw):
        """Float logits for the head decoder (integer / 2^logit_shift, exactly representable)."""
        xs, sc = quantize_packed(self._raw_in(raw), self.nsc)
        P = self.pol[policy]
        d = float(1 << self.logit_shift)
        return [v / d for v in self._out_all(P, self.features_x(policy, xs, sc))]


def reference_logits(model, policy, q):
    """Plain-integer reference (slow, no SWAR) used to cross-check the packing."""
    P = model.pol[policy]
    sh = P["shifts"]
    C = len(P["stem"])
    P2 = PATCH * PATCH

    def act(v, s):
        v >>= s
        return 0 if v < 0 else (AMAX if v > AMAX else v)

    nch = (len(q) - model.nsc) // P2
    x = [[q[c * P2 + i] for i in range(P2)] for c in range(nch)]
    h = [[act(P["stem_b"][co] + sum(P["stem"][co][ci] * x[ci][i] for ci in range(nch)), sh[0]) for i in range(P2)] for co in range(C)]
    hb = h
    for b in range(LAYERS):
        t = [[act(P[f"pwb{b}"][co] + sum(P[f"pw{b}"][co][ci] * h[ci][i] for ci in range(C)), sh[1 + 2 * b]) for i in range(P2)] for co in range(C)]
        nh = []
        for c in range(C):
            row = []
            for y in range(PATCH):
                for xx in range(PATCH):
                    acc = P[f"dwb{b}"][c]
                    for k in range(9):
                        yy, x2 = y + k // 3 - 1, xx + k % 3 - 1
                        if 0 <= yy < PATCH and 0 <= x2 < PATCH:
                            acc += P[f"dw{b}"][c][k] * t[c][yy * PATCH + x2]
                    if b % 2:
                        acc += hb[c][y * PATCH + xx] << sh[2 + 2 * b]
                    row.append(act(acc, sh[2 + 2 * b]))
            nh.append(row)
        h = nh
        if b % 2:
            hb = h
    centre = [h[c][HALF * PATCH + HALF] for c in range(C)]
    s0 = nch * P2
    f = centre + list(q[s0:s0 + model.nsc])
    hid = [act(P["fc_b"][j] + sum(w * f[i] for i, w in enumerate(P["fc"][j])), sh[-1]) for j in range(len(P["fc"]))]
    return [P["out_b"][j] + sum(w * hid[i] for i, w in enumerate(P["out"][j])) for j in range(P["n"])]
