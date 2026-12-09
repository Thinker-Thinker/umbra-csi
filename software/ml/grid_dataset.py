"""
grid_dataset.py — position-labelled windows from the grid recordings (tap pad).

    python grid_dataset.py <folder> grid.npz                  # corridor (default)
    python grid_dataset.py <folder> room.npz --site room      # the room

Expects files named <kind>_<session>.bin with <kind> in empty_a, empty_b, stand, sit, walk
(e.g. empty_a1.bin, stand_2.bin) and their _events.csv. The floor geometry (grid size,
node corners, cell centres) comes from sites.py; A1 is always next to node 0.

Labels per 1 s window (step 0.5 s):
  empty  : nobody inside (passer-by spans cut out)
  still  : stand/sit, the person settled on one cell (from 2 s after the tap to 4 s
           before the next different tap; passer-by spans cut out)
  walk   : walking, position = straight-line interpolation between consecutive taps that
           are at most MAX_TAP_GAP_S apart; taps 4-12 s apart = moving around inside the tapped
           cell (position = that cell, minus 1.5 s before the next tap); longer gaps = the phone
           lost the link, no label
Saved per window: features computed on the fly (no raw CSI, keeps the file small):
  amp_mean (L, B)  per-link band means of the frame-normalised amplitude (channel shape)
  amp_std  (L, B)  per-link band std over the window (motion)
  pow_mean (L,)    mean of the raw (not normalised) amplitude in dB (shadowing)
  rssi     (L,)    mean RSSI
plus kind, session, label, cell index (-1 if none), x, y (nan if none), t.
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import csi_frames as F  # noqa: E402


def load(path):
    """Read a csi_logger_v2 .bin: returns (CSI records, node status, central status, texts, bytes).
    Kept here so the ml scripts only need tools/csi_frames.py."""
    import struct as _st
    rec = _st.Struct("<dB")
    with open(path, "rb") as f:
        raw = f.read()
    if not raw.startswith(b"CSI2BIN\n"):
        sys.exit(f"{path}: not a csi_logger_v2 .bin file")
    i, n = 8, len(raw)
    recs, node_st, cen_st, texts, nbytes = [], [], [], [], 0
    while i + rec.size <= n:
        t, ln = rec.unpack_from(raw, i)
        i += rec.size
        if i + ln > n or ln == 0 or t < 1e9:      # torn tail (crash or power loss mid-write)
            break
        p = raw[i:i + ln]
        i += ln
        nbytes += ln + 5
        if p[0] == F.FR_CSI and ln == F.CSI_LEN:
            c = F.decode_csi(p)
            c["t"] = t
            recs.append(c)
    return recs, node_st, cen_st, texts, nbytes

HZ = 50
WIN, STEP = 50, 25
NB = 16
MAX_FILL_S = 1.0
SETTLE_S, LEAVE_S = 2.0, 4.0
MAX_TAP_GAP_S = 4.0      # taps closer than this: walking from cell to cell, position interpolated
MAX_DWELL_S = 12.0
TAP_LEAD_S = 1.0         # walking taps come ~1 s before the person is really in the cell
                         # (measured: shifting walk taps +1 s gave the lowest cross-session error)       # taps 4-12 s apart: moving around INSIDE the tapped cell ("dancing")
OTHER_MARGIN_S = 1.5
HEAD_S, TAIL_S = 5.0, 3.0

import json
import sites
from sites import CELLS                                          # A1 B1 C1 A2 ... C3

SITE = "corridor"                                               # set by --site


def cell_xy(cell):
    return sites.cell_xy(SITE, cell)


def detect_links(recs):
    n = {}
    for x in recs:
        k = (x["rx"], x["tx"])
        n[k] = n.get(k, 0) + 1
    top = max(n.values())
    return sorted(k for k, v in n.items() if v > 0.5 * top)


def clean_rounds(recs):
    r = np.array([x["round"] for x in recs], dtype=np.int64)
    d = np.diff(r)
    t = np.array([x["t"] for x in recs])
    # The central restarts its round counter when the logger opens the port: drop the
    # records from before that (first seconds only). A later FORWARD jump is a gap in
    # reception (the PC stopped reading) and is kept as a gap.
    restart = [b for b in np.where((d < -1000) & (d > -60000))[0] if t[b] - t[0] < 10]
    start = (max(restart) + 1) if restart else 0
    recs, r = recs[start:], r[start:]
    out = np.zeros(len(r), dtype=np.int64)
    off = 0
    for i in range(len(r)):
        if i and r[i] < r[i - 1] - 0x8000:
            off += 0x10000
        out[i] = r[i] + off
    return recs, out


def read_events(path):
    taps, other, open_t = [], [], None
    if not os.path.exists(path):
        return taps, other
    for row in csv.DictReader(open(path)):
        if row["event"] != "MARK":
            continue
        t, d = float(row["pc_time"]), row["detail"]
        if d.startswith("pos_"):
            c = d[4:]
            if c == "UNDO":
                if taps:
                    taps.pop()
            else:
                taps.append((t, c))
        elif d in ("walk_left", "walk_right", "key_m"):
            if open_t is None:
                open_t = t
        elif d == "walk_end":
            other.append((open_t if open_t is not None else t - 8.0, t))
            open_t = None
    if open_t is not None:
        other.append((open_t, open_t + 10.0))
    return taps, [(a - OTHER_MARGIN_S, b + OTHER_MARGIN_S) for a, b in other]


def per_round_arrays(recs, rd, links):
    r0 = rd.min()
    n = int(rd.max() - r0) + 1
    t = np.array([x["t"] for x in recs])
    t_off = np.median(t - (rd - r0) / HZ)
    L = len(links)
    lid = {k: i for i, k in enumerate(links)}
    amp = np.full((n, L, F.KEEP_PAIRS), np.nan, np.float32)
    raw = np.full((n, L), np.nan, np.float32)
    rssi = np.full((n, L), np.nan, np.float32)
    for x, rr in zip(recs, rd):
        k = lid.get((x["rx"], x["tx"]))
        if k is None:
            continue
        d = np.frombuffer(x["data"], dtype=np.int8).astype(np.float32).reshape(-1, 2)
        a = np.hypot(d[:, 0], d[:, 1])
        m = a.mean()
        if m <= 0:
            continue
        amp[rr - r0, k] = a / m
        raw[rr - r0, k] = 20 * np.log10(m)
        rssi[rr - r0, k] = x["rssi"]
    ok = np.ones(n, bool)
    for k in range(L):
        idx = np.where(~np.isnan(raw[:, k]))[0]
        if len(idx) < 2:
            ok[:] = False
            continue
        for i in np.where(np.diff(idx) > 1)[0]:
            a, b = idx[i], idx[i + 1]
            if b - a <= MAX_FILL_S * HZ:
                w = (np.arange(a + 1, b) - a) / (b - a)
                amp[a + 1:b, k] = amp[a, k] * (1 - w[:, None]) + amp[b, k] * w[:, None]
                raw[a + 1:b, k] = raw[a, k] * (1 - w) + raw[b, k] * w
                rssi[a + 1:b, k] = rssi[a, k] * (1 - w) + rssi[b, k] * w
            else:
                ok[a + 1:b] = False
        ok[:idx[0]] = False
        ok[idx[-1] + 1:] = False
    tt = t_off + np.arange(n) / HZ
    ok &= (tt > t.min() + HEAD_S) & (tt < t.max() - TAIL_S)
    return amp, raw, rssi, ok, tt


def labels_for(kind, tt, taps, other):
    """Per-round label: 0 empty, 1 still, 2 walk, -1 unusable; cell index; x, y."""
    n = len(tt)
    lab = np.full(n, -1, np.int8)
    cell = np.full(n, -1, np.int8)
    x = np.full(n, np.nan, np.float32)
    y = np.full(n, np.nan, np.float32)
    if kind.startswith("empty"):
        lab[:] = 0
    elif kind in ("stand", "sit"):
        for i, (t0, c) in enumerate(taps):
            if c not in CELLS:
                continue
            t_next = taps[i + 1][0] if i + 1 < len(taps) else tt[-1] + LEAVE_S
            m = (tt >= t0 + SETTLE_S) & (tt <= t_next - LEAVE_S)
            lab[m] = 1
            cell[m] = CELLS.index(c)
            x[m], y[m] = cell_xy(c)
    elif kind == "walk":
        pts = [(t + TAP_LEAD_S, c) for t, c in taps if c in CELLS]
        for (ta, ca), (tb, cb) in zip(pts, pts[1:]):
            if tb <= ta or tb - ta > MAX_DWELL_S:
                continue
            if tb - ta > MAX_TAP_GAP_S:                  # dwelling and moving inside cell ca
                m = (tt >= ta + 1.0) & (tt < tb - 1.5)
                lab[m] = 2
                cell[m] = CELLS.index(ca)
                x[m], y[m] = cell_xy(ca)
                continue
            m = (tt >= ta) & (tt < tb)
            w = (tt[m] - ta) / (tb - ta)
            (xa, ya), (xb, yb) = cell_xy(ca), cell_xy(cb)
            lab[m] = 2
            x[m] = xa + (xb - xa) * w
            y[m] = ya + (yb - ya) * w
            cell[m] = np.where(w < 0.5, CELLS.index(ca), CELLS.index(cb))
    for a, b in other:
        lab[(tt >= a) & (tt <= b)] = -1
    return lab, cell, x, y


def bands(a):
    return np.stack([a[..., i * a.shape[-1] // NB:(i + 1) * a.shape[-1] // NB].mean(-1) for i in range(NB)], -1)


def process(path, kind, links=None):
    recs, _, _, _, _ = load(path)
    recs, rd = clean_rounds(recs)
    links = links or detect_links(recs)
    amp, raw, rssi, ok, tt = per_round_arrays(recs, rd, links)
    taps, other = read_events(path[:-4] + "_events.csv")
    lab, cell, x, y = labels_for(kind, tt, taps, other)
    out = {k: [] for k in ("amp_mean", "amp_std", "pow_mean", "pow_std", "rssi", "label", "cell", "x", "y", "t")}
    for s in range(0, len(tt) - WIN + 1, STEP):
        sl = slice(s, s + WIN)
        if not ok[sl].all():
            continue
        lw = lab[sl]
        if (lw < 0).any() or (lw != lw[0]).any():
            continue
        c = s + WIN // 2
        if lw[0] == 1 and (cell[sl] != cell[c]).any():
            continue
        b = bands(amp[sl])                                   # (WIN, L, NB)
        out["amp_mean"].append(b.mean(0))
        out["amp_std"].append(b.std(0))
        out["pow_mean"].append(raw[sl].mean(0))
        out["pow_std"].append(raw[sl].std(0))
        out["rssi"].append(rssi[sl].mean(0))
        out["label"].append(lw[0])
        out["cell"].append(cell[c])
        out["x"].append(x[c])
        out["y"].append(y[c])
        out["t"].append(tt[c])
    info = dict(minutes=len(tt) / HZ / 60, taps=len(taps), other_spans=len(other), windows=len(out["label"]),
                by_label={k: int(np.sum(np.array(out["label"]) == k)) for k in (0, 1, 2)})
    return {k: np.array(v) for k, v in out.items()}, links, info


def main():
    global SITE
    if "--site" in sys.argv:
        i = sys.argv.index("--site")
        SITE = sys.argv[i + 1]
        del sys.argv[i:i + 2]
    sites.get(SITE)
    print("site:", SITE)
    folder, out = sys.argv[1], sys.argv[2]
    files = sorted(f for f in os.listdir(folder) if f.endswith(".bin"))
    allv, links = {}, None
    for f in files:
        name = f[:-4]
        kind, sess = name[:-1], int(name[-1])
        kind = kind.rstrip("_")
        v, lk, info = process(os.path.join(folder, f), kind, links)
        if links is None:
            links = lk
            print("links:", " ".join(f"N{a}<-N{b}" for a, b in links))
        elif lk != links:
            sys.exit(f"{f}: different link set {lk}")
        print(f"{f:14s} {info['minutes']:5.1f} min  taps {info['taps']:3d}  passer-by spans {info['other_spans']:2d}  "
              f"windows {info['windows']:5d}  (empty {info['by_label'][0]}, still {info['by_label'][1]}, walk {info['by_label'][2]})")
        v["session"] = np.full(len(v["label"]), sess, np.int8)
        v["kind"] = np.full(len(v["label"]), name[:-1].rstrip("_"))
        for k, a in v.items():
            allv.setdefault(k, []).append(a)
    res = {k: np.concatenate(a) for k, a in allv.items()}
    geo = sites.geometry(SITE)
    np.savez_compressed(out, links=np.array(links), cells=np.array(CELLS),
                        nodes=np.array([geo["nodes"][i] for i in range(4)]),
                        geometry=np.array(json.dumps(geo)), **res)
    print("saved", out, len(res["label"]), "windows")


if __name__ == "__main__":
    main()
