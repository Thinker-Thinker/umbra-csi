"""
build_dataset.py — turn labelled csi_logger_v2 recordings into fixed-length windows.

    python build_dataset.py <folder with CLASS_SESSION.bin + CLASS_SESSION_events.csv> out.npz

File name = label and session, e.g. walking_1.bin (class "walking", session 1).
For every file:
  * each link's amplitudes are put on the round clock (50 Hz) and gaps up to MAX_FILL_S are
    filled by linear interpolation; longer gaps are left as missing,
  * spans marked with the logger keys are cut out (someone crossing, the subject changing
    spot), with a margin, in every class except "walking",
  * the first/last seconds are dropped (operator walking to and from the laptop),
  * 2 s windows (1 s step) with no missing sample on any link are kept.
Output arrays: X (N, T=100, links=6, subcarriers=118) float32 amplitude, normalised per frame;
y (N,) class index; session (N,); file_idx (N,); t (N,) window start in seconds; classes; links.
"""
import csv, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import csi_frames as F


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
WIN, STEP = 100, 50
MAX_FILL_S = 1.0
HEAD_S, TAIL_S = 15.0, 10.0
MARGIN_S = 1.5
ORPHAN_END_S, ORPHAN_START_S = 10.0, 15.0
START_KEYS = ("walk_right", "walk_left", "key_m")
LINKS = []          # filled in main() from the first recording (the relay map decides which links exist)


def clean_rounds(recs):
    """Drop the records from before the central's round counter restarted; return unwrapped rounds."""
    r = np.array([x["round"] for x in recs], dtype=np.int64)
    d = np.diff(r)
    bad = np.where((d < -1000) | (d > 1000))[0]
    bad = [b for b in bad if not (d[b] < -60000)]          # a 16-bit wrap is not a restart
    start = (max(bad) + 1) if bad else 0
    # only accept restarts in the first 10 s; later ones would be a real problem
    if bad and recs[start]["t"] - recs[0]["t"] > 10:
        raise RuntimeError("round counter jumped in the middle of the file")
    recs = recs[start:]
    r = r[start:]
    out = np.zeros(len(r), dtype=np.int64); off = 0
    for i in range(len(r)):
        if i and r[i] < r[i - 1] - 0x8000: off += 0x10000
        out[i] = r[i] + off
    return recs, out


def excluded_spans(events_csv):
    spans, open_t = [], None
    if not os.path.exists(events_csv):
        return spans
    for row in csv.DictReader(open(events_csv)):
        if row["event"] != "MARK":
            continue
        t, d = float(row["pc_time"]), row["detail"]
        if d.startswith("pos_"):                      # position taps from the grid pad: not a cut
            continue
        if d in START_KEYS:
            if open_t is not None:                    # start after start: close the first generously
                spans.append((open_t, min(t, open_t + ORPHAN_START_S)))
            open_t = t
        else:                                         # walk_end or any other key = end
            if open_t is None:
                spans.append((t - ORPHAN_END_S, t))
            else:
                spans.append((open_t, t)); open_t = None
    if open_t is not None:
        spans.append((open_t, open_t + ORPHAN_START_S))
    return [(a - MARGIN_S, b + MARGIN_S) for a, b in spans]


def process(path, cls):
    recs, _, _, _, _ = load(path)
    recs, rd = clean_rounds(recs)
    t = np.array([x["t"] for x in recs])
    r0 = rd.min(); n = int(rd.max() - r0) + 1
    t_off = np.median(t - (rd - r0) / HZ)             # pc time of round r0
    amp = np.full((n, len(LINKS), F.KEEP_PAIRS), np.nan, dtype=np.float32)
    lid = {k: i for i, k in enumerate(LINKS)}
    for x, rr in zip(recs, rd):
        k = lid.get((x["rx"], x["tx"]))
        if k is None: continue
        d = np.frombuffer(x["data"], dtype=np.int8).astype(np.float32).reshape(-1, 2)
        a = np.hypot(d[:, 0], d[:, 1])
        m = a.mean()
        amp[rr - r0, k] = a / m if m > 0 else np.nan  # per-frame normalisation removes AGC steps
    ok = np.ones(n, bool)
    for k in range(len(LINKS)):
        have = ~np.isnan(amp[:, k, 0])
        idx = np.where(have)[0]
        if len(idx) < 2:
            ok[:] = False; continue
        gaps = np.diff(idx)
        for i in np.where(gaps > 1)[0]:
            a, b = idx[i], idx[i + 1]
            if b - a <= MAX_FILL_S * HZ:
                w = (np.arange(a + 1, b) - a)[:, None] / (b - a)
                amp[a + 1:b, k] = amp[a, k] * (1 - w) + amp[b, k] * w
            else:
                ok[a + 1:b] = False
        ok[:idx[0]] = False; ok[idx[-1] + 1:] = False
    tt = t_off + np.arange(n) / HZ
    ok &= (tt > t.min() + HEAD_S) & (tt < t.max() - TAIL_S)
    cut = 0
    if cls != "walking":
        for a, b in excluded_spans(path[:-4] + "_events.csv"):
            m = (tt >= a) & (tt <= b); cut += int((m & ok).sum()); ok &= ~m
    X, T0 = [], []
    for s in range(0, n - WIN + 1, STEP):
        if ok[s:s + WIN].all():
            X.append(amp[s:s + WIN]); T0.append(s / HZ)
    info = dict(seconds=n / HZ, usable=float(ok.mean()), cut_s=cut / HZ, windows=len(X))
    return np.array(X, dtype=np.float32), np.array(T0, dtype=np.float32), info


def detect_links(path):
    """Links that carry a normal data rate in this file (ignores leftovers from a previous relay map)."""
    recs, _, _, _, _ = load(path)
    n = {}
    for x in recs:
        k = (x["rx"], x["tx"]); n[k] = n.get(k, 0) + 1
    top = max(n.values())
    return sorted(k for k, v in n.items() if v > 0.5 * top)


def main():
    folder, out = sys.argv[1], sys.argv[2]
    files = sorted(f for f in os.listdir(folder) if f.endswith(".bin"))
    LINKS[:] = detect_links(os.path.join(folder, files[0]))
    print("links:", " ".join(f"N{a}<-N{b}" for a, b in LINKS))
    for f in files[1:]:
        other = detect_links(os.path.join(folder, f))
        if other != LINKS:
            sys.exit(f"{f} was recorded with a different relay map ({other}); keep such files in a separate folder")
    classes = sorted({f.rsplit("_", 1)[0] for f in files})
    Xs, ys, ss, fs, ts = [], [], [], [], []
    for fi, f in enumerate(files):
        cls, sess = f[:-4].rsplit("_", 1)
        X, T0, info = process(os.path.join(folder, f), cls)
        print(f"{f:16s} {info['seconds']:6.0f}s  usable {100*info['usable']:3.0f}%  cut by marks {info['cut_s']:4.0f}s  windows {info['windows']}")
        Xs.append(X); ys += [classes.index(cls)] * len(X); ss += [int(sess[0])] * len(X); fs += [fi] * len(X); ts.append(T0)
    np.savez_compressed(out, X=np.concatenate(Xs), y=np.array(ys), session=np.array(ss), file_idx=np.array(fs),
                        t=np.concatenate(ts), classes=np.array(classes), links=np.array(LINKS), files=np.array(files))
    print("saved", out, np.concatenate(Xs).shape, "classes", classes)


if __name__ == "__main__":
    main()
