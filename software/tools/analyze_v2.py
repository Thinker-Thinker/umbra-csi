"""
analyze_v2.py — health + quality report for a csi_logger_v2 .bin capture.

    python analyze_v2.py run1.bin

Reports: per-link rate / loss / gaps / RSSI, arrival-time jitter inside the round
(phase_us), node and central health counters, reboots, serial-line load, and a
reciprocity check for every link pair that was captured in both directions
(needs `relay all`; with 12 links use `round 40000` so the serial line copes).
"""

import argparse
import struct
import sys
from collections import defaultdict

import numpy as np

import csi_frames as F

REC = struct.Struct("<dB")


def load(path):
    with open(path, "rb") as f:
        raw = f.read()
    if not raw.startswith(b"CSI2BIN\n"):
        sys.exit("Not a csi_logger_v2 .bin file.")
    i, n = 8, len(raw)
    recs, node_st, cen_st, texts = [], [], [], []
    nbytes = 0
    while i + REC.size <= n:
        t, ln = REC.unpack_from(raw, i)
        i += REC.size
        if i + ln > n:
            break
        if ln == 0 or t < 1e9:      # zero-filled / torn tail (PC crashed or lost power mid-write)
            break
        p = raw[i:i + ln]
        i += ln
        nbytes += ln + 5
        if p[0] == F.FR_CSI and ln == F.CSI_LEN:
            c = F.decode_csi(p)
            c["t"] = t
            recs.append(c)
        elif p[0] == F.FR_NODE_STATUS and ln in (F.NODE_ST.size, F.NODE_ST_V2_SIZE):
            s = F.decode_node_status(p)
            s["t"] = t
            node_st.append(s)
        elif p[0] == F.FR_CENTRAL_STATUS and ln in (F.CEN_ST.size, F.CEN_ST_OLD_SIZE):
            s = F.decode_central_status(p)
            s["t"] = t
            cen_st.append(s)
        elif p[0] == F.FR_TEXT:
            texts.append((t, F.decode_text(p)))
    return recs, node_st, cen_st, texts, nbytes


def unwrap(rounds):
    out = np.zeros(len(rounds), dtype=np.int64)
    off = 0
    prev = int(rounds[0])
    for i, r in enumerate(rounds):
        r = int(r)
        if r < prev - 0x8000:
            off += 0x10000
        elif r > prev + 0x8000:
            off -= 0x10000
        out[i] = r + off
        prev = r
    return out


def amp(rec):
    d = np.frombuffer(rec["data"], dtype=np.int8).astype(float).reshape(-1, 2)
    return np.hypot(d[:, 0], d[:, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bin_file")
    a = ap.parse_args()
    recs, node_st, cen_st, texts, nbytes = load(a.bin_file)
    if not recs:
        print("No CSI records in this file.")
        return
    t0, t1 = recs[0]["t"], recs[-1]["t"]
    dur = max(t1 - t0, 1e-9)
    print(f"{a.bin_file}\nrecords={len(recs)}  duration={dur:.0f}s  overall={len(recs)/dur:.1f}/s  "
          f"serial load ~{100*nbytes/dur/F.SERIAL_BYTES_PER_S:.0f}% of 921600 baud\n")

    by = defaultdict(list)
    for r in recs:
        by[(r["rx"], r["tx"])].append(r)

    print("Per link (rx<-tx):")
    print("  link     records   rate/s  lost%  maxgap(rounds)  RSSI avg/min/max   arrival phase us avg±sd [min..max]  coasted%")
    series = {}
    for key in sorted(by):
        d = by[key]
        rd = unwrap(np.array([x["round"] for x in d]))
        series[key] = (rd, d)
        diffs = np.diff(rd)
        # Round numbers can jump backwards when the central restarts (its counter starts at 0
        # while nodes were still counting). Only count forward steps of plausible size.
        good = diffs[(diffs > 0) & (diffs < 500)]
        missing = int((good - 1).sum())
        span = int(good.sum()) + 1
        lost = 100.0 * missing / max(span, 1)
        maxgap = int(good.max() - 1) if len(good) else 0
        rs = np.array([x["rssi"] for x in d])
        ph = np.array([x["phase_us"] for x in d], float)
        coast = 100.0 * np.mean([x["flags"] & 1 for x in d])
        print(f"  N{key[0]}<-N{key[1]}  {len(d):8d}  {len(d)/dur:6.1f}  {lost:5.1f}  {maxgap:8d}        "
              f"{rs.mean():6.1f}/{rs.min():4d}/{rs.max():4d}   |  {ph.mean():6.0f} ± {ph.std():<4.0f} [{ph.min():.0f}..{ph.max():.0f}]   |  {coast:5.1f}")

    print("\nNode health (counters are lifetime totals, so the values below are the CHANGE DURING THIS RECORDING):")
    nodes = sorted({s["node"] for s in node_st})
    for n in nodes:
        ss = [s for s in node_st if s["node"] == n]
        first, last = ss[0], ss[-1]
        reboots = sum(1 for x, y in zip(ss, ss[1:]) if y["uptime_ms"] < x["uptime_ms"])
        rounds = max(1, (last["round"] - first["round"]) & 0xFFFF)
        def dlt(k):
            return (last[k] - first[k]) & 0xFFFF
        print(f"  node {n}: status msgs={len(ss)} reboots={reboots} boot reasons seen="
              f"{sorted({F.reset_name(s['reset']) for s in ss})}")
        print(f"          missed SYNCs={dlt('sync_miss')} ({100*dlt('sync_miss')/rounds:.1f}% of rounds)  "
              f"resyncs={dlt('resyncs')}  failed report sends={dlt('send_fail')}  "
              f"report overruns={dlt('report_overrun')}  beacons skipped (timer late)={dlt('late_skip')}  "
              f"slot-gate rejects={dlt('gate_reject')}")
        def pct(k, q):
            return int(np.percentile([s[k] for s in ss], q))
        print(f"          timing (1 s maxima, p50/p90/max us): beacon late {pct('late_max_us',50)}/{pct('late_max_us',90)}/{max(s['late_max_us'] for s in ss)}  "
              f"report-start late {pct('report_late_us',50)}/{pct('report_late_us',90)}/{max(s['report_late_us'] for s in ss)}  "
              f"SYNC callback delay {pct('sync_lat_us',50)}/{pct('sync_lat_us',90)}/{max(s['sync_lat_us'] for s in ss)}  "
              f"record send time max {pct('send_max_us',50)}/{pct('send_max_us',90)}/{max(s['send_max_us'] for s in ss)} avg {int(np.mean([s['send_avg_us'] for s in ss]))}")
    if not nodes:
        print("  (no node status messages received)")

    print("\nCentral:")
    if cen_st:
        last = cen_st[-1]
        reboots = sum(1 for x, y in zip(cen_st, cen_st[1:]) if y["uptime_ms"] < x["uptime_ms"])
        print(f"  reboots={reboots} q_drop={last['q_drop']} rx_bad={last['rx_bad']} sync_fail={last['sync_fail']} "
              f"sync_jitter_max={max(s['jitter_max_us'] for s in cen_st)}us "
              f"queue_high_water={max(s['q_hwm'] for s in cen_st)}/100")
        rs = np.array([s["node_rssi"] for s in cen_st], float)
        if (rs != 0).any():
            rs[rs == 0] = np.nan
            print("  how well the central hears each node (dBm, median / weakest second): "
                  + "   ".join(f"N{i}: {np.nanmedian(rs[:, i]):.0f} / {np.nanmin(rs[:, i]):.0f}" for i in range(rs.shape[1])))
    for t, s in texts:
        print(f"  text: {s}")

    # ---- reciprocity ------------------------------------------------------
    pairs = [(a_, b_) for (a_, b_) in sorted(by) if a_ < b_ and (b_, a_) in by]
    print("\nReciprocity (link A<-B vs B<-A, matched by round):")
    if not pairs:
        print("  no pair captured in both directions. Type `relay all` in the logger "
              "(and `round 40000` to keep the serial line under 100%).")
    for (x, y) in pairs:
        r1, d1 = series[(x, y)]
        r2, d2 = series[(y, x)]
        common, i1, i2 = np.intersect1d(r1, r2, return_indices=True)
        if len(common) < 50:
            print(f"  N{x}<->N{y}: only {len(common)} matched rounds")
            continue
        A1 = np.array([amp(d1[i]) for i in i1])
        A2 = np.array([amp(d2[i]) for i in i2])
        n1 = A1 / A1.mean(1, keepdims=True)
        n2 = A2 / A2.mean(1, keepdims=True)
        prof = np.corrcoef(n1.mean(0), n2.mean(0))[0, 1]
        cross = np.abs(n1 - n2).mean()
        floor = 0.5 * (np.abs(np.diff(n1, axis=0)).mean() + np.abs(np.diff(n2, axis=0)).mean())
        f1, f2 = n1 - n1.mean(0), n2 - n2.mean(0)
        fc = np.nanmean([np.corrcoef(f1[:, k], f2[:, k])[0, 1] for k in range(f1.shape[1])])
        dphase = np.mean([abs(d1[i]["phase_us"] - d2[j]["phase_us"]) for i, j in zip(i1, i2)])
        print(f"  N{x}<->N{y}: matched={len(common)}  static-shape corr={prof:.3f}  |diff|={cross:.3f} "
              f"(noise floor {floor:.3f})  fluctuation corr={fc:.3f}  capture-time offset~{dphase:.0f}us")
    if pairs:
        print("  Static corr near 1 and |diff| near the noise floor = same channel in both directions.\n"
              "  Fluctuation corr is ~0 for a static room (noise only) and rises when something moves:\n"
              "  record a walk to test reciprocity under motion.")


if __name__ == "__main__":
    main()
