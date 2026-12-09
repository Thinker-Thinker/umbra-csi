"""
merge_bins.py — join several recordings of the same kind into one .bin + one _events.csv.

    python tools\\merge_bins.py grid\\walk_3.bin walk_a3.bin walk_a3_1.bin@02:36:18 walk_a3_2.bin

Each input may carry @HH:MM:SS (local time on the recording's own clock) to drop everything
recorded before that moment, e.g. a false start. The parts are placed one after another with
a 100 s gap between them: the timestamps of the 2nd, 3rd, ... part (and of their tap marks)
are moved so the gap is 100 s, and their round numbers are renumbered to match, so the merged
file reads like one recording with short pauses. The real times are in the 'original_time'
column of the merged events file.
"""
import csv
import datetime as dt
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import csi_frames as F  # noqa: E402

REC = struct.Struct("<dB")
GAP_S = 100.0
HZ = 50


def read_bin(path):
    with open(path, "rb") as f:
        raw = f.read()
    if not raw.startswith(b"CSI2BIN\n"):
        sys.exit(f"{path}: not a csi_logger_v2 .bin file")
    out, i = [], 8
    while i + REC.size <= len(raw):
        t, ln = REC.unpack_from(raw, i)
        if i + REC.size + ln > len(raw) or ln == 0 or t < 1e9:
            break
        out.append((t, raw[i + REC.size:i + REC.size + ln]))
        i += REC.size + ln
    return out


def local_to_epoch(hhmmss, ref_epoch, utc_offset_h):
    ref = dt.datetime(1970, 1, 1) + dt.timedelta(seconds=ref_epoch + utc_offset_h * 3600)
    h, m, s = (int(x) for x in hhmmss.split(":"))
    want = ref.replace(hour=h, minute=m, second=s, microsecond=0)
    if want < ref - dt.timedelta(hours=12):
        want += dt.timedelta(days=1)
    return (want - dt.datetime(1970, 1, 1)).total_seconds() - utc_offset_h * 3600


def first_usable(recs):
    """Skip records from before the central's round counter restarted (first 10 s)."""
    csi = [(k, F.CSI_HDR.unpack_from(p, 0)[2]) for k, (t, p) in enumerate(recs)
           if p[0] == F.FR_CSI and len(p) == F.CSI_LEN]
    start = 0
    for (k0, r0), (k1, r1) in zip(csi, csi[1:]):
        d = r1 - r0
        if -60000 < d < -1000 and recs[k1][0] - recs[0][0] < 10:
            start = k1
    return start


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    utc_off = 1.0
    for a in sys.argv[1:]:
        if a.startswith("--utc-offset="):
            utc_off = float(a.split("=", 1)[1])
    if len(args) < 3:
        sys.exit(__doc__)
    out_bin, parts = args[0], args[1:]
    merged, events = [], []
    prev_end_t = prev_round = None
    for part in parts:
        path, _, frm = part.partition("@")
        recs = read_bin(path)
        recs = recs[first_usable(recs):]
        t_from = local_to_epoch(frm, recs[0][0], utc_off) if frm else None
        if t_from:
            recs = [r for r in recs if r[0] >= t_from]
        csi_rounds = [F.CSI_HDR.unpack_from(p, 0)[2] for _, p in recs if p[0] == F.FR_CSI and len(p) == F.CSI_LEN]
        if not csi_rounds:
            sys.exit(f"{path}: no CSI left")
        if prev_end_t is None:
            shift, roff = 0.0, 0
        else:
            shift = prev_end_t + GAP_S - recs[0][0]
            roff = (prev_round + int(GAP_S * HZ) - csi_rounds[0]) & 0xFFFF
        last_round = None
        for t, p in recs:
            if p[0] == F.FR_CSI and len(p) == F.CSI_LEN and roff:
                r = (F.CSI_HDR.unpack_from(p, 0)[2] + roff) & 0xFFFF
                p = p[:2] + struct.pack("<H", r) + p[4:]
            if p[0] == F.FR_CSI and len(p) == F.CSI_LEN:
                last_round = F.CSI_HDR.unpack_from(p, 0)[2]
            merged.append((t + shift, p))
        ev_path = path[:-4] + "_events.csv"
        if os.path.exists(ev_path):
            for row in csv.DictReader(open(ev_path)):
                t = float(row["pc_time"])
                if t < recs[0][0] or (t_from and t < t_from):
                    continue
                events.append([f"{t + shift:.3f}", row["wallclock"], row["event"], row["detail"], row["wallclock"]])
        print(f"{os.path.basename(path):22s} {len(recs):7d} frames  {recs[-1][0] - recs[0][0]:6.0f} s"
              + (f"  (from {frm})" if frm else "") + (f"  shifted {shift / 60:+.1f} min" if shift else ""))
        prev_end_t = recs[-1][0] + shift
        prev_round = last_round
    with open(out_bin, "wb") as f:
        f.write(b"CSI2BIN\n")
        for t, p in merged:
            f.write(REC.pack(t, len(p)))
            f.write(p)
    with open(out_bin[:-4] + "_events.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pc_time", "wallclock", "event", "detail", "original_time"])
        w.writerows(events)
    print(f"-> {out_bin} ({len(merged)} frames) and {os.path.basename(out_bin[:-4])}_events.csv ({len(events)} events)")


if __name__ == "__main__":
    main()
