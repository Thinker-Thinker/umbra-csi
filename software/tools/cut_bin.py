"""
cut_bin.py — remove a bad stretch (e.g. someone walking past) from a recording.

    python tools\\cut_bin.py sitting_3.bin sit_3_clean.bin 00:30:40-00:31:13 [more spans...]

Times are local wall-clock (HH:MM:SS, UTC+1 by default; --utc-offset=H to change).
Every frame and every events-file row inside each span is dropped. The hole is longer
than 1 s, so the dataset builder never makes a window across it.
"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from merge_bins import read_bin, local_to_epoch, REC  # noqa: E402


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    utc = 1.0
    for a in sys.argv[1:]:
        if a.startswith("--utc-offset="):
            utc = float(a.split("=", 1)[1])
    if len(args) < 3:
        sys.exit(__doc__)
    src, dst, spans = args[0], args[1], args[2:]
    recs = read_bin(src)
    cuts = []
    for s in spans:
        a, b = s.split("-")
        cuts.append((local_to_epoch(a, recs[0][0], utc), local_to_epoch(b, recs[0][0], utc)))
    inside = lambda t: any(a <= t <= b for a, b in cuts)
    keep = [(t, p) for t, p in recs if not inside(t)]
    with open(dst, "wb") as f:
        f.write(b"CSI2BIN\n")
        for t, p in keep:
            f.write(REC.pack(t, len(p)))
            f.write(p)
    ev = src[:-4] + "_events.csv"
    n_ev = 0
    if os.path.exists(ev):
        rows = list(csv.reader(open(ev)))
        out = [rows[0]] + [r for r in rows[1:] if not inside(float(r[0]))]
        n_ev = len(rows) - len(out)
        with open(dst[:-4] + "_events.csv", "w", newline="") as f:
            csv.writer(f).writerows(out)
    print(f"{os.path.basename(src)}: dropped {len(recs) - len(keep)} frames and {n_ev} events -> {dst}")


if __name__ == "__main__":
    main()
