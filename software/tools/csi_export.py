"""
csi_export.py — convert a csi_logger_v2 .bin into a NumPy .npz for training.

    python csi_export.py run1.bin            # -> run1.npz
    python csi_export.py run1.bin --csv      # also run1.csv (big)

Arrays in the .npz (one entry per CSI record, in arrival order):
  t_pc      float64  PC receive time (seconds, coarse: USB buffering adds jitter)
  round     int64    unwrapped round number  -> true time = round * round_us (+ phase_us)
  phase_us  uint16   capture time inside the round (microseconds after SYNC)
  rx, tx    uint8    receiving / transmitting node
  rssi      int8
  noise     int8
  flags     uint8    bit0 = captured while the node was coasting (SYNC missed)
  iq        int8     shape (N, 118, 2) = (imag, real) per kept HT-LTF subcarrier
  amp       float32  shape (N, 118) amplitude, for convenience
Use round (not t_pc) as the clock; with the default config round_us = 20000.
"""

import sys

import numpy as np

import csi_frames as F
from analyze_v2 import load, unwrap


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    want_csv = "--csv" in sys.argv
    if len(args) != 1:
        sys.exit("usage: python csi_export.py run.bin [--csv]")
    recs, _, _, _, _ = load(args[0])
    if not recs:
        sys.exit("no CSI records")
    n = len(recs)
    iq = np.empty((n, F.KEEP_PAIRS, 2), dtype=np.int8)
    for i, r in enumerate(recs):
        iq[i] = np.frombuffer(r["data"], dtype=np.int8).reshape(-1, 2)
    out = args[0].rsplit(".", 1)[0] + ".npz"
    np.savez_compressed(
        out,
        t_pc=np.array([r["t"] for r in recs]),
        round=unwrap(np.array([r["round"] for r in recs])),
        phase_us=np.array([r["phase_us"] for r in recs], dtype=np.uint16),
        rx=np.array([r["rx"] for r in recs], dtype=np.uint8),
        tx=np.array([r["tx"] for r in recs], dtype=np.uint8),
        rssi=np.array([r["rssi"] for r in recs], dtype=np.int8),
        noise=np.array([r["noise"] for r in recs], dtype=np.int8),
        flags=np.array([r["flags"] for r in recs], dtype=np.uint8),
        iq=iq,
        amp=np.hypot(iq[..., 0], iq[..., 1]).astype(np.float32),
    )
    print(f"{n} records -> {out}")
    if want_csv:
        import csv
        cpath = args[0].rsplit(".", 1)[0] + ".csv"
        with open(cpath, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_pc", "round", "phase_us", "rx", "tx", "rssi", "noise", "flags"]
                       + [f"{k}{i}" for i in range(F.KEEP_PAIRS) for k in ("im", "re")])
            for i, r in enumerate(recs):
                w.writerow([f"{r['t']:.6f}", r["round"], r["phase_us"], r["rx"], r["tx"],
                            r["rssi"], r["noise"], r["flags"]] + iq[i].reshape(-1).tolist())
        print(f"also CSV -> {cpath}  (large: ~1 KB per record)")


if __name__ == "__main__":
    main()
