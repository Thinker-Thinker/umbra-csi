"""
venue_model.py - one checkpoint for a NEW room (e.g. the defence venue).

    python ml\\venue_model.py room_clean.npz grid.npz venue_model.pkl                 # all room sessions
    python ml\\venue_model.py room_clean.npz grid.npz venue_s23.pkl --holdout 1      # leave room session 1 out

What it applies from the experiments:
  * presence: SVM (RBF) trained on BOTH sites - it transferred best to an unseen site
    (room->corridor 84.1 %, corridor->room 83.1 %) and adding the other site never hurt it
  * walking vs still: random forest on both sites (95-98 %, ~95 % on an unseen site)
  * position: random forests trained on the room (same 1.83 x 3.14 m node layout), still
    person with all features, walking person with motion features only
  * live_map.py smooths the cell estimate with the movement rule (a person only moves to a
    neighbouring cell and does not vanish); see Engine.step
Features are relative to an empty-room reference, so at the venue the first 30 s must be
recorded with the area empty (or pass --calib empty.bin to live_map.py).
"""
import json, pickle, sys
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from site_model import FEATURE_KEYS, reference, relative


def feats(z, offset):
    lab, s = z["label"], z["session"]
    F = None
    for se in np.unique(s):
        m = s == se
        ref = reference({k: z[k][m & (lab == 0)] for k in FEATURE_KEYS})
        f = relative({k: z[k][m] for k in FEATURE_KEYS}, ref)
        F = np.zeros((len(lab), f.shape[1])) if F is None else F
        F[m] = f
    return F, lab, z["cell"], s + offset


def rf():
    return RandomForestClassifier(300, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=0)


if __name__ == "__main__":
    holdout = None
    if "--holdout" in sys.argv:
        i = sys.argv.index("--holdout"); holdout = int(sys.argv[i + 1]); del sys.argv[i:i + 2]
    room = dict(np.load(sys.argv[1], allow_pickle=True))
    if holdout is not None:
        keep = room["session"] != holdout
        for k, v in list(room.items()):
            if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(keep) and k not in ("links", "cells", "nodes"):
                room[k] = v[keep]
        print(f"room session {holdout} left out: replay it for an honest demo")
    other = [dict(np.load(p, allow_pickle=True)) for p in sys.argv[2:-1]]
    Fr, lr, cr, _ = feats(room, 0)
    parts = [(Fr, lr)] + [feats(z, 10 * (i + 1))[:2] for i, z in enumerate(other)]
    F = np.concatenate([p[0] for p in parts]); lab = np.concatenate([p[1] for p in parts])
    ok = lab >= 0
    present = make_pipeline(StandardScaler(), SVC(C=1.0, gamma="scale", probability=True,
                                                  class_weight="balanced", random_state=0))
    present.fit(F[ok], (lab[ok] > 0).astype(int))
    moving = rf().fit(F[lab > 0], (lab[lab > 0] == 2).astype(int))
    L, B = room["amp_mean"].shape[1], room["amp_mean"].shape[2]
    motion_cols = np.arange(L * B, 2 * L * B + L)
    still = (lr == 1) & (cr >= 0); walk = (lr == 2) & (cr >= 0)
    where = rf().fit(Fr[still], cr[still])
    where_moving = rf().fit(Fr[walk][:, motion_cols], cr[walk])
    out = dict(geometry=json.loads(str(room["geometry"])), present=present, moving=moving, where=where,
               where_moving=where_moving, motion_cols=motion_cols, cells=[str(c) for c in room["cells"]],
               links=[tuple(int(v) for v in l) for l in room["links"]], nodes=room["nodes"].tolist(),
               movement_rule=dict(stay_still=0.98, stay_walk=0.5, hop_s=0.5, gap_s=0.75),
               trained_on=sys.argv[1:-1], windows=int(len(lab)))
    with open(sys.argv[-1], "wb") as f:
        pickle.dump(out, f)
    print(f"saved {sys.argv[-1]} from {len(lab)} windows ({len(lr)} room)")
