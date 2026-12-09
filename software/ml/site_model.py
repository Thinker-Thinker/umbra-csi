"""
site_model.py — train the presence / motion / position models for ONE site.

    python site_model.py grid.npz site_model.pkl
    python site_model.py grid.npz model_s1.pkl --session 1    # train on session 1 only
    python site_model.py grid.npz model_s23.pkl --session 2,3 # train on sessions 2 and 3

Train on one session only when you want to replay the OTHER session in live_map.py as an
honest demo (a model shown the data it was trained on looks better than it really is).

Uses every window in grid.npz (both sessions). Features are taken relative to an
empty-room reference, so at run time the live map needs a short empty-room calibration
(the first ~30 s of a run, or a separate empty recording).

The same feature code is imported by live_map.py, so training and live use match exactly.
"""
import json
import pickle
import sys

import numpy as np

FEATURE_KEYS = ("amp_mean", "amp_std", "pow_std", "rssi")


def reference(windows):
    """windows: dict of arrays (amp_mean, amp_std, pow_std, rssi) from EMPTY-room windows."""
    return dict(am=windows["amp_mean"].mean(0), ast=np.median(windows["amp_std"], 0),
                ps=np.median(windows["pow_std"], 0), rs=windows["rssi"].mean(0))


def relative(w, ref):
    """w: dict of arrays for N windows -> (N, F) feature matrix relative to the empty reference."""
    n = len(w["rssi"])
    shape = (w["amp_mean"] - ref["am"]).reshape(n, -1)
    motion = np.log(w["amp_std"] / ref["ast"]).reshape(n, -1)
    pmot = np.log((w["pow_std"] + 1e-3) / (ref["ps"] + 1e-3))
    level = w["rssi"] - ref["rs"]
    return np.concatenate([shape, motion, pmot, level], 1)


def train(npz_path, only_session=None):
    from sklearn.ensemble import RandomForestClassifier
    z = dict(np.load(npz_path))
    if only_session is not None:
        keep = np.isin(z["session"], only_session)
        for k in ("amp_mean", "amp_std", "pow_mean", "pow_std", "rssi", "label", "cell", "x", "y", "t", "session", "kind"):
            z[k] = z[k][keep]
    lab, s, cell = z["label"], z["session"], z["cell"]
    Fx = np.zeros((len(lab), 0))
    parts = []
    for se in np.unique(s):
        m = s == se
        e = m & (lab == 0)
        ref = reference({k: z[k][e] for k in FEATURE_KEYS})
        parts.append((m, relative({k: z[k][m] for k in FEATURE_KEYS}, ref)))
    Fx = np.zeros((len(lab), parts[0][1].shape[1]))
    for m, f in parts:
        Fx[m] = f

    def rf():
        return RandomForestClassifier(300, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=0)

    def where_moving_missing():
        print("note: no walking windows yet, so a moving person is placed with the still-person model")
        return None

    present = rf().fit(Fx[lab >= 0], (lab[lab >= 0] > 0).astype(int))
    moving = rf().fit(Fx[lab > 0], (lab[lab > 0] == 2).astype(int))
    # Position: a still person is placed with all features; a moving person with the motion
    # features only (they tracked a walking person best: 0.60-0.67 m vs 0.73-0.85 m with all).
    L, B = z["amp_mean"].shape[1], z["amp_mean"].shape[2]
    motion_cols = np.arange(L * B, 2 * L * B + L)
    still = (lab == 1) & (cell >= 0)
    walk = (lab == 2) & (cell >= 0)
    where = rf().fit(Fx[still], cell[still])
    where_moving = rf().fit(Fx[walk][:, motion_cols], cell[walk]) if walk.sum() >= 20 else where_moving_missing()
    geo = json.loads(str(z["geometry"])) if "geometry" in z else None    # None = old corridor dataset
    out = dict(geometry=geo, present=present, moving=moving, where=where, where_moving=where_moving,
                motion_cols=motion_cols, cells=[str(c) for c in z["cells"]],
                links=[tuple(int(v) for v in l) for l in z["links"]], nodes=z["nodes"].tolist(),
                trained_on=npz_path, sessions=sorted(int(v) for v in np.unique(s)), windows=int(len(lab)))
    if out["where_moving"] is None:
        del out["where_moving"]
    return out


if __name__ == "__main__":
    sess = ([int(v) for v in sys.argv[sys.argv.index("--session") + 1].split(",")]
            if "--session" in sys.argv else None)
    model = train(sys.argv[1], sess)
    with open(sys.argv[2], "wb") as f:
        pickle.dump(model, f)
    print(f"saved {sys.argv[2]}: presence, motion and 9-cell models from {model['windows']} windows "
          f"(sessions {model['sessions']}, site {(model['geometry'] or {}).get('site', 'corridor')})")
