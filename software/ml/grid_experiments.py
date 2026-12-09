"""
grid_experiments.py — what the grid recordings can and cannot do, tested across sessions.

    python grid_experiments.py grid.npz

Every test leaves one session out, trains on the others and tests on it, so a score can
not come from recognising the sitting. With sessions 1 and 2 only, that is 1->2 and 2->1. Features are taken relative to the same session's
empty-room recordings (calibration), which is what a deployed system would have.
"""
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

z = np.load(sys.argv[1])
lab, s, cellv, kind = z["label"], z["session"], z["cell"], z["kind"]
SESSIONS = [int(v) for v in np.unique(s)]
TAGS = [f"test {te}" for te in SESSIONS]
X, Y = z["x"], z["y"]
cells = [str(c) for c in z["cells"]]
links = [tuple(l) for l in z["links"]]
nodes = z["nodes"]
N = len(lab)
CXY = np.array([[0.5 + "ABC".index(c[0]), 0.45 + 0.9 * (int(c[1]) - 1)] for c in cells])


def calibrated():
    """Static features minus the session's empty-room mean; motion features divided by it."""
    am, ast, pm, ps, rs = z["amp_mean"], z["amp_std"], z["pow_mean"], z["pow_std"], z["rssi"]
    out = np.zeros((N, 0))
    parts = {k: [] for k in ("shape", "motion", "level")}
    ref = {}
    for se in SESSIONS:
        e = (lab == 0) & (s == se)
        ref[se] = dict(am=am[e].mean(0), ast=np.median(ast[e], 0), ps=np.median(ps[e], 0), rs=rs[e].mean(0))
    shape = np.stack([am[i] - ref[s[i]]["am"] for i in range(N)]).reshape(N, -1)
    motion = np.stack([np.log(ast[i] / ref[s[i]]["ast"]) for i in range(N)]).reshape(N, -1)
    pmot = np.stack([np.log((ps[i] + 1e-3) / (ref[s[i]]["ps"] + 1e-3)) for i in range(N)])
    level = np.stack([rs[i] - ref[s[i]]["rs"] for i in range(N)])
    return shape, np.concatenate([motion, pmot], 1), level


SHAPE, MOTION, LEVEL = calibrated()
ALL = np.concatenate([SHAPE, MOTION, LEVEL], 1)


def cross(Fx, y, mask, name, reg=False):
    res = []
    for te in SESSIONS:
        a, b = mask & (s != te), mask & (s == te)
        if reg:
            m = RandomForestRegressor(300, min_samples_leaf=3, n_jobs=-1, random_state=0).fit(Fx[a], y[a])
        else:
            m = RandomForestClassifier(300, min_samples_leaf=2, class_weight="balanced", n_jobs=-1,
                                       random_state=0).fit(Fx[a], y[a])
        res.append((m.predict(Fx[b]), b))
    return res


def report_cls(name, Fx, y, mask, chance):
    r = cross(Fx, y, mask, name)
    accs = [balanced_accuracy_score(y[b], p) for p, b in r]
    print(f"  {name:52s} " + "   ".join(f"{t} {100*a_:5.1f}%" for t, a_ in zip(TAGS, accs)) + f"   (chance {chance:.0f}%)")
    return r


print(f"{N} windows of 1 s. Links: " + " ".join(f"N{a}<-N{b}" for a, b in links))
print("\n1. Is someone there? (empty vs person, still or walking)")
pres = (lab > 0).astype(int)
report_cls("all features", ALL, pres, lab >= 0, 50)
for nm, kk in (("still person vs empty only", lab != 2), ("walking person vs empty only", lab != 1)):
    report_cls(nm, ALL, pres, kk, 50)

print("\n2. Is the person moving? (walking vs still)")
mov = (lab == 2).astype(int)
report_cls("all features", ALL, mov, lab > 0, 50)

print("\n3. Which cell is a STILL person in? (9 cells)")
still = lab == 1
for nm, Fx in (("all features", ALL), ("channel shape only", SHAPE), ("signal level (RSSI) only", LEVEL)):
    r = report_cls(nm, Fx, cellv, still, 100 / 9)
r = cross(ALL, cellv, still, "")
for (p, b), te in zip(r, SESSIONS):
    err = np.hypot(*(CXY[p] - CXY[cellv[b]]).T)
    rowok = np.mean(np.array([cells[i][1] for i in p]) == np.array([cells[i][1] for i in cellv[b]]))
    colok = np.mean(np.array([cells[i][0] for i in p]) == np.array([cells[i][0] for i in cellv[b]]))
    base = np.hypot(*(CXY[cellv[b]] - CXY[4]).T)
    print(f"     test session {te} (trained on the others): median error {np.median(err):.2f} m, mean {err.mean():.2f} m "
          f"(always guessing the centre: mean {base.mean():.2f} m); right column {100*colok:.0f}%, right row {100*rowok:.0f}%")
    cm = confusion_matrix(cellv[b], p, labels=range(9))
    print("       true\\pred " + " ".join(f"{c:>4s}" for c in cells))
    for i in range(9):
        print(f"       {cells[i]:>9s} " + " ".join(f"{v:4d}" for v in cm[i]))

print("\n4. Where is a WALKING person? (x, y in metres, regression)")
walk = lab == 2
for nm, Fx in (("all features", ALL), ("motion only", MOTION)):
    px = cross(Fx, X, walk, "", reg=True)
    py = cross(Fx, Y, walk, "", reg=True)
    out = []
    for (ax, b), (ay, _) in zip(px, py):
        err = np.hypot(ax - X[b], ay - Y[b])
        base = np.hypot(X[b] - 1.5, Y[b] - 1.35)
        out.append(f"median {np.median(err):.2f} m / mean {err.mean():.2f} m (centre guess {base.mean():.2f} m)")
    print(f"  {nm:20s} " + "   ".join(f"{t}: {o}" for t, o in zip(TAGS, out)))

print("\n5. Link-based imaging, no training (each link 'lights up' a strip of floor)")
P = nodes
gx, gy = np.meshgrid(np.linspace(0.05, 2.95, 30), np.linspace(0.05, 2.65, 27))
G = np.stack([gx.ravel(), gy.ravel()], 1)
W = []
for rx, tx in links:
    a, b = P[rx], P[tx]
    d = np.linalg.norm(a - b)
    excess = np.linalg.norm(G - a, axis=1) + np.linalg.norm(G - b, axis=1) - d
    W.append(np.exp(-excess / 0.25))                     # soft ellipse around the direct path
W = np.array(W)                                           # (L, pixels)
W /= W.sum(1, keepdims=True)
for nm, D, msk in (("walking, motion level per link", MOTION[:, :len(links) * 16].reshape(N, len(links), 16).mean(-1), walk),
                   ("still, |RSSI change| per link", np.abs(LEVEL), still)):
    Dm = np.clip(D[msk], 0, None)
    img = Dm @ W                                         # (n, pixels)
    est = G[img.argmax(1)]
    tx_, ty_ = (X[msk], Y[msk])
    err = np.hypot(est[:, 0] - tx_, est[:, 1] - ty_)
    base = np.hypot(tx_ - 1.5, ty_ - 1.35)
    print(f"  {nm:34s} median error {np.median(err):.2f} m, mean {err.mean():.2f} m (centre guess {base.mean():.2f} m)")

print("\n6. Which links react to a person in each cell (still, median |RSSI change| dB, both sessions)")
print("      cell  " + "  ".join(f"N{a}<-N{b}" for a, b in links))
for i, c in enumerate(cells):
    m = still & (cellv == i)
    print(f"      {c:>4s}  " + "  ".join(f"{v:6.1f}" for v in np.median(np.abs(LEVEL[m]), 0)))
