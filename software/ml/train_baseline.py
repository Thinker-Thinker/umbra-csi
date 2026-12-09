"""
train_baseline.py — first activity model: hand-made features + a random forest.

    python train_baseline.py act.npz

Trains on session 1 and tests on session 2 (and the reverse), which is the honest test:
the two sessions were recorded apart, so the model cannot score by recognising the sitting.
"""
import sys
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, balanced_accuracy_score

BANDS = 8


def features(X, use_static=False):
    """X: (N, T, L, S) normalised amplitude. Motion features only, unless use_static."""
    N, T, L, S = X.shape
    Xb = X.reshape(N, T, L, BANDS, -1)[..., : S // BANDS].mean(-1) if False else \
         np.stack([X[..., i * S // BANDS:(i + 1) * S // BANDS].mean(-1) for i in range(BANDS)], -1)   # (N,T,L,B)
    f = []
    sd = X.std(1)                                   # per-subcarrier variation over the window
    f.append(sd.mean(-1)); f.append(sd.max(-1)); f.append(np.median(sd, -1))
    f.append(Xb.std(1).reshape(N, -1))              # per band variation
    d = np.abs(np.diff(X, axis=1))                  # frame-to-frame change
    f.append(d.mean((1, 3))); f.append(np.percentile(d.mean(3), 90, axis=1))
    half = X[:, : T // 2].mean(1) - X[:, T // 2:].mean(1)   # slow drift inside the window
    f.append(np.abs(half).mean(-1))
    # spectrum of the band signals: how fast things change (walking vs breathing-scale changes)
    sp = np.abs(np.fft.rfft(Xb - Xb.mean(1, keepdims=True), axis=1))          # (N, F, L, B)
    for lo, hi in ((1, 3), (3, 8), (8, 20), (20, 51)):                         # 0.5-1, 1.5-3.5, 4-10, 10-25 Hz
        f.append(sp[:, lo:hi].mean((1, 3)))
    if use_static:
        f.append(Xb.mean(1).reshape(N, -1))         # static channel shape (depends on where things are)
    return np.concatenate([a.reshape(N, -1) for a in f], 1)


def run(z, use_static):
    X, y, s, classes = z["X"], z["y"], z["session"], [str(c) for c in z["classes"]]
    Fx = features(X, use_static)
    res = []
    for tr, te in ((1, 2), (2, 1)):
        clf = RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=0)
        clf.fit(Fx[s == tr], y[s == tr])
        p = clf.predict(Fx[s == te])
        acc, bal = accuracy_score(y[s == te], p), balanced_accuracy_score(y[s == te], p)
        cm = confusion_matrix(y[s == te], p, labels=range(len(classes)))
        res.append((tr, te, acc, bal, cm))
        print(f"\ntrain session {tr} -> test session {te}: accuracy {100*acc:.1f}%  balanced {100*bal:.1f}%   ({len(p)} windows)")
        print("   true \\ predicted  " + "  ".join(f"{c[:8]:>8s}" for c in classes))
        for i, c in enumerate(classes):
            print(f"   {c:16s}  " + "  ".join(f"{v:8d}" for v in cm[i]) + f"   recall {100*cm[i,i]/max(cm[i].sum(),1):.0f}%")
    return res, classes


if __name__ == "__main__":
    z = np.load(sys.argv[1])
    print("=== motion features only ===")
    run(z, False)
    print("\n=== motion + static channel shape ===")
    run(z, True)
