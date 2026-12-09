"""
cnn_lstm.py — CNN-LSTM for presence, motion and position, trained on the grid recordings.

    pip install torch
    python cnn_lstm.py build <grid folder> seq.npz        # once: sequences from the recordings
    python cnn_lstm.py test  seq.npz                       # leave one session out: train on the rest, test on it
    python cnn_lstm.py train seq.npz cnn_lstm.pt           # final model on all sessions

Input per 1 s window: 50 time steps x 6 links x 34 values: 16 subcarrier-band amplitudes and
RSSI, each both relative to that session's empty-room recordings and relative to the window's
own mean. Labels and cuts are exactly the
ones grid_dataset.py uses (taps, passer-by spans, 1 s tap lead).

Network: per time step a small CNN mixes bands and links, an LSTM follows the 50 steps, and
three heads answer: is someone there, are they moving, which of the 9 cells.
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import grid_dataset as G  # noqa: E402

NB = G.NB


# --------------------------------------------------------------------------- data
def sequences_from(path, kind, links=None):
    recs, _, _, _, _ = G.load(path)
    recs, rd = G.clean_rounds(recs)
    links = links or G.detect_links(recs)
    amp, raw, rssi, ok, tt = G.per_round_arrays(recs, rd, links)
    taps, other = G.read_events(path[:-4] + "_events.csv")
    lab, cell, x, y = G.labels_for(kind, tt, taps, other)
    bands = G.bands(amp)                                          # (n, L, NB)
    seq = np.concatenate([bands, rssi[..., None]], -1).astype(np.float32)   # (n, L, NB+1)
    S, out = [], {k: [] for k in ("label", "cell", "x", "y", "t")}
    for s in range(0, len(tt) - G.WIN + 1, G.STEP):
        sl = slice(s, s + G.WIN)
        if not ok[sl].all():
            continue
        lw = lab[sl]
        if (lw < 0).any() or (lw != lw[0]).any():
            continue
        c = s + G.WIN // 2
        if lw[0] == 1 and (cell[sl] != cell[c]).any():
            continue
        S.append(seq[sl])
        for k, v in (("label", lw[0]), ("cell", cell[c]), ("x", x[c]), ("y", y[c]), ("t", tt[c])):
            out[k].append(v)
    return np.array(S, np.float32), {k: np.array(v) for k, v in out.items()}, links


def build(folder, out):
    files = sorted(f for f in os.listdir(folder) if f.endswith(".bin"))
    Ss, meta, links = [], {}, None
    for f in files:
        name = f[:-4]
        kind, sess = name[:-1].rstrip("_"), int(name[-1])
        S, m, lk = sequences_from(os.path.join(folder, f), kind, links)
        links = links or lk
        print(f"{f:14s} {len(S):5d} windows")
        Ss.append(S)
        m["session"] = np.full(len(S), sess, np.int8)
        m["kind"] = np.full(len(S), kind)
        for k, v in m.items():
            meta.setdefault(k, []).append(v)
    meta = {k: np.concatenate(v) for k, v in meta.items()}
    np.savez_compressed(out, X=np.concatenate(Ss), links=np.array(links), cells=np.array(G.CELLS), **meta)
    print("saved", out, np.concatenate(Ss).shape)


def relative_to_empty(X, lab, sess):
    """Two views per value: STATIC = minus the session's empty-room mean (where things are),
    DYNAMIC = minus the window's own mean (how things change inside the second)."""
    st = X.copy()
    dyn = X - X.mean(1, keepdims=True)
    for se in np.unique(sess):
        m = sess == se
        e = m & (lab == 0)
        st[m] -= X[e].mean((0, 1))                            # (L, NB+1)
        noise = np.median(X[e].std(1), 0) + 1e-3              # empty-room flicker per link/band
        dyn[m] /= noise                                       # change in units of "empty-room noise"
    return np.concatenate([st, dyn], -1)


# --------------------------------------------------------------------------- model
def make_model(L, Fdim):
    import torch
    import torch.nn as nn

    half = Fdim // 2                                          # first half static, second half dynamic

    def branch(cin):
        return nn.Sequential(
            nn.Conv1d(cin, 96, 5, padding=2), nn.BatchNorm1d(96), nn.ReLU(), nn.Dropout(0.2),
            nn.Conv1d(96, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2))

    class CNNLSTM(nn.Module):
        """Two branches. The MOTION branch sees only how the signals change inside the second
        (so the motion answer cannot lean on session-specific static levels, which made a single
        branch overfit); the POSITION branch sees both the static shape and the change. Presence
        uses both, since a still person shows up only in the static shape."""

        def __init__(self):
            super().__init__()
            self.cnn_d, self.cnn_p = branch(L * half), branch(L * Fdim)
            self.lstm_d = nn.LSTM(64, 64, batch_first=True)
            self.lstm_p = nn.LSTM(64, 64, batch_first=True)
            self.drop = nn.Dropout(0.3)
            self.present = nn.Linear(256, 2)
            self.moving = nn.Linear(128, 2)
            self.where = nn.Linear(128, 9)

        def run(self, cnn, lstm, x):
            b, t = x.shape[:2]
            h = cnn(x.reshape(b, t, -1).transpose(1, 2)).transpose(1, 2)
            o, (hn, _) = lstm(h)
            return self.drop(torch.cat([hn[-1], o.mean(1)], 1))

        def forward(self, x):                                  # x: (B, T, L, F)
            zd = self.run(self.cnn_d, self.lstm_d, x[..., half:])
            zp = self.run(self.cnn_p, self.lstm_p, x)
            return self.present(torch.cat([zd, zp], 1)), self.moving(zd), self.where(zp)

    return CNNLSTM()


def fit(X, lab, cell, epochs=25, seed=0, verbose=False):
    import torch
    import torch.nn.functional as Fn
    torch.manual_seed(seed)
    np.random.seed(seed)
    mu = X.reshape(-1, X.shape[2], X.shape[3]).mean(0)
    sd = X.reshape(-1, X.shape[2], X.shape[3]).std(0) + 1e-3
    Xn = torch.tensor((X - mu) / sd, dtype=torch.float32)
    pres = torch.tensor((lab > 0).astype(np.int64))
    mov = torch.tensor((lab == 2).astype(np.int64))
    cel = torch.tensor(np.where(lab > 0, cell, -1).astype(np.int64))
    w_pres = torch.tensor(len(lab) / (2 * np.bincount((lab > 0).astype(int), minlength=2).clip(1)), dtype=torch.float32)
    pl = lab[lab > 0]
    w_mov = torch.tensor(len(pl) / (2 * np.bincount((pl == 2).astype(int), minlength=2).clip(1)), dtype=torch.float32)
    cc = cell[(lab > 0) & (cell >= 0)]
    w_cel = torch.tensor(len(cc) / (9 * np.bincount(cc, minlength=9).clip(1)), dtype=torch.float32)
    t0 = time.time()
    model = make_model(X.shape[2], X.shape[3])
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=epochs * ((len(lab) + 127) // 128))
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(lab))
        tot = 0.0
        for i in range(0, len(lab), 128):
            idx = perm[i:i + 128]
            xb = Xn[idx]
            xb = xb * (1 + 0.05 * torch.randn(xb.shape[0], 1, xb.shape[2], 1)) + 0.05 * torch.randn_like(xb)
            a, b_, c = model(xb)
            loss = Fn.cross_entropy(a, pres[idx], weight=w_pres)
            m = mov[idx][pres[idx] == 1]
            if len(m):
                loss = loss + Fn.cross_entropy(b_[pres[idx] == 1], m, weight=w_mov)
            ci = cel[idx]
            if (ci >= 0).any():
                loss = loss + Fn.cross_entropy(c[ci >= 0], ci[ci >= 0], weight=w_cel)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(idx)
        if verbose:
            print(f"  epoch {ep + 1:2d}/{epochs}  loss {tot / len(lab):.3f}  ({time.time() - t0:.0f} s)", flush=True)
    model.eval()
    return model, mu, sd


def predict(model, mu, sd, X):
    import torch
    with torch.no_grad():
        outs = [model(torch.tensor((X[i:i + 512] - mu) / sd, dtype=torch.float32)) for i in range(0, len(X), 512)]
    p = [torch.cat([o[k] for o in outs]).softmax(1).numpy() for k in range(3)]
    return p[0][:, 1], p[1][:, 1], p[2]


def test(path):
    from sklearn.metrics import balanced_accuracy_score
    z = np.load(path)
    lab, sess, cell, X, Y = z["label"], z["session"], z["cell"], z["x"], z["y"]
    Xr = relative_to_empty(z["X"], lab, sess)
    cxy = np.array([G.cell_xy(c) for c in G.CELLS])
    print(f"{len(lab)} windows, input {Xr.shape[1:]} (time, links, bands+RSSI)")
    for te in np.unique(sess):                             # leave one session out
        tr = "+".join(str(v) for v in np.unique(sess) if v != te)
        a, b = sess != te, sess == te
        print(f"training on session {tr}, then testing on session {te} (25 epochs; a few minutes on a laptop CPU)", flush=True)
        model, mu, sd = fit(Xr[a], lab[a], cell[a], verbose=True)
        pp, pm, pc = predict(model, mu, sd, Xr[b])
        lb, cb = lab[b], cell[b]
        pres = balanced_accuracy_score(lb > 0, pp > 0.5)
        sel = lb > 0
        mov = balanced_accuracy_score(lb[sel] == 2, pm[sel] > 0.5)
        sel_still = lb == 1
        cs = balanced_accuracy_score(cb[sel_still], pc[sel_still].argmax(1))
        sel_w = lb == 2
        cw = balanced_accuracy_score(cb[sel_w & (cb >= 0)], pc[sel_w & (cb >= 0)].argmax(1))
        w2 = pc[sel_w] ** 2
        est = (w2 / w2.sum(1, keepdims=True)) @ cxy
        err = np.median(np.hypot(est[:, 0] - X[b][sel_w], est[:, 1] - Y[b][sel_w]))
        base = np.median(np.hypot(X[b][sel_w] - 1.5, Y[b][sel_w] - 1.35))
        print(f"train {tr} -> test {te}: present {100*pres:.0f}%  moving {100*mov:.0f}%  "
              f"cell (still) {100*cs:.0f}%  cell (moving) {100*cw:.0f}%  "
              f"walking position error {err:.2f} m (centre guess {base:.2f} m)", flush=True)


def train(path, out):
    import torch
    z = np.load(path)
    lab, sess, cell = z["label"], z["session"], z["cell"]
    Xr = relative_to_empty(z["X"], lab, sess)
    model, mu, sd = fit(Xr, lab, cell, verbose=True)
    torch.save(dict(state=model.state_dict(), mu=mu, sd=sd, shape=Xr.shape[1:],
                    links=[tuple(int(v) for v in l) for l in z["links"]], cells=list(G.CELLS)), out)
    print("saved", out)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "build":
        build(sys.argv[2], sys.argv[3])
    elif cmd == "test":
        test(sys.argv[2])
    elif cmd == "train":
        train(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
