"""Radar storm nowcasting practical: ConvLSTM ensemble vs persistence and optical flow.

Setup:
    pip install torch pysteps h5py netCDF4 pyproj opencv-python-headless pillow scipy matplotlib
    git clone --depth 1 https://github.com/pySTEPS/pysteps-data.git
Run:
    python nowcast_practical.py pysteps-data
    python plot_results.py

This is a small proof of concept (a few storm events, European radars).
"""
import glob, json, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from pysteps import io, motion, extrapolation
from scipy.ndimage import zoom
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = sys.argv[1] if len(sys.argv) > 1 else "pysteps-data"
T_IN, T_OUT, SIZE = 6, 12, 64          # 30 min in, 60 min out, 5-min steps
THRESH = [1.0, 5.0]                    # rain-rate thresholds, mm/h
SEEDS, EPOCHS, BATCH = [0, 1, 2], 10, 8
torch.set_num_threads(2)


# ---------- data ----------
def load_event(kind, folder):
    """Return rain rate (T, H, W) in mm/h on a grid of about 2 km."""
    pattern = {"fmi": "*.pgm.gz", "mch": "*.gif", "knmi": "*.h5"}[kind]
    files = sorted(glob.glob(f"{ROOT}/radar/{folder}/{pattern}"))
    assert files, f"no files in {folder}"
    frames = []
    for f in files:
        if kind == "fmi":                       # reflectivity (dBZ), 1 km
            dbz, _, _ = io.import_fmi_pgm(f, gzipped=True)
            r = np.where(dbz > 8, (10 ** (dbz / 10) / 223) ** (1 / 1.53), 0.0)  # Z-R
        elif kind == "mch":                     # rain rate, 1 km
            r, _, _ = io.import_mch_gif(f, product="AQC", unit="mm", accutime=5)
            r = r * 12                          # mm per 5 min -> mm/h
        else:                                   # KNMI 5-min accumulation, 1 km
            r, _, meta = io.import_knmi_hdf5(f, accutime=5)
            if meta["unit"] == "mm":
                r = r * 12
        r = np.nan_to_num(np.asarray(r, dtype=np.float32), nan=0.0)
        frames.append(zoom(np.clip(r, 0, 128), 0.5, order=1))
    return np.stack(frames)


def to_net(r):   return np.log1p(r) / np.log1p(128.0)
def from_net(x): return np.expm1(np.clip(x, 0, 1) * np.log1p(128.0))


def windows(event, stride_t, stride_xy, min_wet):
    """Cut (start, y, x) samples whose input frames contain enough rain."""
    T, H, W = event.shape
    out = []
    for t in range(0, T - T_IN - T_OUT + 1, stride_t):
        for y in range(0, H - SIZE + 1, stride_xy):
            for x in range(0, W - SIZE + 1, stride_xy):
                if (event[t:t + T_IN, y:y + SIZE, x:x + SIZE] > 1).mean() >= min_wet:
                    out.append((t, y, x))
    return out


def crop(event, s, length=T_IN + T_OUT):
    t, y, x = s
    return event[t:t + length, y:y + SIZE, x:x + SIZE]


# ---------- model ----------
class ConvLSTMCell(nn.Module):
    def __init__(self, cin, ch):
        super().__init__()
        self.ch = ch
        self.conv = nn.Conv2d(cin + ch, 4 * ch, 5, padding=2)

    def forward(self, x, state):
        h, c = state
        i, f, o, g = self.conv(torch.cat([x, h], 1)).chunk(4, 1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, c


class Nowcaster(nn.Module):
    """Encoder-forecaster ConvLSTM at half resolution, predicting frame increments."""
    def __init__(self, ch=32):
        super().__init__()
        self.down = nn.Conv2d(1, 16, 3, stride=2, padding=1)
        self.cell = ConvLSTMCell(16, ch)
        self.up = nn.ConvTranspose2d(ch, 1, 4, stride=2, padding=1)
        nn.init.zeros_(self.up.weight); nn.init.zeros_(self.up.bias)  # start at persistence

    def forward(self, x):                      # x: (B, T_IN, H, W)
        B, _, H, W = x.shape
        h = x.new_zeros(B, self.cell.ch, H // 2, W // 2); c = h.clone()
        for t in range(T_IN):
            h, c = self.cell(F.relu(self.down(x[:, t:t + 1])), (h, c))
        frame, outs = x[:, -1:], []
        for _ in range(T_OUT):
            frame = frame + self.up(h)
            outs.append(frame)
            h, c = self.cell(F.relu(self.down(frame)), (h, c))
        return torch.cat(outs, 1)


def loss_fn(pred, y):
    w = 1 + 20 * y                             # more weight on heavy rain
    return (w * ((pred - y) ** 2 + 0.1 * (pred - y).abs())).mean()


def train(seed, tr, va, log):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = Nowcaster(); opt = torch.optim.Adam(model.parameters(), 1e-3)
    best, best_state = 1e9, None
    for ep in range(EPOCHS):
        model.train(); order = rng.permutation(len(tr)); tl = 0
        for i in range(0, len(order), BATCH):
            b = torch.from_numpy(tr[order[i:i + BATCH]])
            if rng.random() < .5: b = b.flip(-1)
            if rng.random() < .5: b = b.flip(-2)
            b = torch.rot90(b, int(rng.integers(4)), (-2, -1))
            opt.zero_grad()
            l = loss_fn(model(b[:, :T_IN]), b[:, T_IN:])
            l.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tl += l.item() * len(b)
        model.eval()
        with torch.no_grad():
            v = torch.from_numpy(va)
            vl = loss_fn(model(v[:, :T_IN]), v[:, T_IN:]).item()
        log(f"seed {seed} epoch {ep + 1}/{EPOCHS} train {tl / len(tr):.5f} val {vl:.5f}")
        if vl < best:
            best, best_state = vl, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    torch.save(best_state, f"convlstm_seed{seed}.pt")
    return model


# ---------- baselines ----------
def optical_flow(event, samples):
    """Lucas-Kanade motion + semi-Lagrangian advection on the full domain."""
    lk, advect = motion.get_method("LK"), extrapolation.get_method("semilagrangian")
    cache, out = {}, []
    for s in samples:
        t = s[0]
        if t not in cache:
            past = event[t:t + T_IN]
            db = np.where(past > 0.1, 10 * np.log10(np.maximum(past, 0.1)), -15.0)
            V = lk(db[-3:], verbose=False)
            cache[t] = np.nan_to_num(advect(past[-1], V, T_OUT, outval=0.0), nan=0.0)
        y, x = s[1], s[2]
        out.append(cache[t][:, y:y + SIZE, x:x + SIZE])
    return np.stack(out)


# ---------- verification ----------
def scores(pred, obs, thr):
    p, o = pred >= thr, obs >= thr
    hit = (p & o).sum(); miss = (~p & o).sum(); fa = (p & ~o).sum()
    return dict(CSI=float(hit / max(hit + miss + fa, 1)),
                POD=float(hit / max(hit + miss, 1)),
                FAR=float(fa / max(hit + fa, 1)))


def main():
    t0 = time.time(); log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
    # Split by whole event, so no test frame is ever seen in training
    split = {
        "train": [("fmi", "fmi/pgm/20160928"), ("mch", "mch/20150515"), ("knmi", "KNMI/2010/08")],
        "val":   [("mch", "mch/20160711")],
        "test":  [("fmi", "fmi/pgm/20170509"), ("mch", "mch/20170131")],
    }
    ev = {k: [load_event(*e) for e in v] for k, v in split.items()}
    for k, v in ev.items():
        log(f"{k}: {[a.shape for a in v]}")

    rng = np.random.default_rng(0)
    def gather(events, stride_t, stride_xy, min_wet, cap):
        a = np.stack([crop(e, s) for e in events for s in windows(e, stride_t, stride_xy, min_wet)])
        a = a[rng.permutation(len(a))[:cap]]
        return to_net(a).astype(np.float32)
    tr = gather(ev["train"], 1, 48, 0.05, 480)
    va = gather(ev["val"], 3, 64, 0.05, 96)
    log(f"train samples {len(tr)}, val samples {len(va)}")

    models = [train(s, tr, va, log) for s in SEEDS]

    test = [(e, windows(e, 3, 64, 0.05)) for e in ev["test"]]
    obs, pers, flow, X, per_event = [], [], [], [], []
    for e, ss in test:
        a = np.stack([crop(e, s) for s in ss])
        X.append(a[:, :T_IN]); obs.append(a[:, T_IN:])
        pers.append(np.repeat(a[:, T_IN - 1:T_IN], T_OUT, 1))
        flow.append(optical_flow(e, ss)); per_event.append(len(ss))
    X, obs, pers, flow = map(np.concatenate, (X, obs, pers, flow))
    log(f"test samples per event {per_event}")

    with torch.no_grad():
        x = torch.from_numpy(to_net(X).astype(np.float32))
        members = np.stack([np.concatenate([from_net(m(x[i:i + 16]).numpy())
                                            for i in range(0, len(x), 16)]) for m in models])
    preds = {"Persistence": pers, "Optical flow (pysteps)": flow, "ConvLSTM (3-member mean)": members.mean(0)}

    res = {"n_train": len(tr), "n_test": len(obs), "per_event": per_event, "methods": {}}
    for name, p in preds.items():
        r = {}
        for lead, idx in (("15", 2), ("30", 5), ("60", 11)):
            r[lead] = {"MAE": float(np.abs(p[:, idx] - obs[:, idx]).mean()),
                       **{str(th): scores(p[:, idx], obs[:, idx], th) for th in THRESH}}
        res["methods"][name] = r
    # uncertainty: exceedance probability = fraction of members above threshold
    res["brier"] = {}
    for lead, idx in (("15", 2), ("30", 5), ("60", 11)):
        o = (obs[:, idx] >= 1.0).astype(float)
        prob = (members[:, :, idx] >= 1.0).mean(0)
        res["brier"][lead] = {
            "ensemble": float(((prob - o) ** 2).mean()),
            "optical_flow": float((((flow[:, idx] >= 1.0) - o) ** 2).mean()),
            "persistence": float((((pers[:, idx] >= 1.0) - o) ** 2).mean())}
    json.dump(res, open("results.json", "w"), indent=2)
    log(json.dumps(res))

    # figure: the wettest test case
    k = int(np.argmax((obs[:, 5] >= 1).mean((1, 2))))
    cols = [("15 min", 2), ("30 min", 5), ("60 min", 11)]
    rows = [("Observed", obs[k])] + [(n, p[k]) for n, p in preds.items()]
    fig, ax = plt.subplots(len(rows) + 1, 3, figsize=(7.5, 12))
    norm = matplotlib.colors.LogNorm(0.1, 50)
    for r, (name, arr) in enumerate(rows):
        for c, (lab, idx) in enumerate(cols):
            im = ax[r, c].imshow(np.ma.masked_less(arr[idx], 0.1), norm=norm, cmap="turbo")
            ax[r, c].set_title(f"{name}\n+{lab}", fontsize=8)
    for c, (lab, idx) in enumerate(cols):
        pm = ax[-1, c].imshow((members[:, k, idx] >= 1).mean(0), vmin=0, vmax=1, cmap="magma")
        ax[-1, c].set_title(f"P(rain >= 1 mm/h)\n+{lab}", fontsize=8)
    for a in ax.flat: a.set_xticks([]); a.set_yticks([])
    fig.colorbar(im, ax=ax[:-1], shrink=.5, label="mm/h")
    fig.colorbar(pm, ax=ax[-1], shrink=.8, label="probability")
    fig.savefig("forecast_example.png", dpi=150, bbox_inches="tight")
    log("done")


if __name__ == "__main__":
    main()
