"""Training of the learned set verifiers.

Each epoch draws fresh attacks from the benign training reports:
half of the reports stay benign, the other half become A0 offsets
(log-uniform 30 m - 20 km) or A1/A2 spoofers. Spoofed reports that keep
fewer than two receivers are dropped (no timing evidence is left).
"""
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from attacks import offset_attack, spoofer_attack
from features import Batch
from model import build, featurize


def concat(batches):
    f = {}
    for k in ("row_id", "claim", "alt_m", "aircraft", "t_server", "rx_xyz", "sensor", "tau", "sigma", "rssi", "mask"):
        f[k] = np.concatenate([getattr(b, k) for b in batches])
    return Batch(**f, meta={})


def _compact(b):
    """Move valid receivers to the front after masking (spoofer LOS)."""
    order = np.argsort(~b.mask, axis=1, kind="stable")
    take = lambda a: np.take_along_axis(a, order if a.ndim == 2 else order[..., None], axis=1)
    out = b.copy()
    for k in ("rx_xyz", "sensor", "tau", "sigma", "rssi", "mask"):
        setattr(out, k, take(getattr(b, k)))
    return out


def make_mixture(benign, rng, offsets=(30.0, 20_000.0), p_offset=0.7, min_rx=2):
    M = len(benign)
    perm = rng.permutation(M)
    half = M // 2
    ben = benign.subset(perm[:half])
    att_src = benign.subset(perm[half:])
    n_off = int(p_offset * len(att_src))
    d = np.exp(rng.uniform(np.log(offsets[0]), np.log(offsets[1]), n_off))
    a0 = offset_attack(att_src.subset(np.arange(n_off)), d, int(rng.integers(1 << 31)))
    rest = att_src.subset(np.arange(n_off, len(att_src)))
    k = len(rest) // 2
    a1 = spoofer_attack(rest.subset(np.arange(k)), int(rng.integers(1 << 31)), alt_range=(10.0, 10.0))
    a2 = spoofer_attack(rest.subset(np.arange(k, len(rest))), int(rng.integers(1 << 31)), alt_range=(1000.0, 3000.0))
    sp = _compact(concat([a1, a2]))
    sp = sp.subset(np.where(sp.n >= min_rx)[0])
    data = concat([ben, a0, sp])
    y = np.concatenate([np.zeros(len(ben)), np.ones(len(a0) + len(sp))]).astype(np.float32)
    return data, y


def to_tensors(b, device, use_rssi=False):
    x, g, m = featurize(b, use_rssi)
    return torch.from_numpy(x).to(device), torch.from_numpy(g).to(device), torch.from_numpy(m).to(device)


@torch.no_grad()
def predict(model, b, device, bs=8192, use_rssi=False):
    model.eval()
    out = []
    for i in range(0, len(b), bs):
        sub = b.subset(np.arange(i, min(i + bs, len(b))))
        x, g, m = to_tensors(sub, device, use_rssi)
        out.append(model(x, g, m).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def fit(train_benign, val_benign, name="set_transformer", epochs=8, bs=1024, lr=2e-3, seed=0,
        device=None, use_rssi=False, log=print, patience=3):
    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    vrng = np.random.default_rng(10_000 + seed)
    val_data, val_y = make_mixture(val_benign, vrng)
    x0, g0, _ = featurize(val_data.subset(np.arange(2)), use_rssi)
    model = build(name, x0.shape[-1], g0.shape[-1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best, best_state, bad = -1.0, None, 0
    hist = []
    for ep in range(epochs):
        t0 = time.time()
        data, y = make_mixture(train_benign, rng)
        order = rng.permutation(len(data))
        model.train()
        tot = 0.0
        sched_lr = lr * 0.5 * (1 + np.cos(np.pi * ep / epochs))
        for gp in opt.param_groups:
            gp["lr"] = sched_lr
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            x, g, m = to_tensors(data.subset(idx), device, use_rssi)
            yt = torch.from_numpy(y[idx]).to(device)
            loss = F.binary_cross_entropy_with_logits(model(x, g, m), yt)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(idx)
        s = predict(model, val_data, device, use_rssi=use_rssi)
        ap, auc = average_precision_score(val_y, s), roc_auc_score(val_y, s)
        hist.append({"epoch": ep, "train_loss": tot / len(order), "val_auprc": ap, "val_auroc": auc,
                     "seconds": time.time() - t0})
        log(f"ep {ep} loss {tot / len(order):.4f} val AUPRC {ap:.4f} AUROC {auc:.4f} ({time.time() - t0:.0f}s)")
        if ap > best:
            best, bad = ap, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, hist
