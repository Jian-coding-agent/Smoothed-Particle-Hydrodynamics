#!/usr/bin/env python3
"""Train a small 3-D Fourier neural operator on the coarse-grained frames.

This is the "does 16 GB do it" experiment, not a research model: it learns the
one-step map

    (alpha, p, vx, vy, vz, geometry)[t]  ->  (alpha, p, vx, vy, vz)[t + dt]

on the output of `tools/sph2grid.py`, and reports the validation relative L2
next to the persistence baseline (predict "nothing changes"), plus the peak
VRAM it actually needed.

    python tools\\fno_demo.py --data _local\\sp2g\\dam36 --iters 300
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------
class SpectralConv3d(nn.Module):
    """Low-mode complex multiplication in Fourier space (real FFT in all 3 dims)."""

    def __init__(self, cin, cout, modes):
        super().__init__()
        self.modes = modes
        scale = 1.0 / (cin * cout)
        self.w = nn.Parameter(scale * torch.rand(cin, cout, *modes, 2))

    def forward(self, x):
        # FFT has no bf16 kernel: do the transform in fp32, return in the input dtype
        B, C, *sp = x.shape
        in_dtype = x.dtype
        xf = torch.fft.rfftn(x.float(), dim=(-3, -2, -1))
        out = torch.zeros(B, self.w.shape[1], xf.shape[-3], xf.shape[-2],
                          xf.shape[-1], dtype=xf.dtype, device=x.device)
        m1, m2, m3 = self.modes
        w = torch.view_as_complex(self.w.contiguous())
        out[:, :, :m1, :m2, :m3] = torch.einsum(
            "bixyz,ioxyz->boxyz", xf[:, :, :m1, :m2, :m3], w)
        return torch.fft.irfftn(out, s=sp, dim=(-3, -2, -1)).to(in_dtype)


class FNO3d(nn.Module):
    def __init__(self, cin, cout, width, modes, nlayers=4):
        super().__init__()
        self.p = nn.Conv3d(cin, width, 1)
        self.spec = nn.ModuleList(SpectralConv3d(width, width, modes) for _ in range(nlayers))
        self.w = nn.ModuleList(nn.Conv3d(width, width, 1) for _ in range(nlayers))
        self.q1 = nn.Conv3d(width, 4 * width, 1)
        self.q2 = nn.Conv3d(4 * width, cout, 1)

    def forward(self, x):
        x = self.p(x)
        for s, w in zip(self.spec, self.w):
            x = F.gelu(s(x) + w(x))
        return self.q2(F.gelu(self.q1(x)))


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def load(data, sub_y=1, pclip=30000.0, vclip=6.0):
    """Frames with the numerical spikes clipped.

    The SPH run has a handful of cells at 1e6-1e7 Pa (fluid crushed against the
    elastic plates) and single particles at 20 m/s.  A squared-error surrogate
    would spend all its capacity on them, so they are clipped and reported.
    """
    meta = json.load(open(os.path.join(data, "meta.json"), encoding="utf-8"))
    f = np.ascontiguousarray(np.load(os.path.join(data, "fields.npy"), mmap_mode="r")[
        :, :, :, ::sub_y, :])
    static = np.ascontiguousarray(np.load(os.path.join(data, "static.npy"))[:, :, ::sub_y, :])
    nclip_p = int((np.abs(f[:, 1]) > pclip).sum())
    nclip_v = int((np.abs(f[:, 2:5]) > vclip).sum())
    f[:, 1] = np.clip(f[:, 1], 0.0, pclip)
    f[:, 2:5] = np.clip(f[:, 2:5], -vclip, vclip)
    print(f"[fno] clipped {nclip_p} pressure and {nclip_v} velocity values "
          f"({100 * (nclip_p + nclip_v) / f[:, :5].size:.2e}% of all)")
    return meta, f, static


def channel_stats(f, ntr):
    a = f[:ntr]
    mean = a.mean(axis=(0, 2, 3, 4), dtype=np.float64).astype(np.float32)
    std = a.std(axis=(0, 2, 3, 4), dtype=np.float64).astype(np.float32)
    return mean, np.maximum(std, 1e-6)


# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--modes", default="16,16,4")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--sub-y", type=int, default=2, help="use every n-th y cell")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--val-every", type=int, default=50)
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot", help="write a pred/truth PNG for the first val sample")
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        raise SystemExit("no CUDA device")
    print(f"[fno] {torch.cuda.get_device_name(0)}  "
          f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB  "
          f"torch {torch.__version__}")

    meta, f, static = load(args.data, args.sub_y)
    T = f.shape[0]
    dt = (meta["times"][1] - meta["times"][0]) if T > 1 else meta["dt_solver"]
    ntr = int(T * (1.0 - args.val_frac))
    mean, std = channel_stats(f, ntr)
    print(f"[fno] {T} frames, grid {f.shape[4]}x{f.shape[3]}x{f.shape[2]} "
          f"(nx x ny x nz), dt={dt:g} s, train pairs {ntr - 1}, "
          f"val pairs {T - ntr}")
    print("[fno] per-channel mean/std:", np.round(mean, 4).tolist(),
          np.round(std, 4).tolist())

    geo = torch.from_numpy(static).float().to(dev)          # (2,nz,ny,nx)

    def sample(i):
        """(input, target) tensors in (C, nx, ny, nz) order, normalised."""
        x = np.ascontiguousarray(f[i].astype(np.float32))    # (5,nz,ny,nx)
        y = np.ascontiguousarray(f[i + 1].astype(np.float32))
        x = torch.from_numpy(x).to(dev).sub_(torch.from_numpy(mean).to(dev)[:, None, None, None])
        x = x.div_(torch.from_numpy(std).to(dev)[:, None, None, None])
        y = torch.from_numpy(y).to(dev).sub_(torch.from_numpy(mean).to(dev)[:, None, None, None])
        y = y.div_(torch.from_numpy(std).to(dev)[:, None, None, None])
        x = torch.cat([x, geo], 0).permute(0, 3, 2, 1)       # (7,nx,ny,nz)
        return x.contiguous(), y.permute(0, 3, 2, 1).contiguous()

    modes = tuple(int(v) for v in args.modes.split(","))
    net = FNO3d(5 + 2, 5, args.width, modes, args.layers).to(dev)
    nparam = sum(p.numel() for p in net.parameters())
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters, eta_min=1e-5)

    def batch_at(idxs):
        xs, ys = zip(*(sample(i) for i in idxs))
        return torch.stack(xs), torch.stack(ys)

    @torch.no_grad()
    def evaluate(idxs):
        net.eval()
        err = np.zeros(5)
        base = np.zeros(5)
        for k in range(0, len(idxs), args.batch):
            ids = idxs[k:k + args.batch]
            x, y = batch_at(ids)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(args.amp)):
                p = net(x)
            p = p.float()
            e = (p - y) ** 2
            err += e.sum(dim=(0, 2, 3, 4)).cpu().numpy()
            # persistence: input fields are the same 5 channels, normalised
            d = (x[:, :5] - y) ** 2
            base += d.sum(dim=(0, 2, 3, 4)).cpu().numpy()
        net.train()
        return err, base

    tr_idx = list(range(0, ntr - 1))
    va_idx = list(range(ntr - 1, T - 1))
    # normalise the error back to physical units and divide by ||target||^2
    var = (std.astype(np.float64)) ** 2
    num = np.zeros(5)
    for i in va_idx:
        num += (f[i + 1] ** 2).sum(axis=(1, 2, 3), dtype=np.float64)

    print(f"[fno] params {nparam/1e6:.2f} M, batch {args.batch}, width {args.width}, "
          f"modes {modes}, amp={bool(args.amp)}")
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    for it in range(args.iters):
        idxs = np.random.choice(tr_idx, size=args.batch, replace=False)
        x, y = batch_at(idxs)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(args.amp)):
            p = net(x).float()
            loss = ((p - y) ** 2).sum() / ((y ** 2).sum() + 1e-12)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % 10 == 0 or it == args.iters - 1:
            peak = torch.cuda.max_memory_allocated() / 2**30
            print(f"[fno] it {it:4d}  loss {loss.item():.4f}  "
                  f"{time.time() - t0:.0f} s  peak {peak:.2f} GiB")

    err, base = evaluate(va_idx)
    rel = np.sqrt(err * var / np.maximum(num, 1e-12))
    rel0 = np.sqrt(base * var / np.maximum(num, 1e-12))
    print("[fno] validation relative L2 (lower is better)")
    print(f"      {'channel':6s} {'FNO':>8s} {'persistence':>12s}")
    for k, name in enumerate(meta["channels"]):
        print(f"      {name:6s} {rel[k]:8.4f} {rel0[k]:12.4f}")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        i = va_idx[0]
        x, y = batch_at([i])
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16,
                                             enabled=bool(args.amp)):
            p = net(x).float()
        s = torch.from_numpy(std).to(dev)[:, None, None, None]
        yt = (y[0] * s).cpu().numpy()
        yp = (p[0] * s).cpu().numpy()
        jy = yt.shape[2] // 2
        nx, nz = yt.shape[1], yt.shape[3]
        dx = meta["dx"]
        ext = (0.0, nx * dx, 0.0, nz * dx)
        fig, ax = plt.subplots(2, 2, figsize=(12, 5.4), constrained_layout=True)
        for r, (k, name) in enumerate([(0, "alpha"), (1, "p [Pa]")]):
            vmin, vmax = yt[k].min(), np.percentile(yt[k], 99.5)
            for c, (img, tag) in enumerate([(yt[k, :, jy, :], "truth"),
                                            (yp[k, :, jy, :], "FNO")]):
                ax[r, c].imshow(img.T, origin="lower", extent=ext, aspect="auto",
                                cmap="Blues" if k == 0 else "inferno", vmin=vmin, vmax=vmax)
                ax[r, c].set_title(f"{tag} {name}  t={(i+1)*dt:.2f}s")
                ax[r, c].set_xlabel("x [m]")
                ax[r, c].set_ylabel("z [m]")
        fig.suptitle(f"one-step prediction, val sample {i}")
        fig.savefig(args.plot, dpi=110)
        print(f"[fno] {args.plot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
