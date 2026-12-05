#!/usr/bin/env python3
"""Write one ParaView point cloud (`.vtp`) from a solver result frame.

The solvers write `result<N>.sphbin` with four values per particle (`x y z ppp`).
That is enough for a pressure plot, but not for the coupled view the case needs:
the fluid has to be coloured by **velocity** and the elastic body by **stress**,
in one coordinate system and one file -- the standard `type`-field layout:

    x y z  pid  type  vx vy vz  stress

This tool produces exactly that: a single `PolyData` with

    * `type`     uint8   0 = fluid, 1 = elastic solid, 2 = rigid wall
    * `velocity` float32 (vx, vy, vz)
    * `speed`    float32 |v|
    * `pressure` float32 the fluid pressure (0 on solid/wall particles)
    * `stress`   float32 the solid stress scalar (NaN on fluid/wall)
    * `vm`       float32 von Mises stress of the solid (NaN elsewhere)
    * `disp`     float32 |x - X0|, the displacement from the reference state

Two sources are supported for the fields a result frame does not carry:

`--dump DIR`   the exact solver state.  `SPH_DUMPSTEP=1 SPH_DUMP_AT=<step>`
               makes the CUDA solver write `gpu_x*.bin`, `gpu_vx*.bin`,
               `gpu_F*.bin` (deformation gradient) and `gpu_Pia*.bin` (first
               Piola stress) for that step.  With F and P the Cauchy stress is
               exact, so `stress` is the **largest principal stress** of
               sigma = P F^T / det F and `vm` is the von Mises equivalent.

`--frame-next` the next result frame.  No dump, so the velocity is a central
               difference of positions and `stress` is the trace of the stored
               first Piola stress divided by three (a mean-normal-stress proxy).
               The file's `stress_is_max_principal` field says which one it is.

Examples:

    :: exact state (dump written at step 75000, frame result1 at the same step)
    python tools\\sph2vtp.py --deck input_1203k.sphbin --dump run --frame run\\result1.sphbin ^
                             --out view\\t0750.vtp

    :: existing frames only (velocity from the next frame)
    python tools\\sph2vtp.py --deck input_1203k.sphbin --frame run\\result140.sphbin ^
                             --frame-next run\\result141.sphbin --out view\\t0700.vtp
"""
from __future__ import annotations

import argparse
import os
import struct
import sys

import numpy as np

HDR = struct.Struct("<8sIIIIIIII dd 6d 24x")
assert HDR.size == 128

MAGIC = b"SPHBIN\0\0"


# ---------------------------------------------------------------------------
# containers
# ---------------------------------------------------------------------------
def read_sphbin(path):
    with open(path, "rb") as f:
        head = f.read(128)
        (magic, version, hsize, num, ntotal, solnum, nfields, step, flags,
         hsml, dt, *rest) = HDR.unpack(head)
        if magic != MAGIC:
            raise SystemExit(f"{path}: not an .sphbin file")
        dtype = np.dtype("<f4") if (flags & 4) else np.dtype("<f8")
        data = np.fromfile(f, dtype=dtype)
    want = num * nfields
    if data.size != want:
        raise SystemExit(f"{path}: {data.size} values, expected {want}")
    return dict(num=num, ntotal=ntotal, solnum=solnum, nfields=nfields, step=step,
                flags=flags, hsml=hsml, dt=dt, a=data.reshape(num, nfields))


def read_deck(path):
    """Deck: the 14-column text deck or its .sphbin conversion."""
    if open(path, "rb").read(8) == MAGIC:
        d = read_sphbin(path)
        if d["nfields"] != 14:
            raise SystemExit(f"{path}: expected a 14-field deck, got {d['nfields']}")
        a = d["a"]
    else:
        a = np.loadtxt(path, dtype=np.float64, ndmin=2)
        if a.shape[1] != 14:
            raise SystemExit(f"{path}: expected 14 columns, got {a.shape[1]}")
        lines = a.shape[0]
        d = dict(num=lines, ntotal=int((a[:, 9] > 0).sum()),
                 solnum=int((a[:, 9] < -10).sum()), step=0, hsml=float("nan"),
                 dt=float("nan"), nfields=14)
    itype = a[:, 9]
    cls = np.where(itype > 0, 0, np.where(itype < -10, 1, 2)).astype(np.uint8)
    d.update(a=a, itype=itype, cls=cls, X0=a[:, 10:13].astype(np.float64),
             rho0=a[:, 13].astype(np.float64), mass=a[:, 8].astype(np.float64))
    return d


def read_dump(dirpath, num):
    """The `SPH_DUMPSTEP` arrays; every file is `num` float64 values."""
    def one(name):
        p = os.path.join(dirpath, f"gpu_{name}.bin")
        if not os.path.exists(p):
            raise SystemExit(f"{p}: missing (was SPH_DUMPSTEP/SPH_DUMP_AT set for this step?)")
        a = np.fromfile(p, dtype="<f8")
        if a.size != num:
            raise SystemExit(f"{p}: {a.size} values, expected {num}")
        return a

    out = {
        "x": np.stack([one(f"x{i}") for i in range(3)], axis=1),
        "v": np.stack([one(f"vx{i}") for i in range(3)], axis=1),
        "F": np.stack([one(f"F{i}{j}") for i in range(1, 4) for j in range(1, 4)], axis=1),
        "P": np.stack([one(f"Pia{i}{j}") for i in range(1, 4) for j in range(1, 4)], axis=1),
    }
    return out


# ---------------------------------------------------------------------------
# solid mechanics
# ---------------------------------------------------------------------------
def cauchy_from_piola(P, F, lowp=False):
    """sigma = P F^T / J, J = det F.  P and F are (n, 9) row-major 3x3.

    In an fp32 run the solver stores F - I (see k_constitution), so the identity
    has to be restored before the determinant means anything.
    """
    n = P.shape[0]
    Pm = P.reshape(n, 3, 3)
    Fm = F.reshape(n, 3, 3).copy()
    if lowp:
        Fm[:, 0, 0] += 1.0
        Fm[:, 1, 1] += 1.0
        Fm[:, 2, 2] += 1.0
    J = np.linalg.det(Fm)
    ok = np.isfinite(J) & (J > 1e-6)
    sig = np.full((n, 3, 3), np.nan)
    if ok.any():
        s = np.einsum("nij,nkj->nik", Pm[ok], Fm[ok]) / J[ok, None, None]
        sig[ok] = 0.5 * (s + np.transpose(s, (0, 2, 1)))   # symmetrise
    return sig, J


def principal(sig):
    """Largest / smallest principal stress and von Mises, NaN where sig is NaN."""
    n = sig.shape[0]
    ok = np.isfinite(sig[:, 0, 0])
    out = dict(max_stress=np.full(n, np.nan), min_stress=np.full(n, np.nan),
               vm=np.full(n, np.nan))
    if ok.any():
        ev = np.linalg.eigvalsh(sig[ok])
        out["max_stress"][ok] = ev[:, 2]
        out["min_stress"][ok] = ev[:, 0]
        d = ev - ev.mean(axis=1, keepdims=True)
        out["vm"][ok] = np.sqrt(1.5 * (d ** 2).sum(axis=1))
    return out


# ---------------------------------------------------------------------------
# VTP writer (raw appended data; offsets include the 8-byte block header)
# ---------------------------------------------------------------------------
def write_vtp(path, points, arrays, field_data=None, title=""):
    """arrays: list of (name, ndarray).  Rows of `points` and every array match."""
    n = points.shape[0]
    blocks = []
    for name, a in arrays:
        a = np.ascontiguousarray(a)
        blocks.append((name, a))
    conn = np.arange(n, dtype="<i8")
    offs = np.arange(1, n + 1, dtype="<i8")

    body = bytearray()
    off = {}

    def add(key, a):
        off[key] = len(body)
        raw = np.ascontiguousarray(a).tobytes()
        body.extend(struct.pack("<Q", len(raw)))
        body.extend(raw)

    for name, a in blocks:
        add(name, a)
    add("__points", np.ascontiguousarray(points, dtype="<f4"))
    add("__conn", conn)
    add("__offs", offs)

    xml = ['<?xml version="1.0"?>',
           '<VTKFile type="PolyData" version="1.0" byte_order="LittleEndian" header_type="UInt64">',
           "  <PolyData>"]
    if field_data:
        # numeric only: a String DataArray here makes vtkXMLPolyDataReader drop the
        # whole piece (verified on VTK 9.5), so the stress kind is a 0/1 flag.
        xml.append("    <FieldData>")
        for k, v in field_data.items():
            if isinstance(v, str):
                continue
            xml.append(f'      <DataArray type="Float64" Name="{k}" NumberOfTuples="1" format="ascii">{float(v)!r}</DataArray>')
        xml.append("    </FieldData>")
    xml.append(f'    <Piece NumberOfPoints="{n}" NumberOfVerts="{n}" NumberOfLines="0" '
               f'NumberOfStrips="0" NumberOfPolys="0">')
    xml.append("      <PointData>")
    for name, a in blocks:
        comps = "" if a.ndim == 1 else f' NumberOfComponents="{a.shape[1]}"'
        t = "Float32" if a.dtype.kind == "f" else ("UInt8" if a.dtype == np.uint8 else "Int64")
        vec = ' Vectors="velocity"' if name == "velocity" else (' Scalars="speed"' if name == "speed" else "")
        xml.append(f'        <DataArray type="{t}" Name="{name}"{comps}{vec} format="appended" offset="{off[name]}"/>')
    xml.append("      </PointData>")
    xml.append("      <Points>")
    xml.append(f'        <DataArray type="Float32" Name="Points" NumberOfComponents="3" '
               f'format="appended" offset="{off["__points"]}"/>')
    xml.append("      </Points>")
    xml.append("      <Verts>")
    xml.append(f'        <DataArray type="Int64" Name="connectivity" format="appended" offset="{off["__conn"]}"/>')
    xml.append(f'        <DataArray type="Int64" Name="offsets" format="appended" offset="{off["__offs"]}"/>')
    xml.append("      </Verts>")
    xml.append("    </Piece>")
    xml.append("  </PolyData>")
    xml.append('  <AppendedData encoding="raw">')
    head = ("\n".join(xml) + "\n   _").encode("utf-8")
    with open(path, "wb") as f:
        f.write(head)
        f.write(bytes(body))
        f.write(b"\n  </AppendedData>\n</VTKFile>\n")


# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Write a single ParaView point cloud with type/velocity/stress "
                    "from a solver result frame (and optionally the exact dump).")
    ap.add_argument("--deck", required=True, help="14-column deck (.sphbin or text)")
    ap.add_argument("--frame", required=True, help="result<N>.sphbin (positions, ppp)")
    ap.add_argument("--dump", help="directory with gpu_*.bin written by SPH_DUMPSTEP")
    ap.add_argument("--frame-next", help="next result frame, for a central-difference velocity")
    ap.add_argument("--out", required=True, help="output .vtp")
    ap.add_argument("--time", type=float, help="override the time written into the file")
    ap.add_argument("--fp32", action="store_true",
                    help="the dump came from an fp32 run, whose F is stored as F - I")
    args = ap.parse_args(argv)

    deck = read_deck(args.deck)
    num, ntotal, solnum = deck["num"], deck["ntotal"], deck["solnum"]
    frame = read_sphbin(args.frame)
    if frame["num"] != num:
        raise SystemExit(f"deck has {num} particles, frame has {frame['num']}")
    t = (frame["step"] * (deck["dt"] if np.isfinite(deck["dt"]) else 0.0)) if args.time is None else args.time
    cls = deck["cls"]
    is_fluid = cls == 0
    is_solid = cls == 1

    x = frame["a"][:, :3].astype(np.float64)
    ppp = frame["a"][:, 3].astype(np.float64)

    kind = None
    if args.dump:
        d = read_dump(args.dump, num)
        x = d["x"]
        vel = d["v"]
        sig, J = cauchy_from_piola(d["P"][is_solid], d["F"][is_solid], lowp=args.fp32)
        pr = principal(sig)
        stress = np.full(num, np.nan)
        vm = np.full(num, np.nan)
        stress[np.flatnonzero(is_solid)] = pr["max_stress"]
        vm[np.flatnonzero(is_solid)] = pr["vm"]
        kind = "largest principal stress of sigma = P F^T / det F (Pa)"
        # consistency: the stored trace(P) must be the sum of the dumped diagonal
        tr = d["P"][is_solid][:, [0, 4, 8]].sum(axis=1)
        ref = ppp[is_solid]
        err = np.abs(tr - ref)
        print(f"[check] trace(P) dump vs frame ppp: max |diff| = {err.max():.3g} Pa "
              f"({err.max() / max(np.abs(ref).max(), 1e-9) * 100:.3g} % of peak)")
    else:
        if args.frame_next:
            nxt = read_sphbin(args.frame_next)
            dstep = (nxt["step"] - frame["step"]) * (deck["dt"] if np.isfinite(deck["dt"]) else 0.0)
            if dstep <= 0:
                raise SystemExit("--frame-next must be a later frame")
            vel = (nxt["a"][:, :3].astype(np.float64) - x) / dstep
            print(f"[vel] central/forward difference over {dstep:g} s "
                  f"({nxt['step'] - frame['step']} steps)")
        else:
            raise SystemExit("need --dump (exact state) or --frame-next (velocity by differencing)")
        stress = np.full(num, np.nan)
        stress[np.flatnonzero(is_solid)] = ppp[is_solid] / 3.0
        vm = np.full(num, np.nan)
        kind = "trace(P)/3, mean normal first-Piola stress (Pa) -- proxy, no dump"

    speed = np.linalg.norm(vel, axis=1)
    pressure = np.where(is_fluid, ppp, 0.0)
    disp = np.linalg.norm(x - deck["X0"], axis=1)

    arrays = [
        ("type", cls),
        ("velocity", vel.astype("<f4")),
        ("speed", speed.astype("<f4")),
        ("pressure", pressure.astype("<f4")),
        ("stress", stress.astype("<f4")),
        ("vm", vm.astype("<f4")),
        ("disp", disp.astype("<f4")),
    ]
    field = {"time": float(t), "step": int(frame["step"]),
             "stress_is_max_principal": 1.0 if args.dump else 0.0}
    write_vtp(args.out, x.astype("<f4"), arrays, field)

    print(f"[vtp] {args.out}: {num} points "
          f"({int(is_fluid.sum())} fluid / {int(is_solid.sum())} solid / "
          f"{int((cls == 2).sum())} wall), t = {t:.4g} s")
    print(f"[vtp] fluid speed  max {speed[is_fluid].max():.2f} m/s  "
          f"p99 {np.percentile(speed[is_fluid], 99):.2f}")
    if is_solid.any():
        s = stress[is_solid]
        if np.isfinite(s).any():
            print(f"[vtp] solid stress max {np.nanmax(s) / 1e3:.1f} kPa  "
                  f"p99 {np.nanpercentile(s, 99) / 1e3:.1f} kPa  "
                  f"min {np.nanmin(s) / 1e3:.1f} kPa")
        else:
            print("[vtp] solid stress: all NaN -- for an fp32 run the dumped F is F - I, "
                  "pass --fp32")
    print(f"[vtp] size {os.path.getsize(args.out) / 1048576:.1f} MiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
