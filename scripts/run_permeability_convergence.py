"""Mesh convergence of the periodic Stokes permeability (Project 2b verification table).

usage: python run_permeability_convergence.py <solid fraction | layers> [n ...]      (default n: 64 128 256 512)

  <solid fraction>  square array of cylinders (faces blocked when their centre lies inside the cylinder),
                    flow along x; reference = Drummond & Tahir (1984, dilute).
  layers            flow between plates, fluid fraction 0.5; exact K = phi^3 / 12.

Writes results/permeability_convergence/conv_<case>.json: a list of {n, K, ref, s} (s = wall time in seconds).
The committed files were run in parallel on a compute server (one case per process); 512^2 takes ~10 min per case,
256^2 ~1 min (wall times are stored in the files):
    for c in 0.05 0.1 0.2 0.3 0.4 layers; do python scripts/run_permeability_convergence.py $c 64 128 256 512 & done
    for c in 0.5 0.6 0.7 0.75; do python scripts/run_permeability_convergence.py $c 64 128 256 & done
The README values are Richardson extrapolations (first order) from the two finest meshes; for 50-60 % solid the
dense-limit reference is Gebart (1992), see gebart_square() below.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from homog.stokes import cylinder_inside, drummond_tahir, face_masks, permeability, poiseuille_layers  # noqa: E402

OUT = ROOT / "results" / "permeability_convergence"


def gebart_square(solid_fraction: float) -> float:
    """Gebart (1992), flow perpendicular to a square array of cylinders, K in cell units^2."""
    r2 = solid_fraction / np.pi
    return 16 / (9 * np.pi * np.sqrt(2)) * (np.sqrt((np.pi / 4) / solid_fraction) - 1) ** 2.5 * r2


def run(case: str, n: int) -> dict:
    t0 = time.time()
    if case == "layers":
        j = np.arange(n * n) // n
        solid = ((j + 0.5) / n < 0.5).astype(float)
        K = permeability(solid, faces=face_masks(n, lambda x, y: y < 0.5))[0, 0]
        ref = poiseuille_layers(0.5)
    else:
        s = float(case)
        K = permeability(np.zeros(n * n), faces=face_masks(n, cylinder_inside(s)))[0, 0]
        ref = drummond_tahir(s)
    return {"n": n, "K": float(K), "ref": float(ref), "s": round(time.time() - t0, 1)}


def richardson(rows: list) -> float:
    """First-order extrapolation from the two finest meshes (mesh ratio 2)."""
    a, b = rows[-2]["K"], rows[-1]["K"]
    return 2 * b - a


if __name__ == "__main__":
    case = sys.argv[1]
    ns = [int(a) for a in sys.argv[2:]] or [64, 128, 256, 512]
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in ns:
        rows.append(run(case, n))
        print(rows[-1], flush=True)
    (OUT / f"conv_{case}.json").write_text(json.dumps(rows))
    if len(rows) > 1:
        K = richardson(rows)
        msg = f"extrapolated K = {K:.6g}, vs reference {100 * (K / rows[0]['ref'] - 1):+.1f} %"
        if case != "layers":
            msg += f", vs Gebart {100 * (K / gebart_square(float(case)) - 1):+.1f} %"
        print(msg)
