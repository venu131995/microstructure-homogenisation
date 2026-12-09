"""Balance checks of the optimised cells and verification at the copper/water contrast.

  results/conservation.json             conservation() of the three optimised cells (60^2, contrast 1000:1)
  results/verification_copper_water.json  copper 1 / water 0.01, 30 % copper: stripes (exact Voigt/Reuss),
                                        checkerboard (Dykhne sqrt(k1 k2)), copper pins (Rayleigh series),
                                        and the 30 % cell optimised at this contrast (60^2) vs 30 % pins (128^2)
Runtime ~6 min.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from homog import (Mesh, checkerboard, circle_cell, conservation, hashin_shtrikman_2d, homogenise, laminate,  # noqa: E402
                   maximise_conductivity)

RES = ROOT / "results"
K_CU, K_W, F_CU = 1.0, 0.01, 0.3


def rayleigh_square_array(k_inc: float, k_mat: float, f: float) -> float:
    """Square array of cylinders (Perrins, McKenzie & McPhedran 1979, Rayleigh multipole series)."""
    T = (k_inc + k_mat) / (k_inc - k_mat)
    return k_mat * (1 + 2 * f / (T - f - 0.305827 * f**4 / T - 0.013362 * f**8 / T))


def eff(ind, n):
    return homogenise(K_W + (K_CU - K_W) * ind, Mesh.periodic(n))[0]


def main() -> None:
    t0 = time.time()
    cons = {}
    for vol in (0.3, 0.5, 0.7):
        d = maximise_conductivity(60, vol)
        cons[f"vol_{vol}"] = conservation(1e-3 + (1 - 1e-3) * d.rho, Mesh.periodic(60))
    (RES / "conservation.json").write_text(json.dumps(cons, indent=1))

    ver = {}
    ns = [10, 20, 40, 80, 160]
    K = [eff(laminate(n, F_CU), n) for n in ns]
    ver["stripes"] = {"n": ns, "along": [float(k[0, 0]) for k in K], "across": [float(k[1, 1]) for k in K],
                      "exact_along": F_CU * K_CU + (1 - F_CU) * K_W,
                      "exact_across": 1 / (F_CU / K_CU + (1 - F_CU) / K_W)}
    ns = [16, 32, 64, 128, 256, 512]
    ver["checker"] = {"n": ns, "k": [float(eff(checkerboard(n), n)[0, 0]) for n in ns], "exact": float(np.sqrt(K_CU * K_W))}
    ns = [24, 48, 96, 192, 384]
    ver["pins"] = {"n": ns, "k": [float(eff(circle_cell(n, F_CU), n)[0, 0]) for n in ns],
                   "exact": rayleigh_square_array(K_CU, K_W, F_CU)}
    d = maximise_conductivity(60, F_CU, k_hi=K_CU, k_lo=K_W)
    k_opt = float(np.trace(d.K) / 2)
    k_pins = float(eff(circle_cell(128, F_CU), 128)[0, 0])
    ver["optimised_vs_pins"] = {"copper": float(d.rho.mean()), "k_optimised_60": k_opt,
                                "hs_upper": float(hashin_shtrikman_2d(K_CU, K_W, d.rho.mean())[1]),
                                "fraction_of_hs_upper": d.bound_fraction, "k_pins_128": k_pins,
                                "ratio": k_opt / k_pins}
    (RES / "verification_copper_water.json").write_text(json.dumps(ver, indent=1))
    print("conservation worst:", {k: max(max(v[c][k] for c in ("x", "y")) for v in cons.values())
                                  for k in cons["vol_0.3"]["x"]},
          "symmetry", max(v["symmetry_rel"] for v in cons.values()))
    print("pins", ver["pins"]["k"][-1], "Rayleigh", ver["pins"]["exact"], "checker", ver["checker"]["k"][-1],
          "optimised/pins", ver["optimised_vs_pins"],
          "runtime", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
