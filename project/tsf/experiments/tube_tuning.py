"""Todo 3.4: tuning of the tube filter (reverse).

Changes one value at a time from the first tuning (N = 40, Q = I, R = 1, angle_lim = 15 deg) and
prints, for each tuning: u_tilde / u_max, the tightened hitch bound (largest phi in X_tilde) and
the accepted hitch angle (bisection, as in Todo 2.5).

Specs: accepted hitch angle >= 20 deg, u_tilde >= 0.7 u_max, and no crash and no backup in the
benchmark (check the last one with `tsf_benchmark --filters linear tube`).

Run from the project folder:  python experiments/tube_tuning.py
"""

import dataclasses

import numpy as np

from tsf.filters import Tuning, TubeFilter
from tsf.model import Truck
from tsf.sets import lp_max

WIDTH, D, DS = 12.0, -1, 0.25  # corridor width (m), reverse, step (m)

BASE = Tuning(N=40, Q=np.eye(3), R=np.eye(1), angle_lim=np.deg2rad(15.0))
Q100 = np.diag([1.0, 100.0, 100.0])
CHANGES = [
    ("Q100, angle_lim = 21", {"Q": Q100, "angle_lim": np.deg2rad(21.0)}),
    ("Q100, R = 10, angle_lim = 21", {"Q": Q100, "R": 10.0 * np.eye(1), "angle_lim": np.deg2rad(21.0)}),
    ("Q100, R = 30, angle_lim = 22", {"Q": Q100, "R": 30.0 * np.eye(1), "angle_lim": np.deg2rad(22.0)}),
    ("Q30, R = 10, angle_lim = 22", {"Q": np.diag([1.0, 30.0, 30.0]), "R": 10.0 * np.eye(1), "angle_lim": np.deg2rad(22.0)}),
    ("Q300, angle_lim = 22", {"Q": np.diag([1.0, 300.0, 300.0]), "angle_lim": np.deg2rad(22.0)}),
]


def accepted_angle(flt, hi=np.deg2rad(60.0), tol=np.deg2rad(0.05)):
    """Largest phi such that the filter finds a plan from (p_y, theta, phi) = (0, 0, phi) with u_D = 0."""

    def ok(phi):
        flt.reset()
        return flt.solve(np.array([0.0, 0.0, 0.0, phi]), 0.0).ok  # xfull = (p_x, p_y, theta, phi)

    lo = 0.0
    if not ok(lo):
        return float("nan")
    if ok(hi):
        return hi
    while hi - lo > tol:  # bisection
        mid = 0.5 * (lo + hi)
        if ok(mid):
            lo = mid
        else:
            hi = mid
    return lo


def main():
    p = Truck()
    e_phi = np.array([0.0, 0.0, 1.0])  # direction of phi in x = (p_y, theta, phi)
    print("| Change | u_tilde / u_max | Tightened hitch bound (deg) | Accepted hitch angle (deg) |")
    print("|---|---:|---:|---:|")
    for name, change in CHANGES:
        tuning = dataclasses.replace(BASE, **change)
        try:
            flt = TubeFilter(p, WIDTH, D, DS, tuning=tuning)
        except ValueError as e:  # nothing left: X_tilde empty or u_tilde <= 0
            print(f"| {name} | - | - | no filter: {e} |", flush=True)
            continue
        tube = flt.tube
        ratio = tube.u_tilde / p.u_max
        bound = np.rad2deg(lp_max(e_phi, tube.X_tilde.A, tube.X_tilde.b))
        accepted = np.rad2deg(accepted_angle(flt))
        print(f"| {name} | {ratio:.3f} | {bound:.2f} | {accepted:.2f} |", flush=True)


if __name__ == "__main__":
    main()
