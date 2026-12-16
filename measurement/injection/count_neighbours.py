"""Neighbour statistics of the redshift-error contaminants (JCAP Section 4.1 placeholder)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import fitsio
import numpy as np
from astropy.cosmology import FlatLambdaCDM
from scipy.spatial import cKDTree

from .geometry import da_coordinates, unit_xyz

C_KM_S = 299792.458
COSMO = FlatLambdaCDM(H0=70, Om0=0.3)
EDGES = np.geomspace(0.05, 5.0, 16)
ANNULUS = (1.0, 4.0)
EXPECTED = {"spec": 690726, "noisy": 1528071, "contaminant": 1154163}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--catalog", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--n-sub", type=int, default=200000)
    p.add_argument("--seed", type=int, default=20261205)
    p.add_argument("--n-jobs", type=int, default=64)
    p.add_argument("--chunk", type=int, default=5000)
    a = p.parse_args()

    cols = ["TARGETID", "RA", "DEC", "Z_SPEC", "LOGMSTAR", "ISOLATED_SPEC", "ISOLATED_NOISY"]
    cat = fitsio.read(str(a.catalog), columns=cols)
    log(f"catalog rows {len(cat):,}")
    ids = cat["TARGETID"]
    z = np.asarray(cat["Z_SPEC"], float)
    mass = np.asarray(cat["LOGMSTAR"], float)
    spec = np.asarray(cat["ISOLATED_SPEC"], bool)
    noisy = np.asarray(cat["ISOLATED_NOISY"], bool)
    sets = {"spec": spec, "noisy": noisy, "contaminant": noisy & ~spec}
    counts = {k: int(v.sum()) for k, v in sets.items()}
    if counts != EXPECTED:
        raise RuntimeError(f"lens-set counts {counts} != {EXPECTED}")

    da = COSMO.angular_diameter_distance(z).value
    unit = unit_xyz(cat["RA"], cat["DEC"])
    sky_tree = cKDTree(unit)
    xyz = da_coordinates(cat["RA"], cat["DEC"], z, COSMO)
    valid3 = np.isfinite(xyz).all(axis=1) & np.isfinite(mass)
    pool3 = np.flatnonzero(valid3)
    tree3 = cKDTree(xyz[pool3])

    rng = np.random.default_rng(a.seed)
    out = {
        "catalog": str(a.catalog),
        "n_lenses": counts,
        "n_sub": a.n_sub,
        "seed": a.seed,
        "edges_mpc": EDGES.tolist(),
        "annulus_mpc": list(ANNULUS),
        "velocity_window_km_s": 1000.0,
        "cosmology": {"H0": 70, "Om0": 0.3},
        "density_neighbours": "all pool spectra, |dv|<1000 km/s, no mass cut, spec redshifts",
        "companion_definition": "spectroscopic Mistele criterion: 3D D_A(z_spec) distance < 4 Mpc, "
        "LOGMSTAR >= LOGMSTAR_lens - 1",
        "sets": {},
    }
    area = np.pi * (EDGES[1:] ** 2 - EDGES[:-1] ** 2)
    area_ann = np.pi * (ANNULUS[1] ** 2 - ANNULUS[0] ** 2)

    for name, mask in sets.items():
        rows = np.flatnonzero(mask)
        if len(rows) > a.n_sub:
            rows = np.sort(rng.choice(rows, a.n_sub, replace=False))
        n = len(rows)
        hist = np.zeros(len(EDGES) - 1, np.int64)
        ann_per_lens = np.zeros(n, np.int32)
        nearest_comp = np.full(n, np.inf)
        for s in range(0, n, a.chunk):
            r = rows[s : s + a.chunk]
            radii = 2.0 * np.sin(0.5 * EDGES[-1] / da[r])
            balls = sky_tree.query_ball_point(unit[r], radii, workers=a.n_jobs, return_sorted=False)
            for j, (i, ball) in enumerate(zip(r, balls)):
                c = np.asarray(ball, dtype=np.int64)
                c = c[ids[c] != ids[i]]
                dv = C_KM_S * np.abs(z[c] - z[i]) / (1.0 + z[i])
                c = c[dv < 1000.0]
                if len(c):
                    chord = np.linalg.norm(unit[c] - unit[i], axis=1)
                    rp = 2.0 * np.arcsin(np.minimum(chord / 2.0, 1.0)) * da[i]
                    hist += np.histogram(rp, bins=EDGES)[0]
                    ann_per_lens[s + j] = np.count_nonzero((rp >= ANNULUS[0]) & (rp < ANNULUS[1]))
            balls3 = tree3.query_ball_point(xyz[r], 4.0, workers=a.n_jobs, return_sorted=False)
            for j, (i, ball) in enumerate(zip(r, balls3)):
                c = pool3[np.asarray(ball, dtype=np.int64)]
                c = c[(ids[c] != ids[i]) & (mass[c] >= mass[i] - 1.0)]
                if len(c):
                    chord = np.linalg.norm(unit[c] - unit[i], axis=1)
                    nearest_comp[s + j] = (
                        2.0 * np.arcsin(np.minimum(chord / 2.0, 1.0)) * da[i]
                    ).min()
            log(f"{name}: {min(s + a.chunk, n):,}/{n:,}")
        has = np.isfinite(nearest_comp)
        inner = has & (nearest_comp < 1.0)
        outer = has & (nearest_comp >= 1.0) & (nearest_comp < 4.0)
        dens_ann = ann_per_lens.mean() / area_ann
        out["sets"][name] = {
            "n_used": n,
            "frac_with_companion": float(has.mean()),
            "frac_nearest_companion_rp_lt_1": float(inner.mean()),
            "frac_nearest_companion_rp_1_4": float(outer.mean()),
            "binomial_error_max": float(np.sqrt(0.25 / n)),
            "density_profile_per_mpc2": (hist / (n * area)).tolist(),
            "density_annulus_per_mpc2": float(dens_ann),
            "density_annulus_error": float(ann_per_lens.std(ddof=1) / np.sqrt(n) / area_ann),
        }
        log(f'{name}: {out["sets"][name]}')

    d = {k: v["density_annulus_per_mpc2"] for k, v in out["sets"].items()}
    out["density_ratio_annulus"] = {
        "noisy_over_spec": d["noisy"] / d["spec"],
        "contaminant_over_spec": d["contaminant"] / d["spec"],
    }
    out["density_ratio_profile"] = {
        k: (
            np.asarray(out["sets"][k]["density_profile_per_mpc2"])
            / np.asarray(out["sets"]["spec"]["density_profile_per_mpc2"])
        ).tolist()
        for k in ("noisy", "contaminant")
    }
    a.output.write_text(json.dumps(out, indent=2) + "\n")
    log(f"wrote {a.output}")
    print(json.dumps({k: out[k] for k in ("density_ratio_annulus",)}, indent=2))


if __name__ == "__main__":
    main()
