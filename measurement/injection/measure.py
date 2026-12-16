"""Matched zero/noisy-redshift lensing with existing DECADE / DES Y3 calibration."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path
from survey_paths import INPUTS, WORK

import fitsio
import healpy as hp
import numpy as np
from astropy.cosmology import FlatLambdaCDM
from astropy.table import Table, vstack
from dsigma.helpers import dsigma_table
from dsigma.jackknife import compute_jackknife_fields
from dsigma.precompute import precompute

from random_subtraction import apply_footprint, measure_and_save, sample_randoms

COSMO = FlatLambdaCDM(H0=70, Om0=0.3)
PROJECT = WORK
RANDOM = INPUTS / "lss/BGS_ANY_0_full.ran.fits"
NAMES = ("spec", "noisy")
ESTIMATOR = dict(
    photo_z_dilution_correction=False,
    boost_correction=False,
    scalar_shear_response_correction=False,
    matrix_shear_response_correction=True,
    shear_responsivity_correction=False,
    selection_bias_correction=False,
)


def log(s):
    print(s, flush=True)


def make_lenses(raw, branch, limit=None):
    selected = raw[raw[f"ISOLATED_{branch.upper()}"]]
    if limit and len(selected) > limit:
        ix = np.sort(np.random.default_rng(721).choice(len(selected), limit, replace=False))
        selected = selected[ix]
    t = Table()
    for col in ("TARGETID", "RA", "DEC"):
        t[col.lower()] = selected[col]
    t["z"] = selected[f"Z_{branch.upper()}"]
    t["w_sys"] = np.ones(len(t))
    lens = dsigma_table(t, "lens", ra="ra", dec="dec", z="z", w_sys="w_sys", verbose=False)
    return lens, selected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog-dir", type=Path, required=True)
    p.add_argument("--region", choices=["ngc", "sgc", "desy3"], required=True)
    p.add_argument("--outdir", type=Path, required=True)
    p.add_argument("--n-jobs", type=int, default=256)
    p.add_argument("--n-jackknife", type=int, default=64)
    p.add_argument("--random-multiplier", type=float, default=5)
    p.add_argument("--max-lenses", type=int, help="Smoke test only: cap each selected branch")
    p.add_argument(
        "--source-stride",
        type=int,
        default=1,
        help="Smoke test only, AFTER defining full footprint",
    )
    args = p.parse_args()
    if args.random_multiplier <= 0 or args.source_stride < 1 or args.n_jackknife < 3:
        p.error("Require positive random multiplier/source stride and at least 3 jackknife regions")
    out = args.outdir / args.region
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    out.mkdir(parents=True)
    start = time.time()
    if args.region == "desy3":
        import measure_des_y3 as sources
    else:
        import measure_decade as sources
    log(f"{args.region}: reading full source catalogue")
    ts, tn, footprint, sinfo = sources.source(args.region, rotate=False)
    log(f"{args.region}: source catalogue ready ({len(ts):,} sources)")
    if args.source_stride > 1:
        ts = ts[:: args.source_stride]
    sinfo = dict(sinfo, n_source_used=len(ts), source_stride=args.source_stride)
    raw = fitsio.read(str(args.catalog_dir / "catalog.fits"))
    raw = apply_footprint(raw, footprint)
    lenses, raw_lenses = {}, {}
    for name in NAMES:
        lenses[name], raw_lenses[name] = make_lenses(raw, name, args.max_lenses)
        if len(lenses[name]) < args.n_jackknife:
            raise RuntimeError(f"{name}: too few lenses for the requested jackknife")
    log(f"{args.region}: " + str({n: len(lenses[n]) for n in NAMES}))
    union = np.logical_or(raw["ISOLATED_SPEC"], raw["ISOLATED_NOISY"])
    selected_union = raw[union]
    # Define centres ONCE using unique objects, at their observed sky positions.
    # A dummy common z is immaterial for the angular jackknife assignment.
    anchors = dsigma_table(
        Table(
            {
                "ra": selected_union["RA"],
                "dec": selected_union["DEC"],
                "z": np.repeat(0.25, len(selected_union)),
                "w_sys": np.ones(len(selected_union)),
            }
        ),
        "lens",
        ra="ra",
        dec="dec",
        z="z",
        w_sys="w_sys",
        verbose=False,
    )
    np.random.seed(20261018)
    log(f"{args.region}: defining shared jackknife regions on {len(anchors):,} unique lenses")
    centers = compute_jackknife_fields(anchors, args.n_jackknife, distance_threshold=10.0)
    np.save(out / "jackknife_centers.npy", centers)
    del anchors, raw, selected_union
    fields = np.arange(len(centers))
    randoms, audit = {}, {}
    availability = np.load(args.catalog_dir / "bgs_any_availability.npz")
    for name in NAMES:
        lens = lenses[name]
        nrandom = int(np.ceil(args.random_multiplier * len(lens)))
        # Same random sky sequence across branches, independent draws of each n(z).
        rand, info = sample_randoms(
            RANDOM,
            footprint,
            lens,
            {name: np.ones(len(lens), bool)},
            {name: np.ones(len(lens))},
            {name: nrandom},
            seed=722,
            z_column="z",
        )
        rand = rand[name]
        pix = hp.ang2pix(int(availability["nside"]), rand["ra"], rand["dec"], lonlat=True)
        rand["w_sys"] = availability["cspec"][pix]
        rand = rand[np.asarray(rand["w_sys"]) > 0]
        randoms[name] = rand
        audit[name] = dict(
            info[name],
            availability_map="BGS_ANY reliable spectra / reachable targets, nside=256",
            n_random_positive_availability=len(rand),
        )
        log(f"{args.region}: {name} random catalogue ready ({len(rand):,} points)")
    edges = np.geomspace(0.05, 5, 21)
    prekw = dict(
        cosmology=COSMO,
        comoving=False,
        lens_source_cut=0.2,
        table_n=tn,
        progress_bar=False,
        nside=256,
        n_jobs=args.n_jobs,
    )
    catalog_summary = json.loads((args.catalog_dir / "catalog_summary.json").read_text())
    meta = {
        "status": "running",
        "region": args.region,
        "physical": True,
        "rp_edges_mpc_h70": edges.tolist(),
        "cosmology": {"H0": 70, "Om0": 0.3},
        "lens_redshift_model": "point estimate; NO lens-photo-z PDF integration",
        "lens_source_cut": 0.2,
        "source": sinfo,
        "n_jackknife": len(centers),
        "random_multiplier": args.random_multiplier,
        "random_audit": audit,
        "catalog_noisy_z_sha256": catalog_summary["noisy_z_sha256"],
        "seed": catalog_summary["seed"],
        "n_realizations": 1,
        "source_loader_sha256": hashlib.sha256(Path(sources.__file__).read_bytes()).hexdigest(),
        "smoke_test": args.max_lenses is not None or args.source_stride != 1,
        "branches": {
            n: {
                "n_lens_in_footprint": len(lenses[n]),
                "mean_lensing_z": float(np.mean(lenses[n]["z"])),
                "mean_fixed_logmass": float(np.mean(raw_lenses[n]["LOGMSTAR"])),
            }
            for n in NAMES
        },
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    # Save tiny lens property distributions; never save the huge source catalogue.
    for name in NAMES:
        np.savez_compressed(
            out / f"{name}_lens_properties.npz",
            targetid=raw_lenses[name]["TARGETID"],
            z_spec=raw_lenses[name]["Z_SPEC"],
            z_noisy=raw_lenses[name]["Z_NOISY"],
            logmass=raw_lenses[name]["LOGMSTAR"],
        )
    del raw_lenses
    tables = [lenses["spec"], lenses["noisy"], randoms["spec"], randoms["noisy"]]
    all_points = vstack(tables, join_type="inner", metadata_conflicts="silent")
    all_points["sample_code"] = np.concatenate([np.repeat(i, len(t)) for i, t in enumerate(tables)])
    del tables, lenses, randoms
    gc.collect()
    for cross in (False, True):
        component = "cross_sigma" if cross else "delta_sigma"
        if cross:
            # Algebraically identical to the existing source(rotate=True) loaders.
            e1 = np.asarray(ts["e_1"]).copy()
            ts["e_1"] = -np.asarray(ts["e_2"])
            ts["e_2"] = e1
            r11 = np.asarray(ts["R_11"]).copy()
            ts["R_11"] = ts["R_22"]
            ts["R_22"] = r11
        log(f"{args.region}: precomputing {component} for {len(all_points):,} lens/random points")
        precompute(all_points, ts, edges, **prekw)
        log(
            f"{args.region}: {component} precomputation finished; stacking shared jackknife replicates"
        )
        compute_jackknife_fields(all_points, centers)
        has = np.sum(np.asarray(all_points["sum 1"]), axis=1) > 0
        for code, name in enumerate(NAMES):
            sample = all_points[has & (np.asarray(all_points["sample_code"]) == code)]
            rsample = all_points[has & (np.asarray(all_points["sample_code"]) == code + 2)]
            products = measure_and_save(sample, rsample, fields, ESTIMATOR, out / name, component)
            meta["branches"][name][component] = {
                "n_lens_with_pairs": len(sample),
                "n_random_with_pairs": len(rsample),
                **products,
            }
            (out / "metadata.json").write_text(json.dumps(meta, indent=2))
            log(f"{args.region} {name} {component}: complete")
            del sample, rsample
            gc.collect()
    meta["status"] = "complete"
    meta["elapsed_seconds"] = time.time() - start
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    log(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
