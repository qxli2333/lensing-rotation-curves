"""Measure KiDS-1000 GGL for matched Mistele isolated and control lenses."""
import argparse, json, time
from pathlib import Path
from survey_paths import INPUTS, WORK

import fitsio

import numpy as np
from astropy.cosmology import FlatLambdaCDM
from astropy.table import Table, vstack
from dsigma.helpers import dsigma_table
from dsigma.jackknife import compute_jackknife_fields
from dsigma.precompute import precompute

from dsigma.surveys import kids
from random_subtraction import apply_footprint, measure_and_save, sample_randoms, source_footprint

ROOT = WORK / "mistele_kids"
SOURCE = INPUTS / "sources/kids/kids_cat.fits"
NZ = INPUTS / "redshifts/desiy1"
RANDOM = INPUTS / "lss/BGS_BRIGHT_0_full.ran.fits"
COSMO = FlatLambdaCDM(H0=70, Om0=0.3)
SAMPLES = ("MISTELE", "CONTROL")


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=ROOT / "ggl")
    p.add_argument("--max-lenses-per-sample", type=int)
    p.add_argument("--max-sources", type=int)
    r = p.add_mutually_exclusive_group(required=True)
    r.add_argument("--n-random", type=int, help="absolute random count per sample")
    r.add_argument("--random-multiplier", type=float, help="random count divided by lens count")
    p.add_argument("--n-jackknife", type=int, default=64)
    p.add_argument("--n-jobs", type=int, default=32)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    if args.n_random is not None and args.n_random <= 0:
        p.error("--n-random must be positive")
    if args.random_multiplier is not None and args.random_multiplier <= 0:
        p.error("--random-multiplier must be positive")
    return args


def read_lens_csv(path, label, limit, seed):
    a = Table.read(path, format="ascii.csv")
    if limit and len(a) > limit:
        rng = np.random.default_rng(seed)
        a = a[np.sort(rng.choice(len(a), limit, replace=False))]
    good = np.isfinite(a["RA_deg"]) & np.isfinite(a["DEC_deg"]) & np.isfinite(a["zphot_ANNz2"])
    good &= (a["zphot_ANNz2"] > 0.1) & (a["zphot_ANNz2"] < 0.5)
    a = a[good]
    t = Table()
    t["id"] = np.asarray(a["ID"]).astype(str)
    t["ra"] = np.asarray(a["RA_deg"], float)
    t["dec"] = np.asarray(a["DEC_deg"], float)
    t["z"] = np.asarray(a["zphot_ANNz2"], float)
    t["w_sys"] = np.ones(len(a))
    t["sample"] = np.repeat(label, len(a))
    return t


def lenses(limit, footprint):
    m = read_lens_csv(ROOT / "input/matched_mistele_isolated_lenses.csv.gz", "MISTELE", limit, 1201)
    c = read_lens_csv(ROOT / "input/matched_nonenvironment_control.csv.gz", "CONTROL", limit, 1202)
    raw = vstack([m, c], metadata_conflicts="silent")
    raw = apply_footprint(raw, footprint, ra="ra", dec="dec")
    tab = dsigma_table(raw, "lens", ra="ra", dec="dec", z="z", w_sys="w_sys", verbose=False)
    flags = {name: np.asarray(raw["sample"]) == name for name in SAMPLES}
    return tab, flags, raw


def source(max_sources=None, rotate=False):
    a = fitsio.read(SOURCE, columns=["RA", "Dec", "e_1", "e_2", "weight", "z_phot"])
    zbin = kids.tomographic_redshift_bin(a["z_phot"], version="KiDS-1000")
    good = (
        np.isfinite(a["RA"]) & np.isfinite(a["Dec"]) & np.isfinite(a["e_1"]) & np.isfinite(a["e_2"])
    )
    good &= np.isfinite(a["weight"]) & (a["weight"] > 0) & (zbin >= 0)
    a, zbin = a[good], zbin[good]
    footprint, floor = source_footprint(a["RA"], a["Dec"])
    if max_sources and len(a) > max_sources:
        rng = np.random.default_rng(1203)
        q = np.sort(rng.choice(len(a), max_sources, replace=False))
        a, zbin = a[q], zbin[q]
    if rotate:
        e1 = a["e_1"].copy()
        a["e_1"] = -a["e_2"]
        a["e_2"] = e1
    raw = Table(a)
    raw["z_bin"] = zbin
    raw["m"] = kids.multiplicative_shear_bias(zbin, version="KiDS-1000")
    ts = dsigma_table(
        raw,
        "source",
        ra="RA",
        dec="Dec",
        e_1="e_1",
        e_2="e_2",
        w="weight",
        z="z_phot",
        z_bin="z_bin",
        m="m",
        e_2_convention="standard",
        verbose=False,
    )
    grids, dist = [], []
    for i in range(1, 6):
        d = np.loadtxt(NZ / f"pzwei_sources_kids1000_tom{i}_zmax3.dat", skiprows=1)
        grids.append(d[:, 0])
        dist.append(d[:, 1])
    if not all(np.array_equal(grids[0], g) for g in grids[1:]):
        raise ValueError("KiDS n(z) grids differ")
    tn = Table()
    tn["z"] = grids[0]
    tn["n"] = np.column_stack(dist)
    means = [float(np.trapezoid(n * g, g) / np.trapezoid(n, g)) for g, n in zip(grids, dist)]
    info = {
        "catalog": str(SOURCE),
        "n": len(ts),
        "tomographic_counts": np.bincount(zbin, minlength=5).tolist(),
        "mean_z": means,
        "m_bias": kids.multiplicative_shear_bias(np.arange(5), version="KiDS-1000").tolist(),
        "nz_files": [str(NZ / f"pzwei_sources_kids1000_tom{i}_zmax3.dat") for i in range(1, 6)],
    }
    info["footprint_source_density_floor"] = floor
    return ts, tn, info, footprint


def stack(tl, tr, flags, out, cross):
    est = dict(
        photo_z_dilution_correction=False,
        boost_correction=False,
        scalar_shear_response_correction=True,
        matrix_shear_response_correction=False,
        shear_responsivity_correction=False,
        selection_bias_correction=False,
    )
    result_meta = {}
    for name in SAMPLES:
        x = tl[flags[name]]
        d = out / name.lower()
        d.mkdir(parents=True, exist_ok=True)
        stem = "cross_sigma" if cross else "delta_sigma"
        saved = measure_and_save(x, tr[name], np.unique(tl["field_jk"]), est, d, stem)
        result_meta[name] = {"n_lens": len(x), **saved}
    return result_meta


def component(args, rotate, centers=None):
    ts, tn, sinfo, footprint = source(args.max_sources, rotate)
    tl, flags, lraw = lenses(args.max_lenses_per_sample, footprint)
    weights = {name: np.ones(len(lraw)) for name in SAMPLES}
    counts = {
        name: (
            args.n_random
            if args.n_random is not None
            else int(np.ceil(args.random_multiplier * np.count_nonzero(flags[name])))
        )
        for name in SAMPLES
    }
    tr, random_audit = sample_randoms(
        RANDOM, footprint, lraw, flags, weights, counts, seed=1204, z_column="z"
    )
    edges = np.geomspace(0.05, 5.0, 21)
    precompute(
        tl,
        ts,
        edges,
        cosmology=COSMO,
        comoving=False,
        lens_source_cut=0.2,
        table_n=tn,
        progress_bar=True,
        nside=256,
        n_jobs=args.n_jobs,
    )
    for table in tr.values():
        if table is not None:
            precompute(
                table,
                ts,
                edges,
                cosmology=COSMO,
                comoving=False,
                lens_source_cut=0.2,
                table_n=tn,
                progress_bar=True,
                nside=256,
                n_jobs=args.n_jobs,
            )
    has = np.sum(np.asarray(tl["sum 1"]), axis=1) > 0
    tl = tl[has]
    flags = {k: v[has] for k, v in flags.items()}
    tr = {
        k: (None if v is None else v[np.sum(np.asarray(v["sum 1"]), axis=1) > 0])
        for k, v in tr.items()
    }
    if centers is None:
        np.random.seed(1205)
        centers = compute_jackknife_fields(
            tl,
            min(args.n_jackknife, max(3, len(tl) // 20)),
            weights=np.sum(np.asarray(tl["sum 1"]), axis=1),
            distance_threshold=10.0,
        )
    else:
        compute_jackknife_fields(tl, centers)
    for table in tr.values():
        if table is not None:
            compute_jackknife_fields(table, centers)
    return tl, tr, flags, centers, edges, sinfo, random_audit


def main():
    args = arguments()
    start = time.time()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    tl, tr, flags, centers, edges, sinfo, random_audit = component(args, False)
    meta = {
        "status": "running",
        "samples": list(SAMPLES),
        "physical": True,
        "cosmology": "FlatLambdaCDM H0=70 Om0=0.3",
        "rp_edges_mpc_h70": edges.tolist(),
        "lens_source_cut": 0.2,
        "source": sinfo,
        "calibration": "KiDS-1000 tomographic multiplicative m; scalar correction only",
        "random_subtraction": all(v is not None for v in tr.values()),
        "random_catalogue": {
            "per_sample_redshift_matching": True,
            "same_footprint_as_lenses_and_sources": True,
            "random_multiplier": args.random_multiplier,
            "absolute_override": args.n_random,
            "audit": random_audit,
        },
        "n_lens_with_pairs": len(tl),
        "n_random_with_pairs": {k: 0 if v is None else len(v) for k, v in tr.items()},
        "jackknife_regions": len(centers),
    }
    meta["tangential"] = stack(tl, tr, flags, out, False)
    del tl, tr, flags
    tl, tr, flags, _, _, _, _ = component(args, True, centers)
    meta["cross"] = stack(tl, tr, flags, out, True)
    meta["status"] = "complete"
    meta["elapsed_seconds"] = time.time() - start
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
