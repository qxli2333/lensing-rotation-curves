"""Measure footprints."""
import argparse
import json

import time
from pathlib import Path
from survey_paths import INPUTS, WORK

import fitsio
import numpy as np
from astropy.cosmology import FlatLambdaCDM
from astropy.table import Table
from dsigma.helpers import dsigma_table
from dsigma.jackknife import compute_jackknife_fields
from dsigma.precompute import precompute

ROOT = WORK


from random_subtraction import apply_footprint, measure_and_save, sample_randoms

LENS_PATH = ROOT / "pairwise_redo" / "lens_pairwise_fp_combined.fits"
RANDOM = str(INPUTS / "lss/BGS_BRIGHT_0_full.ran.fits")
COSMO = FlatLambdaCDM(H0=70, Om0=0.3)
ENV = [("low30", 0), ("mid40", 1), ("high30", 2)]
FP_CODE = {"ngc": 0, "sgc": 1, "desy3": 2}

COLUMNS = [
    "TARGETID",
    "RA",
    "DEC",
    "Z",
    "READY",
    "FP",
    "BIN_MORPH",
    "ENV_MORPH",
    "W_PAIRWISE_MORPH_FP",
    "BIN_MASS",
    "ENV_MASS",
    "W_PAIRWISE_MASS_FP",
    "ENV_FULL",
    "W_PAIRWISE_FULL_FP",
]


def sample_names():
    names = []
    for m in ("late", "early"):
        for e, _ in ENV:
            names.append(f"{m}_{e}")
    for b in (1, 2, 3):
        for e, _ in ENV:
            names.append(f"mass{b}_{e}")
    for e, _ in ENV:
        names.append(f"full_{e}")
    return names


SAMPLES = sample_names()


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--survey", choices=["decade", "desy3"], required=True)
    p.add_argument("--region", choices=["ngc", "sgc", "desy3"], required=True)
    p.add_argument("--max-lenses", type=int)
    p.add_argument("--n-jackknife", type=int, default=64)
    p.add_argument("--n-jobs", type=int, default=32)
    r = p.add_mutually_exclusive_group(required=True)
    r.add_argument("--n-random", type=int)
    r.add_argument("--random-multiplier", type=float)
    r.add_argument("--no-random", action="store_true")
    p.add_argument(
        "--output-dir", type=Path, default=ROOT / "pairwise_redo" / "ggl_pairwise_env_fp"
    )
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    if (a.survey == "desy3") != (a.region == "desy3"):
        raise ValueError("survey and region disagree")
    return a


def read_lenses(a, limit, footprint):
    raw = fitsio.read(str(LENS_PATH), columns=COLUMNS)
    raw = raw[raw["READY"]]
    raw = apply_footprint(raw, footprint)
    # Cross-check: the pipeline's own source-density footprint selection must agree with the
    # Stage-2 lens-based decade_geom+galactic-b recipe used to build FP (validated exactly
    # against 314914/31389/21152 in stage2_perfootprint_rake.py).
    expect_fp = FP_CODE[a.region]
    bad = raw["FP"] != expect_fp
    if np.any(bad):
        raise RuntimeError(
            f"{a.region}: {int(bad.sum())}/{len(raw)} lenses selected by the "
            f"pipeline footprint disagree with the Stage-2 FP={expect_fp} label "
            f"-- STOP, footprint recipes are not consistent"
        )
    if limit and len(raw) > limit:
        rng = np.random.default_rng(917)
        raw = raw[np.sort(rng.choice(len(raw), limit, replace=False))]
    lens_raw = Table()
    lens_raw["TARGETID"] = raw["TARGETID"]
    lens_raw["ra"] = raw["RA"]
    lens_raw["dec"] = raw["DEC"]
    lens_raw["z"] = raw["Z"]
    lens_raw["w_sys"] = np.ones(len(raw), dtype="f4")
    lens = dsigma_table(lens_raw, "lens", ra="ra", dec="dec", z="z", w_sys="w_sys", verbose=False)

    flags, weights = {}, {}
    for m, mcode in (("late", 0), ("early", 1)):
        for e, ecode in ENV:
            name = f"{m}_{e}"
            flags[name] = (raw["BIN_MORPH"] == mcode) & (raw["ENV_MORPH"] == ecode)
            weights[name] = np.asarray(raw["W_PAIRWISE_MORPH_FP"], float)
    for b in (1, 2, 3):
        for e, ecode in ENV:
            name = f"mass{b}_{e}"
            flags[name] = (raw["BIN_MASS"] == b - 1) & (raw["ENV_MASS"] == ecode)
            weights[name] = np.asarray(raw["W_PAIRWISE_MASS_FP"], float)
    for e, ecode in ENV:
        name = f"full_{e}"
        flags[name] = raw["ENV_FULL"] == ecode
        weights[name] = np.asarray(raw["W_PAIRWISE_FULL_FP"], float)
    counts = {name: int(flags[name].sum()) for name in SAMPLES}
    print("sample counts in footprint:", json.dumps(counts), flush=True)
    return lens, flags, weights, raw


def component(a, rotate, centers=None):
    source_module = __import__(f"measure_{a.survey}_environment_ggl")
    ts, tn, footprint, sinfo = source_module.source(a.region, rotate=rotate)
    tl, flags, weights, lraw = read_lenses(a, a.max_lenses, footprint)
    counts = {
        name: (
            0
            if a.no_random
            else a.n_random
            if a.n_random is not None
            else int(np.ceil(a.random_multiplier * np.count_nonzero(flags[name])))
        )
        for name in SAMPLES
    }
    randoms = {name: None for name in SAMPLES}
    audit = {}
    if not a.no_random:
        randoms, audit = sample_randoms(
            RANDOM, footprint, lraw, flags, weights, counts, z_column="Z"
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
        n_jobs=a.n_jobs,
    )
    for table in randoms.values():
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
                n_jobs=a.n_jobs,
            )
    has = np.sum(np.asarray(tl["sum 1"]), axis=1) > 0
    tl = tl[has]
    flags = {k: v[has] for k, v in flags.items()}
    weights = {k: v[has] for k, v in weights.items()}
    randoms = {
        k: (None if v is None else v[np.sum(np.asarray(v["sum 1"]), axis=1) > 0])
        for k, v in randoms.items()
    }
    if centers is None:
        np.random.seed(919)
        centers = compute_jackknife_fields(
            tl,
            min(a.n_jackknife, max(3, len(tl) // 20)),
            weights=np.sum(np.asarray(tl["sum 1"]), axis=1),
            distance_threshold=10.0,
        )
    else:
        compute_jackknife_fields(tl, centers)
    for table in randoms.values():
        if table is not None:
            compute_jackknife_fields(table, centers)
    return tl, randoms, flags, weights, centers, edges, sinfo, audit


def stacks(tl, randoms, flags, weights, centers, out, cross):
    estimator = dict(
        photo_z_dilution_correction=False,
        boost_correction=False,
        scalar_shear_response_correction=False,
        matrix_shear_response_correction=True,
        shear_responsivity_correction=False,
        selection_bias_correction=False,
    )
    stem = "cross_sigma" if cross else "delta_sigma"
    products = {}
    for name in SAMPLES:
        q = flags[name]
        lens = tl[q].copy()
        lens["w_sys"] = weights[name][q]
        products[name] = {
            "n": int(q.sum()),
            **measure_and_save(
                lens, randoms[name], np.arange(len(centers)), estimator, out / name, stem
            ),
        }
    return products


def main():
    a = arguments()
    start = time.time()
    out = a.output_dir / a.region
    out.mkdir(parents=True, exist_ok=True)
    centers_path = out / "jackknife_centers.npy"
    meta_path = out / "metadata.json"
    if meta_path.exists() and not a.overwrite:
        raise FileExistsError(
            f"{meta_path} exists; pass --overwrite to replace (new directory, never the fiducial one)"
        )

    tl, tr, flags, weights, centers, edges, sinfo, audit = component(a, False)
    np.save(centers_path, centers)
    meta = {
        "status": "running",
        "survey": a.survey,
        "sample_kind": "pairwise_env_fp",
        "region": a.region,
        "physical": True,
        "cosmology": "FlatLambdaCDM H0=70 Om0=0.3",
        "rp_edges_mpc_h70": edges.tolist(),
        "lens_source_cut": 0.2,
        "matrix_response_only": True,
        "source": sinfo,
        "random_catalogue": {
            "per_sample_redshift_matching": True,
            "same_footprint_as_lenses_and_sources": True,
            "random_multiplier": a.random_multiplier,
            "absolute_override": a.n_random,
            "audit": audit,
        },
        "n_lens_with_pairs": len(tl),
        "n_random_with_pairs": {k: 0 if v is None else len(v) for k, v in tr.items()},
        "jackknife_regions": len(centers),
        "samples": SAMPLES,
    }
    meta["tangential"] = stacks(tl, tr, flags, weights, centers, out, False)
    del tl, tr, flags, weights
    tl, tr, flags, weights, _, _, _, _ = component(a, True, centers)
    meta["cross"] = stacks(tl, tr, flags, weights, centers, out, True)
    meta["status"] = "complete"
    meta["elapsed_seconds"] = time.time() - start
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"Completed in {time.time()-start:.1f}s. Saved metadata to {meta_path}", flush=True)


if __name__ == "__main__":
    main()
