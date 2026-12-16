"""Measure matched subsets."""
from __future__ import annotations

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

from random_subtraction import apply_footprint, measure_and_save, sample_randoms

ROOT = WORK
RANDOM = str(INPUTS / "lss/BGS_BRIGHT_0_full.ran.fits")
COSMO = FlatLambdaCDM(H0=70.0, Om0=0.3)
SAMPLES = ["LOW30", "MIDDLE40", "HIGH30"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--survey", choices=["decade", "desy3"], required=True)
    parser.add_argument("--region", choices=["ngc", "sgc", "desy3"], required=True)
    parser.add_argument("--lens-file", type=Path, required=True)
    parser.add_argument(
        "--subset-column", required=True, help="Boolean mask column in lens catalog"
    )
    parser.add_argument(
        "--weight-column", required=True, help="Raked weight column in lens catalog"
    )
    parser.add_argument("--max-lenses", type=int)
    parser.add_argument("--n-jackknife", type=int, default=64)
    parser.add_argument("--n-jobs", type=int, default=32)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--n-random", type=int)
    group.add_argument("--random-multiplier", type=float)
    group.add_argument("--no-random", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_lenses(args, footprint):
    cols = [
        "TARGETID",
        "RA",
        "DEC",
        "Z",
        "environment_sample",
        args.subset_column,
        args.weight_column,
    ]
    raw = fitsio.read(str(args.lens_file), columns=cols)
    keep = np.asarray(raw[args.subset_column], bool)
    raw = apply_footprint(raw[keep], footprint)
    if args.max_lenses and len(raw) > args.max_lenses:
        rng = np.random.default_rng(917)
        raw = raw[np.sort(rng.choice(len(raw), args.max_lenses, replace=False))]

    table = Table()
    table["TARGETID"] = raw["TARGETID"]
    table["ra"] = raw["RA"]
    table["dec"] = raw["DEC"]
    table["z"] = raw["Z"]
    table["w_sys"] = raw[args.weight_column]
    lens = dsigma_table(table, "lens", ra="ra", dec="dec", z="z", w_sys="w_sys", verbose=False)

    flags = {
        name: (np.char.strip(raw["environment_sample"].astype("U16")) == name) for name in SAMPLES
    }
    weights = {name: np.asarray(raw[args.weight_column], float) for name in SAMPLES}
    return lens, flags, weights, raw


def run_component(args, rotate=False, centers=None):
    if args.survey == "decade":
        import measure_decade as src_mod

        ts, tn, footprint, sinfo = src_mod.source(args.region, rotate=rotate)
    else:
        import measure_des_y3 as src_mod

        ts, tn, footprint, sinfo = src_mod.source(args.region, rotate=rotate)

    tl, flags, weights, lraw = read_lenses(args, footprint)
    counts = {
        name: (
            0
            if args.no_random
            else args.n_random
            if args.n_random is not None
            else int(np.ceil(args.random_multiplier * np.count_nonzero(flags[name])))
        )
        for name in SAMPLES
    }
    randoms = {name: None for name in SAMPLES}
    audit = {}
    if not args.no_random:
        randoms, audit = sample_randoms(RANDOM, footprint, lraw, flags, weights, counts)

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
                n_jobs=args.n_jobs,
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
            min(args.n_jackknife, max(3, len(tl) // 20)),
            weights=np.sum(np.asarray(tl["sum 1"]), axis=1),
            distance_threshold=10.0,
        )
    else:
        compute_jackknife_fields(tl, centers)

    for table in randoms.values():
        if table is not None:
            compute_jackknife_fields(table, centers)

    return tl, randoms, flags, weights, centers, edges, sinfo, audit


def stack_samples(tl, randoms, flags, weights, centers, out_dir, cross=False):
    estimator = dict(
        photo_z_dilution_correction=False,
        boost_correction=False,
        scalar_shear_response_correction=False,
        matrix_shear_response_correction=True,
        shear_responsivity_correction=False,
        selection_bias_correction=False,
    )
    products = {}
    stem = "cross_sigma" if cross else "delta_sigma"
    fields = np.arange(len(centers))
    for name in SAMPLES:
        q = flags[name]
        lens = tl[q].copy()
        lens["w_sys"] = weights[name][q]
        sample_dir = out_dir / name.lower()
        products[name] = {
            "n": int(q.sum()),
            **measure_and_save(lens, randoms[name], fields, estimator, sample_dir, stem),
        }
    return products


def main():
    args = parse_args()
    start = time.time()
    out = args.output_dir / args.region
    out.mkdir(parents=True, exist_ok=True)

    print(
        f"Measuring tangential shear for matched subset {args.subset_column} ({args.survey} {args.region})...",
        flush=True,
    )
    tl, tr, flags, weights, centers, edges, sinfo, audit = run_component(args, rotate=False)
    meta = {
        "status": "running",
        "subsample": args.subset_column,
        "survey": args.survey,
        "region": args.region,
        "physical": True,
        "cosmology": "FlatLambdaCDM H0=70 Om0=0.3",
        "rp_edges_mpc_h70": edges.tolist(),
        "lens_source_cut": 0.2,
        "matrix_response_only": True,
        "source": sinfo,
        "random_catalogue": {
            "per_sample_redshift_matching": True,
            "random_multiplier": args.random_multiplier,
            "audit": audit,
        },
        "n_lens_with_pairs": len(tl),
        "jackknife_regions": len(centers),
    }
    meta["tangential"] = stack_samples(tl, tr, flags, weights, centers, out, cross=False)

    del tl, tr, flags, weights
    print(
        f"Measuring cross shear for matched subset {args.subset_column} ({args.survey} {args.region})...",
        flush=True,
    )
    tl, tr, flags, weights, _, _, _, _ = run_component(args, rotate=True, centers=centers)
    meta["cross"] = stack_samples(tl, tr, flags, weights, centers, out, cross=True)

    meta["status"] = "complete"
    meta["elapsed_seconds"] = time.time() - start
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(
        f"Completed in {meta['elapsed_seconds']:.1f}s. Saved metadata to {out / 'metadata.json'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
