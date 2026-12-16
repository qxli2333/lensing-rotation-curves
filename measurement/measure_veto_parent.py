"""Measure weak lensing shear profiles for Clean v2 isolated lens samples using dsigma."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from survey_paths import INPUTS, WORK

import fitsio
import healpy as hp
import numpy as np
from astropy.cosmology import FlatLambdaCDM
from astropy.table import Table
from dsigma.helpers import dsigma_table
from dsigma.jackknife import compute_jackknife_fields
from dsigma.precompute import precompute

from random_subtraction import apply_footprint, measure_and_save

ROOT = WORK
MASTER_PATH = ROOT / "clean_v2_feasibility" / "clean_v2_master_catalog.fits"
COMPLETENESS_PATH = ROOT / "completeness_nside256.npz"
RANDOM = str(INPUTS / "lss/BGS_ANY_0_full.ran.fits")
COSMO = FlatLambdaCDM(H0=70.0, Om0=0.3)

SAMPLES = [
    "clean1_v2",
    "clean1_v2_z04",
    "clean2_v2",
    "clean2_v2_z04",
    "clean1_v2_b",
    "clean1_v2_c",
    "clean1_v2_nozsrc1",
    "clean1_v2_lowz",
    "veto1_1mpc",
    "all_veto_1mpc",
    "veto1_2mpc",
    "all_veto_2mpc",
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--survey", choices=["decade", "desy3"], required=True)
    parser.add_argument("--region", choices=["ngc", "sgc", "desy3"], required=True)
    parser.add_argument("--lens-file", type=Path, default=MASTER_PATH)
    parser.add_argument("--max-lenses", type=int)
    parser.add_argument("--n-jackknife", type=int, default=64)
    parser.add_argument("--n-jobs", type=int, default=32)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--n-random", type=int)
    group.add_argument("--random-multiplier", type=float)
    group.add_argument("--no-random", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "ggl_clean_v2")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--samples", type=str, help="Comma-separated subset of sample names (default: all)"
    )
    return parser.parse_args()


def read_lenses(args, footprint, sample_names):
    cols = [
        "TARGETID",
        "RA",
        "DEC",
        "Z",
        "NTILE",
        "BRIGHT",
        "clean_v2_a_1mpc",
        "clean_v2_b_1mpc",
        "clean_v2_c_1mpc",
        "clean_v2_a_nozsrc1_1mpc",
        "clean_v2_a_2mpc",
        "clean_v2_b_2mpc",
        "clean_v2_c_2mpc",
        "clean_v2_a_nozsrc1_2mpc",
        "n_spec_veto_1mpc",
        "n_spec_veto_2mpc",
        "f_img_1mpc",
        "f_bound_1mpc",
        "f_img_2mpc",
        "f_bound_2mpc",
    ]
    raw = fitsio.read(str(args.lens_file), columns=cols)
    raw = apply_footprint(raw, footprint)
    z = raw["Z"]
    cand1 = (
        raw["BRIGHT"]
        & (raw["NTILE"] >= 3)
        & (z >= 0.05)
        & (raw["f_img_1mpc"] >= 0.95)
        & (raw["f_bound_1mpc"] >= 0.85)
    )
    cand2 = (
        raw["BRIGHT"]
        & (raw["NTILE"] >= 3)
        & (z >= 0.05)
        & (raw["f_img_2mpc"] >= 0.95)
        & (raw["f_bound_2mpc"] >= 0.85)
    )

    flags = {
        "clean1_v2": np.asarray(raw["clean_v2_a_1mpc"], bool),
        "clean1_v2_z04": np.asarray(raw["clean_v2_a_1mpc"] & (z <= 0.40), bool),
        "clean2_v2": np.asarray(raw["clean_v2_a_2mpc"], bool),
        "clean2_v2_z04": np.asarray(raw["clean_v2_a_2mpc"] & (z <= 0.40), bool),
        "clean1_v2_b": np.asarray(raw["clean_v2_b_1mpc"], bool),
        "clean1_v2_c": np.asarray(raw["clean_v2_c_1mpc"], bool),
        "clean1_v2_nozsrc1": np.asarray(raw["clean_v2_a_nozsrc1_1mpc"], bool),
        "clean1_v2_lowz": np.asarray(raw["clean_v2_a_1mpc"] & (z < 0.10), bool),
        "veto1_1mpc": np.asarray(cand1 & (raw["n_spec_veto_1mpc"] == 1), bool),
        "all_veto_1mpc": np.asarray(cand1 & (raw["n_spec_veto_1mpc"] > 0), bool),
        "veto1_2mpc": np.asarray(cand2 & (raw["n_spec_veto_2mpc"] == 1), bool),
        "all_veto_2mpc": np.asarray(cand2 & (raw["n_spec_veto_2mpc"] > 0), bool),
    }
    keep = np.logical_or.reduce([flags[name] for name in sample_names])
    raw = raw[keep]
    flags = {name: flags[name][keep] for name in sample_names}
    if args.max_lenses and len(raw) > args.max_lenses:
        rng = np.random.default_rng(917)
        take = np.sort(rng.choice(len(raw), args.max_lenses, replace=False))
        raw = raw[take]
        flags = {name: flag[take] for name, flag in flags.items()}

    table = Table()
    table["TARGETID"] = raw["TARGETID"]
    table["ra"] = raw["RA"]
    table["dec"] = raw["DEC"]
    table["z"] = raw["Z"]
    table["w_sys"] = np.ones(len(raw), dtype="f4")
    lens = dsigma_table(table, "lens", ra="ra", dec="dec", z="z", w_sys="w_sys", verbose=False)
    return lens, flags, raw


def sample_randoms_ntile(
    random_path,
    footprint,
    lens,
    flags,
    counts,
    completeness_path=COMPLETENESS_PATH,
    ntile_min=3,
    seed=920,
    nside=256,
):
    """Draw randoms with the v2 angular selection and match every sample's n(z).

    BGS randoms reproduce the target/imaging selection and the NTILE cut.  The
    random weight additionally follows the smoothed, pixel-level BGS good-z
    fraction, as required by plan section 5-G, because a v2 lens must have a
    usable spectroscopic redshift.  This keeps random subtraction from treating
    low spectroscopic-availability pixels as if they contributed the same lens
    density as high-availability pixels.
    """
    requested = {name: int(counts[name]) for name in flags}
    if max(requested.values(), default=0) <= 0:
        return {name: None for name in flags}, {}

    random_path = Path(random_path)
    candidates = [random_path]
    if "_0_full.ran.fits" in random_path.name:
        candidates = sorted(
            random_path.parent.glob(
                random_path.name.replace("_0_full.ran.fits", "_*_full.ran.fits")
            )
        )

    accepted = []
    maximum = max(requested.values())
    for candidate in candidates:
        chunk = fitsio.read(candidate, columns=["RA", "DEC", "NTILE"])
        chunk = chunk[chunk["NTILE"] >= ntile_min]
        chunk = apply_footprint(chunk, footprint, nside=nside)
        accepted.append(chunk[["RA", "DEC"]])
        if sum(len(part) for part in accepted) >= maximum:
            break

    if not accepted:
        raise FileNotFoundError(f"No random catalogues found for {random_path}")
    positions = np.concatenate(accepted)
    if len(positions) < maximum:
        raise ValueError(
            f"Random catalogues provide {len(positions)} footprint points; {maximum} required"
        )

    rng = np.random.default_rng(seed)
    if len(positions) > maximum:
        positions = positions[rng.choice(len(positions), maximum, replace=False)]

    comp = np.load(completeness_path)
    comp_nside = int(comp["nside"])
    cspec = np.asarray(comp["cspec"], float)
    result, audit = {}, {}
    for index, name in enumerate(flags):
        n_req = requested[name]
        sample_positions = positions[: min(n_req, len(positions))]
        if len(sample_positions) == 0:
            result[name] = None
            audit[name] = {"n_random_input": 0}
            continue

        selected = np.asarray(flags[name], bool)
        z = np.asarray(lens["z"][selected], float)
        good = np.isfinite(z)
        if not np.any(good):
            raise ValueError(f"{name}: no finite-z lenses for random n(z)")
        z = z[good]

        srng = np.random.default_rng(seed + 2000 + index)
        random_z = z[srng.choice(len(z), len(sample_positions), replace=True)]

        raw = Table()
        raw["ra"] = sample_positions["RA"]
        raw["dec"] = sample_positions["DEC"]
        raw["z"] = random_z
        pix = np.asarray(hp.ang2pix(comp_nside, raw["ra"], raw["dec"], lonlat=True), int)
        spec_weight = np.asarray(cspec[pix], float)
        spec_weight[~np.isfinite(spec_weight)] = 0.0
        spec_weight = np.clip(spec_weight, 0.0, 1.0)
        raw["w_sys"] = spec_weight.astype("f4")
        result[name] = dsigma_table(
            raw, "lens", ra="ra", dec="dec", z="z", w_sys="w_sys", verbose=False
        )

        audit[name] = {
            "n_lens": int(selected.sum()),
            "n_random_requested": n_req,
            "n_random_input": len(raw),
            "lens_mean_z": float(np.mean(z)),
            "random_mean_z": float(np.mean(random_z)),
            "spectroscopic_availability_map": str(completeness_path),
            "spectroscopic_availability_nside": comp_nside,
            "random_mean_spectroscopic_availability": float(np.mean(spec_weight)),
            "random_min_spectroscopic_availability": float(np.min(spec_weight)),
            "random_zero_weight_count": int(np.count_nonzero(spec_weight == 0)),
        }
    return result, audit


def run_component(args, sample_names, rotate=False, centers=None):
    if args.survey == "decade":
        import measure_decade as src_mod

        ts, tn, footprint, sinfo = src_mod.source(args.region, rotate=rotate)
    else:
        import measure_des_y3 as src_mod

        ts, tn, footprint, sinfo = src_mod.source(args.region, rotate=rotate)

    tl, flags, lraw = read_lenses(args, footprint, sample_names)

    counts = {
        name: (
            0
            if args.no_random
            else args.n_random
            if args.n_random is not None
            else int(np.ceil(args.random_multiplier * np.count_nonzero(flags[name])))
        )
        for name in sample_names
    }

    tr = {name: None for name in sample_names}
    random_audit = {}
    if not args.no_random:
        tr, random_audit = sample_randoms_ntile(RANDOM, footprint, tl, flags, counts)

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
    for name, table in tr.items():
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

    has_sources = np.sum(np.asarray(tl["sum 1"]), axis=1) > 0
    tl = tl[has_sources]
    flags = {k: v[has_sources] for k, v in flags.items()}
    tr = {
        k: (None if v is None else v[np.sum(np.asarray(v["sum 1"]), axis=1) > 0])
        for k, v in tr.items()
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

    for table in tr.values():
        if table is not None:
            compute_jackknife_fields(table, centers)

    estimator = dict(
        photo_z_dilution_correction=False,
        boost_correction=False,
        scalar_shear_response_correction=False,
        matrix_shear_response_correction=True,
        shear_responsivity_correction=False,
        selection_bias_correction=False,
    )
    products = {}
    fields = np.arange(len(centers))
    out_dir = args.output_dir / args.region
    stem = "cross_sigma" if rotate else "delta_sigma"

    for name in sample_names:
        q = flags[name]
        x = tl[q]
        d = out_dir / name
        products[name] = {
            "n": int(q.sum()),
            **measure_and_save(x, tr[name], fields, estimator, d, stem),
        }

    meta = {
        "survey": args.survey,
        "region": args.region,
        "component": "cross" if rotate else "tangential",
        "n_jackknife": len(centers),
        "source_info": sinfo,
        "random_audit": random_audit,
        "products": products,
    }
    return meta, centers


def main():
    args = parse_args()
    sample_names = (
        SAMPLES if not args.samples else [x.strip() for x in args.samples.split(",") if x.strip()]
    )
    unknown = sorted(set(sample_names) - set(SAMPLES))
    if unknown:
        raise ValueError(f"Unknown samples: {unknown}")
    t0 = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_dir = args.output_dir / args.region
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"=== Measuring tangential shear for Clean v2 ({args.survey} {args.region}) ===", flush=True
    )
    tangential_meta, centers = run_component(args, sample_names, rotate=False, centers=None)

    print(f"=== Measuring cross shear for Clean v2 ({args.survey} {args.region}) ===", flush=True)
    cross_meta, _ = run_component(args, sample_names, rotate=True, centers=centers)

    summary = {
        "timestamp": time.time(),
        "elapsed_seconds": time.time() - t0,
        "survey": args.survey,
        "region": args.region,
        "tangential": tangential_meta,
        "cross": cross_meta,
    }
    meta_path = out_dir / "metadata.json"
    if meta_path.exists() and args.samples:
        previous = json.loads(meta_path.read_text())
        for component in ("tangential", "cross"):
            previous[component]["products"].update(summary[component]["products"])
            previous[component]["random_audit"].update(summary[component]["random_audit"])
        previous["timestamp"] = summary["timestamp"]
        previous["elapsed_seconds"] = (
            previous.get("elapsed_seconds", 0) + summary["elapsed_seconds"]
        )
        summary = previous
    meta_path.write_text(json.dumps(summary, indent=2))
    print(f"Completed in {time.time() - t0:.1f}s. Saved metadata to {meta_path}", flush=True)


if __name__ == "__main__":
    main()
