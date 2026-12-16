"""GGL for the veto-depth Clean-v2 A samples, with one jackknife partition per region."""
from __future__ import annotations

import argparse
import json

import time

from survey_paths import WORK

ROOT = WORK


import fitsio
import numpy as np
from astropy.table import Table
from dsigma.helpers import dsigma_table
from dsigma.jackknife import compute_jackknife_fields
from dsigma.precompute import precompute

import measure_veto_parent as base
from random_subtraction import apply_footprint, measure_and_save

OUT = ROOT / "ggl_clean_vd"
VD_OFFSET, VD_LIMIT = 0.753, 18.5
SAMPLES = [
    "clean1_vd",
    "clean2_vd",
    "clean1_vd_nt4",
    "clean2_vd_nt4",
    "veto1_vd_1mpc",
    "all_veto_vd_1mpc",
    "veto1_vd_2mpc",
    "all_veto_vd_2mpc",
    "clean1_vd_b",
    "clean1_vd_c",
]
NT4 = ("clean1_vd_nt4", "clean2_vd_nt4")
# Catalogue counts inside each source footprint, from the validated footprint
# assignment of clean_cut_check (per_lens_{1,2}mpc.npy and counts_parent.npz).
EXPECTED = {
    "ngc": dict(
        clean1_vd=55209,
        clean2_vd=27555,
        clean1_vd_nt4=10593,
        clean2_vd_nt4=5200,
        veto1_vd_1mpc=24632,
        all_veto_vd_1mpc=48787,
        veto1_vd_2mpc=21660,
        all_veto_vd_2mpc=77377,
    ),
    "sgc": dict(
        clean1_vd=6170,
        clean2_vd=3201,
        clean1_vd_nt4=1009,
        clean2_vd_nt4=502,
        veto1_vd_1mpc=2732,
        all_veto_vd_1mpc=5186,
        veto1_vd_2mpc=2448,
        all_veto_vd_2mpc=8254,
    ),
    "desy3": dict(
        clean1_vd=4839,
        clean2_vd=2421,
        clean1_vd_nt4=758,
        clean2_vd_nt4=364,
        veto1_vd_1mpc=2149,
        all_veto_vd_1mpc=4153,
        veto1_vd_2mpc=1901,
        all_veto_vd_2mpc=6645,
    ),
}
ESTIMATOR = dict(
    photo_z_dilution_correction=False,
    boost_correction=False,
    scalar_shear_response_correction=False,
    matrix_shear_response_correction=True,
    shear_responsivity_correction=False,
    selection_bias_correction=False,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--survey", choices=["decade", "desy3"], required=True)
    p.add_argument("--region", choices=["ngc", "sgc", "desy3"], required=True)
    p.add_argument("--n-jackknife", type=int, default=64)
    p.add_argument("--n-jobs", type=int, default=128)
    p.add_argument("--random-multiplier", type=float, default=5)
    p.add_argument(
        "--check-only",
        action="store_true",
        help="Build the samples, check the counts and stop before any GGL",
    )
    p.add_argument(
        "--centers-only",
        action="store_true",
        help="Compute and save the jackknife centres from the union of all samples, then stop",
    )
    p.add_argument(
        "--samples",
        type=str,
        default=None,
        help="Comma-separated subset; requires --part and an existing centres file",
    )
    p.add_argument(
        "--part",
        type=str,
        default=None,
        help="Write metadata_part_<part>.json instead of metadata.json",
    )
    return p.parse_args()


def source(args, rotate):
    if args.survey == "decade":
        import measure_decade as mod
    else:
        import measure_des_y3 as mod
    return mod.source(args.region, rotate=rotate)


def read_lenses(region, footprint):
    cols = [
        "TARGETID",
        "RA",
        "DEC",
        "Z",
        "MAG_Z",
        "NTILE",
        "BRIGHT",
        "clean_v2_a_1mpc",
        "clean_v2_a_2mpc",
        "clean_v2_b_1mpc",
        "clean_v2_c_1mpc",
        "n_spec_veto_1mpc",
        "n_spec_veto_2mpc",
        "f_img_1mpc",
        "f_bound_1mpc",
        "f_img_2mpc",
        "f_bound_2mpc",
    ]
    raw = fitsio.read(str(base.MASTER_PATH), columns=cols)
    raw = apply_footprint(raw, footprint)
    z = np.asarray(raw["Z"], float)
    vd = np.asarray(raw["MAG_Z"], float) + VD_OFFSET <= VD_LIMIT
    nt4 = np.asarray(raw["NTILE"], int) >= 4
    zok = (z >= 0.05) & (z <= 0.50)
    cand = {}
    for ap in ("1mpc", "2mpc"):
        cand[ap] = (
            np.asarray(raw["BRIGHT"], bool)
            & (np.asarray(raw["NTILE"], int) >= 3)
            & zok
            & (raw[f"f_img_{ap}"] >= 0.95)
            & (raw[f"f_bound_{ap}"] >= 0.85)
        )
        clean = np.asarray(raw[f"clean_v2_a_{ap}"], bool)
        rebuilt = cand[ap] & (raw[f"n_spec_veto_{ap}"] == 0)
        if not np.array_equal(clean, rebuilt):
            raise RuntimeError(
                f"{ap}: clean_v2_a is not cand & n_spec_veto==0 "
                f"({np.count_nonzero(clean != rebuilt)} differ)"
            )
    flags = {
        "clean1_vd": np.asarray(raw["clean_v2_a_1mpc"], bool) & vd,
        "clean2_vd": np.asarray(raw["clean_v2_a_2mpc"], bool) & vd,
        "veto1_vd_1mpc": cand["1mpc"] & (raw["n_spec_veto_1mpc"] == 1) & vd,
        "all_veto_vd_1mpc": cand["1mpc"] & (raw["n_spec_veto_1mpc"] > 0) & vd,
        "veto1_vd_2mpc": cand["2mpc"] & (raw["n_spec_veto_2mpc"] == 1) & vd,
        "all_veto_vd_2mpc": cand["2mpc"] & (raw["n_spec_veto_2mpc"] > 0) & vd,
        "clean1_vd_b": np.asarray(raw["clean_v2_b_1mpc"], bool) & vd,
        "clean1_vd_c": np.asarray(raw["clean_v2_c_1mpc"], bool) & vd,
    }
    flags["clean1_vd_nt4"] = flags["clean1_vd"] & nt4
    flags["clean2_vd_nt4"] = flags["clean2_vd"] & nt4
    flags = {name: flags[name] for name in SAMPLES}
    counts = {name: int(flag.sum()) for name, flag in flags.items()}
    bad = {name: (counts[name], n) for name, n in EXPECTED[region].items() if counts[name] != n}
    print("catalogue counts in footprint:", json.dumps(counts), flush=True)
    if bad:
        raise RuntimeError(f"count mismatch (found, expected): {bad}")

    keep = np.logical_or.reduce(list(flags.values()))
    raw = raw[keep]
    flags = {name: flag[keep] for name, flag in flags.items()}
    table = Table()
    table["TARGETID"] = raw["TARGETID"]
    table["ra"] = raw["RA"]
    table["dec"] = raw["DEC"]
    table["z"] = raw["Z"]
    table["w_sys"] = np.ones(len(raw), dtype="f4")
    lens = dsigma_table(table, "lens", ra="ra", dec="dec", z="z", w_sys="w_sys", verbose=False)
    return lens, flags, counts


def run_component(args, rotate, centers_path, names):
    ts, tn, footprint, sinfo = source(args, rotate)
    tl, flags, catalogue_counts = read_lenses(args.region, footprint)
    if args.check_only:
        return None
    edges = np.geomspace(0.05, 5.0, 21)
    kw = dict(
        cosmology=base.COSMO,
        comoving=False,
        lens_source_cut=0.2,
        table_n=tn,
        progress_bar=False,
        nside=256,
        n_jobs=args.n_jobs,
    )
    if args.centers_only:
        precompute(tl, ts, edges, **kw)
        tl = tl[np.sum(np.asarray(tl["sum 1"]), axis=1) > 0]
        np.random.seed(919)
        centers = compute_jackknife_fields(
            tl,
            min(args.n_jackknife, max(3, len(tl) // 20)),
            weights=np.sum(np.asarray(tl["sum 1"]), axis=1),
            distance_threshold=10.0,
        )
        np.save(centers_path, centers)
        print(f"saved {len(centers)} centres from {len(tl)} source-paired union lenses", flush=True)
        return None
    if names != SAMPLES:
        keep = np.logical_or.reduce([flags[name] for name in names])
        tl = tl[keep]
        flags = {name: flags[name][keep] for name in names}

    requested = {name: int(np.ceil(args.random_multiplier * flags[name].sum())) for name in names}
    main = [name for name in names if name not in NT4]
    nt4 = [name for name in names if name in NT4]
    tr, audit = {}, {}
    if main:
        tr, audit = base.sample_randoms_ntile(
            base.RANDOM,
            footprint,
            tl,
            {n: flags[n] for n in main},
            {n: requested[n] for n in main},
            ntile_min=3,
            seed=920,
        )
    if nt4:
        tr4, audit4 = base.sample_randoms_ntile(
            base.RANDOM,
            footprint,
            tl,
            {n: flags[n] for n in nt4},
            {n: requested[n] for n in nt4},
            ntile_min=4,
            seed=924,
        )
        tr.update(tr4)
        audit.update({name: {**value, "ntile_min": 4} for name, value in audit4.items()})

    precompute(tl, ts, edges, **kw)
    for table in tr.values():
        if table is not None:
            precompute(table, ts, edges, **kw)

    has_sources = np.sum(np.asarray(tl["sum 1"]), axis=1) > 0
    tl = tl[has_sources]
    flags = {name: flag[has_sources] for name, flag in flags.items()}
    tr = {
        name: (None if t is None else t[np.sum(np.asarray(t["sum 1"]), axis=1) > 0])
        for name, t in tr.items()
    }

    if centers_path.exists():
        centers = np.load(centers_path)
        compute_jackknife_fields(tl, centers)
        centers_origin = "loaded"
    else:
        np.random.seed(919)
        centers = compute_jackknife_fields(
            tl,
            min(args.n_jackknife, max(3, len(tl) // 20)),
            weights=np.sum(np.asarray(tl["sum 1"]), axis=1),
            distance_threshold=10.0,
        )
        np.save(centers_path, centers)
        centers_origin = "computed from the union of all samples"
    for table in tr.values():
        if table is not None:
            compute_jackknife_fields(table, centers)

    fields = np.arange(len(centers))
    stem = "cross_sigma" if rotate else "delta_sigma"
    products = {}
    for name in names:
        q = flags[name]
        occupied = np.unique(np.asarray(tl["field_jk"])[q])
        products[name] = {
            "n_catalogue": catalogue_counts[name],
            "n": int(q.sum()),
            "n_jackknife_fields_occupied": int(len(occupied)),
            **measure_and_save(tl[q], tr[name], fields, ESTIMATOR, OUT / args.region / name, stem),
        }
        print(
            f'{stem} {name}: {products[name]["n"]} lenses, ' f"{len(occupied)} occupied fields",
            flush=True,
        )
    return {
        "component": "cross" if rotate else "tangential",
        "n_jackknife": len(centers),
        "centers_file": str(centers_path),
        "centers_origin": centers_origin,
        "source_info": sinfo,
        "random_audit": audit,
        "products": products,
    }


def main():
    args = parse_args()
    if (args.survey == "desy3") != (args.region == "desy3"):
        raise ValueError("survey and region disagree")
    region_dir = OUT / args.region
    names = (
        SAMPLES
        if args.samples is None
        else [x.strip() for x in args.samples.split(",") if x.strip()]
    )
    if set(names) - set(SAMPLES):
        raise ValueError(f"unknown samples {sorted(set(names) - set(SAMPLES))}")
    if names != SAMPLES and args.part is None:
        raise ValueError("a sample subset needs --part")
    meta_path = region_dir / (
        "metadata.json" if args.part is None else f"metadata_part_{args.part}.json"
    )
    if meta_path.exists() and not args.check_only:
        raise FileExistsError(f"{meta_path} exists; refusing to overwrite a finished region")
    if (region_dir / "metadata.json").exists() and args.part is not None:
        raise FileExistsError("the region is already complete")
    region_dir.mkdir(parents=True, exist_ok=True)
    centers_path = region_dir / "jackknife_centers.npy"
    if args.centers_only and centers_path.exists():
        raise FileExistsError(f"{centers_path} exists")
    if args.part is not None and not centers_path.exists():
        raise FileNotFoundError(
            "a partial run must load the region centres; run --centers-only first"
        )
    t0 = time.time()
    tangential = run_component(args, False, centers_path, names)
    if args.check_only or args.centers_only:
        print(f"finished in {time.time() - t0:.1f}s", flush=True)
        return
    cross = run_component(args, True, centers_path, names)
    summary = {
        "timestamp": time.time(),
        "elapsed_seconds": time.time() - t0,
        "survey": args.survey,
        "region": args.region,
        "veto_depth_cut": f"MAG_Z + {VD_OFFSET} <= {VD_LIMIT}",
        "samples": names,
        "tangential": tangential,
        "cross": cross,
    }
    meta_path.write_text(json.dumps(summary, indent=2))
    print(f"Completed in {time.time() - t0:.1f}s; metadata in {meta_path}", flush=True)


if __name__ == "__main__":
    main()
