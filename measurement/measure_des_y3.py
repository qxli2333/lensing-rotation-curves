"""Measure des y3."""
import argparse, json, time
from pathlib import Path
from survey_paths import INPUTS, WORK
import fitsio, numpy as np
from astropy.cosmology import FlatLambdaCDM
from astropy.table import Table
from dsigma.helpers import dsigma_table
from dsigma.precompute import precompute
from dsigma.jackknife import compute_jackknife_fields

from random_subtraction import apply_footprint, measure_and_save, sample_randoms, source_footprint

ROOT = WORK
SRC = INPUTS / "sources/desy3"
NZ = INPUTS / "redshifts/desiy3"
COSMO = FlatLambdaCDM(H0=70, Om0=0.3)
SAMPLES = ["LOW30", "MIDDLE40", "HIGH30", "CLEAN1", "CLEAN2"]
RANDOM = str(INPUTS / "lss/BGS_BRIGHT_0_full.ran.fits")


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--region", choices=["desy3"], default="desy3")
    p.add_argument("--max-lenses", type=int)
    p.add_argument("--n-jackknife", type=int, default=64)
    p.add_argument("--n-jobs", type=int, default=32)
    r = p.add_mutually_exclusive_group(required=True)
    r.add_argument("--n-random", type=int, help="absolute random count per sample")
    r.add_argument("--random-multiplier", type=float, help="random count divided by lens count")
    r.add_argument("--no-random", action="store_true")
    p.add_argument("--output-dir", type=Path, default=ROOT / "ggl")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    if a.n_random is not None and a.n_random <= 0:
        p.error("--n-random must be positive")
    if a.random_multiplier is not None and a.random_multiplier <= 0:
        p.error("--random-multiplier must be positive")
    return a


def source(region, rotate=False):
    a = fitsio.read(
        str(SRC / "desy3_cat.fits"),
        columns=[
            "RA",
            "Dec",
            "e1",
            "e2",
            "wei",
            "tombin",
            "R11",
            "R22",
            "mask",
            "mask_1m",
            "mask_1p",
            "mask_2m",
            "mask_2p",
            "wei_1m",
            "wei_1p",
            "wei_2m",
            "wei_2p",
            "tombin_1m",
            "tombin_1p",
            "tombin_2m",
            "tombin_2p",
        ],
    )
    good = (
        np.isfinite(a["e1"])
        & np.isfinite(a["e2"])
        & (a["wei"] > 0)
        & np.isin(a["tombin"], [0, 1, 2, 3])
        & (a["mask"] == 1)
    )
    # Add the tomographic metacal selection response to the object shear response.
    rsel = np.zeros((4, 2))
    for b in range(4):
        for j, (ep, em, wp, wm, tp, tm, mp, mm) in enumerate(
            [
                ("e1", "e1", "wei_1p", "wei_1m", "tombin_1p", "tombin_1m", "mask_1p", "mask_1m"),
                ("e2", "e2", "wei_2p", "wei_2m", "tombin_2p", "tombin_2m", "mask_2p", "mask_2m"),
            ]
        ):
            qp = (a[mp] == 1) & (a[tp] == b) & (a[wp] > 0)
            qm = (a[mm] == 1) & (a[tm] == b) & (a[wm] > 0)
            rsel[b, j] = (
                np.average(a[ep][qp], weights=a[wp][qp]) - np.average(a[em][qm], weights=a[wm][qm])
            ) / 0.02
    a["R11"] += rsel[a["tombin"], 0]
    a["R22"] += rsel[a["tombin"], 1]
    a = a[good]
    if rotate:
        e1 = a["e1"].copy()
        a["e1"] = -a["e2"]
        a["e2"] = e1
        r = a["R11"].copy()
        a["R11"] = a["R22"]
        a["R22"] = r
    raw = Table(a)
    ts = dsigma_table(
        raw,
        "source",
        ra="RA",
        dec="Dec",
        e_1="e1",
        e_2="e2",
        w="wei",
        z_bin="tombin",
        R_11="R11",
        R_12=0.0,
        R_21=0.0,
        R_22="R22",
        z=np.nan,
        e_2_convention="standard",
        verbose=False,
    )
    grids = []
    dist = []
    for i in range(1, 5):
        d = np.loadtxt(NZ / f"pzwei_sources_desy3_tom{i}_zmax3.dat", skiprows=1)
        grids.append(d[:, 0])
        dist.append(d[:, 1])
    tn = Table()
    tn["z"] = grids[0]
    tn["n"] = np.column_stack(dist)
    means = np.array([np.trapezoid(g * n, g) / np.trapezoid(n, g) for g, n in zip(grids, dist)])
    ts["z"] = means[np.asarray(ts["z_bin"], int)]
    footprint, floor = source_footprint(a["RA"], a["Dec"])
    maps = np.load(ROOT / "completeness_nside256.npz")
    footprint &= ~maps["decade_geom"]
    return (
        ts,
        tn,
        footprint,
        {
            "n_source": len(ts),
            "mean_z": means.tolist(),
            "selection_response_by_tomobin": rsel.tolist(),
            "response_convention": "R11/R22 shear response plus tomographic metacal selection response",
            "footprint_source_density_floor": floor,
            "footprint_excludes_decade_overlap": True,
        },
    )


def lenses(limit, footprint):
    cols = [
        "TARGETID",
        "RA",
        "DEC",
        "Z",
        "environment_sample",
        "strict_clean_1mpc",
        "strict_clean_2mpc",
        "LENS_WEIGHT_MATCH",
    ]
    a = fitsio.read(str(ROOT / "lens_environment_analysis.fits"), columns=cols)
    keep = a["environment_sample"] != "INCOMPLETE"
    a = apply_footprint(a[keep], footprint)
    if limit and len(a) > limit:
        rng = np.random.default_rng(917)
        a = a[np.sort(rng.choice(len(a), limit, replace=False))]
    t = Table()
    t["TARGETID"] = a["TARGETID"]
    t["ra"] = a["RA"]
    t["dec"] = a["DEC"]
    t["z"] = a["Z"]
    t["w_sys"] = a["LENS_WEIGHT_MATCH"]
    tl = dsigma_table(t, "lens", ra="ra", dec="dec", z="z", w_sys="w_sys", verbose=False)
    flags = {
        "LOW30": a["environment_sample"] == "LOW30",
        "MIDDLE40": a["environment_sample"] == "MIDDLE40",
        "HIGH30": a["environment_sample"] == "HIGH30",
        "CLEAN1": a["strict_clean_1mpc"],
        "CLEAN2": a["strict_clean_2mpc"],
    }
    return tl, flags, a


def stack_with_replicates(tl, tr, flags, centers, out, cross=False):
    est = dict(
        photo_z_dilution_correction=False,
        boost_correction=False,
        scalar_shear_response_correction=False,
        matrix_shear_response_correction=True,
        shear_responsivity_correction=False,
        selection_bias_correction=False,
    )
    products = {}
    fields = np.arange(len(centers))
    for name in SAMPLES:
        q = flags[name]
        x = tl[q]
        d = out / name.lower()
        stem = "cross_sigma" if cross else "delta_sigma"
        products[name] = {"n": int(q.sum()), **measure_and_save(x, tr[name], fields, est, d, stem)}
    return products


def run_component(a, rotate, centers=None):
    ts, tn, footprint, sinfo = source(a.region, rotate=rotate)
    tl, flags, lraw = lenses(a.max_lenses, footprint)
    weights = {name: np.asarray(lraw["LENS_WEIGHT_MATCH"], float) for name in SAMPLES}
    tr = {name: None for name in SAMPLES}
    random_audit = {}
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
    if not a.no_random:
        tr, random_audit = sample_randoms(RANDOM, footprint, lraw, flags, weights, counts)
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
                n_jobs=a.n_jobs,
            )
    has = np.sum(np.asarray(tl["sum 1"]), axis=1) > 0
    tl = tl[has]
    flags = {k: v[has] for k, v in flags.items()}
    tr = {
        k: (None if v is None else v[np.sum(np.asarray(v["sum 1"]), axis=1) > 0])
        for k, v in tr.items()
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
    for table in tr.values():
        if table is not None:
            compute_jackknife_fields(table, centers)
    return tl, tr, flags, centers, edges, sinfo, random_audit


def main():
    a = args()
    start = time.time()
    out = a.output_dir / a.region
    out.mkdir(parents=True, exist_ok=True)
    tl, tr, flags, centers, edges, sinfo, random_audit = run_component(a, False)
    meta = {
        "status": "running",
        "region": a.region,
        "physical": True,
        "cosmology": "FlatLambdaCDM H0=70 Om0=0.3",
        "rp_edges_mpc_h70": edges.tolist(),
        "lens_source_cut": 0.2,
        "matrix_response_only": True,
        "random_subtraction": not a.no_random,
        "source": sinfo,
        "random_catalogue": {
            "per_sample_redshift_matching": True,
            "same_footprint_as_lenses_and_sources": True,
            "random_multiplier": a.random_multiplier,
            "absolute_override": a.n_random,
            "audit": random_audit,
        },
        "n_lens_with_pairs": len(tl),
        "n_random_with_pairs": {k: 0 if v is None else len(v) for k, v in tr.items()},
        "jackknife_regions": len(centers),
    }
    meta["tangential"] = stack_with_replicates(tl, tr, flags, centers, out, False)
    del tl, tr, flags
    tl, tr, flags, _, _, _, _ = run_component(a, True, centers)
    meta["cross"] = stack_with_replicates(tl, tr, flags, centers, out, True)
    meta["status"] = "complete"
    meta["elapsed_seconds"] = time.time() - start
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
