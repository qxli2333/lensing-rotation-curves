"""Build zero-noise and one noisy Mistele selection on a Perlmutter compute node."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from survey_paths import INPUTS, WORK

import fitsio
import numpy as np
from astropy.cosmology import FlatLambdaCDM

from .geometry import da_coordinates, gaussian_redshifts, lens_candidates, neighbour_counts

PROJECT = WORK
LSS = INPUTS / "lss/BGS_ANY_full.dat.fits"
FS = INPUTS / "fastspecfit"
COSMO = FlatLambdaCDM(H0=70, Om0=0.3)


def log(message):
    print(message, flush=True)


def build_pool(lss_path, fastspec_paths):
    import healpy as hp

    cols = [
        "TARGETID",
        "RA",
        "DEC",
        "Z_not4clus",
        "ZWARN",
        "DELTACHI2",
        "COADD_FIBERSTATUS",
        "SPECTYPE",
        "BGS_TARGET",
        "NTILE",
    ]
    raw = fitsio.read(str(lss_path), columns=cols)
    good = (
        (raw["ZWARN"] == 0)
        & (raw["DELTACHI2"] > 40)
        & (raw["COADD_FIBERSTATUS"] == 0)
        & (np.char.strip(raw["SPECTYPE"].astype(str)) == "GALAXY")
        & np.isfinite(raw["Z_not4clus"])
        & (raw["Z_not4clus"] > 0)
        & np.isfinite(raw["RA"])
        & np.isfinite(raw["DEC"])
        & (raw["DEC"] >= -90)
        & (raw["DEC"] <= 90)
    )
    audit = {"n_lss_reachable": len(raw), "n_reliable_galaxy_spec": int(good.sum())}
    position_ok = (
        np.isfinite(raw["RA"]) & np.isfinite(raw["DEC"]) & (raw["DEC"] >= -90) & (raw["DEC"] <= 90)
    )
    pix = hp.ang2pix(256, raw["RA"][position_ok], raw["DEC"][position_ok], lonlat=True)
    reachable = np.bincount(pix, minlength=hp.nside2npix(256))
    observed = np.bincount(pix[good[position_ok]], minlength=len(reachable))
    availability = np.divide(
        observed, reachable, out=np.zeros(len(reachable), float), where=reachable > 0
    )
    raw = raw[good]
    raw = raw[np.argsort(raw["TARGETID"], kind="stable")]
    if len(np.unique(raw["TARGETID"])) != len(raw):
        raise RuntimeError(
            "BGS_ANY full catalogue has duplicate good TARGETIDs; resolve explicitly"
        )
    out = np.empty(
        len(raw),
        dtype=[
            ("TARGETID", "i8"),
            ("RA", "f8"),
            ("DEC", "f8"),
            ("Z_SPEC", "f8"),
            ("LOGMSTAR", "f8"),
            ("LOGMSTAR_IVAR", "f8"),
            ("NTILE", "i4"),
            ("BGS_TARGET", "i8"),
        ],
    )
    for col in ["TARGETID", "RA", "DEC", "NTILE", "BGS_TARGET"]:
        out[col] = raw[col]
    out["Z_SPEC"] = raw["Z_not4clus"]
    out["LOGMSTAR"], out["LOGMSTAR_IVAR"] = np.nan, np.nan
    del raw
    log(f"BGS reliable spectra: {len(out):,}")
    manifests = []
    for path in fastspec_paths:
        meta = fitsio.read(str(path), ext="METADATA", columns=["TARGETID", "Z"])
        mass = fitsio.read(
            str(path), ext="SPECPHOT", columns=["TARGETID", "LOGMSTAR", "LOGMSTAR_IVAR"]
        )
        order = np.argsort(mass["TARGETID"], kind="stable")
        if len(np.unique(mass["TARGETID"])) != len(mass):
            raise RuntimeError(f"Duplicate SPECPHOT TARGETIDs in {path}")
        ix = np.searchsorted(mass["TARGETID"][order], meta["TARGETID"])
        found = ix < len(mass)
        found[found] &= mass["TARGETID"][order[ix[found]]] == meta["TARGETID"][found]
        meta = meta[found]
        mass = mass[order[ix[found]]]
        ix = np.searchsorted(out["TARGETID"], meta["TARGETID"])
        found = ix < len(out)
        found[found] &= out["TARGETID"][ix[found]] == meta["TARGETID"][found]
        found &= (
            np.isfinite(mass["LOGMSTAR"])
            & (mass["LOGMSTAR"] > 0)
            & np.isfinite(mass["LOGMSTAR_IVAR"])
            & (mass["LOGMSTAR_IVAR"] > 0)
        )
        rows = np.flatnonzero(found)
        coherent = np.abs(meta["Z"][rows] - out["Z_SPEC"][ix[rows]]) < 0.001 * (
            1 + out["Z_SPEC"][ix[rows]]
        )
        conflicts = int(np.count_nonzero(~coherent))
        rows = rows[coherent]
        better = ~np.isfinite(out["LOGMSTAR_IVAR"][ix[rows]]) | (
            mass["LOGMSTAR_IVAR"][rows] > out["LOGMSTAR_IVAR"][ix[rows]]
        )
        rows = rows[better]
        out["LOGMSTAR"][ix[rows]] = mass["LOGMSTAR"][rows]
        out["LOGMSTAR_IVAR"][ix[rows]] = mass["LOGMSTAR_IVAR"][rows]
        manifests.append(
            {
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "mtime_ns": path.stat().st_mtime_ns,
                "n_mass_updates": len(rows),
                "n_spectrum_redshift_conflicts": conflicts,
            }
        )
        log(f"{path.name}: {len(rows):,} mass updates, {conflicts} incompatible spectra")
    valid = np.isfinite(out["LOGMSTAR"]) & (out["LOGMSTAR_IVAR"] > 0)
    audit["n_valid_mass_pool"] = int(valid.sum())
    audit["n_without_valid_mass"] = int((~valid).sum())
    return out[valid], audit, manifests, availability


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lss", type=Path, default=LSS)
    p.add_argument(
        "--fastspecfit",
        nargs="+",
        type=Path,
        default=[FS / f"fastspec-iron-main-bright-nside1-hp{i:02d}.fits" for i in range(12)],
    )
    p.add_argument("--outdir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20261018)
    p.add_argument("--sigma", type=float, default=0.018)
    p.add_argument("--n-jobs", type=int, default=32)
    args = p.parse_args()
    if args.outdir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.outdir}")
    args.outdir.mkdir(parents=True)
    start = time.time()
    pool, audit, manifests, availability = build_pool(args.lss, args.fastspecfit)
    z_noisy = gaussian_redshifts(pool["TARGETID"], pool["Z_SPEC"], seed=args.seed, sigma=args.sigma)
    columns = [
        ("Z_NOISY", "f8"),
        ("CANDIDATE_SPEC", "?"),
        ("CANDIDATE_NOISY", "?"),
        ("N_COMP_SPEC", "i4"),
        ("N_COMP_NOISY", "i4"),
        ("ISOLATED_SPEC", "?"),
        ("ISOLATED_NOISY", "?"),
    ]
    result = np.empty(len(pool), dtype=pool.dtype.descr + columns)
    for col in pool.dtype.names:
        result[col] = pool[col]
    result["Z_NOISY"] = z_noisy
    for label, z in [("SPEC", pool["Z_SPEC"]), ("NOISY", z_noisy)]:
        candidates = lens_candidates(z, pool["LOGMSTAR"])
        xyz = da_coordinates(pool["RA"], pool["DEC"], z, COSMO)
        counts = neighbour_counts(
            pool["TARGETID"], xyz, pool["LOGMSTAR"], candidates, n_jobs=args.n_jobs
        )
        result[f"CANDIDATE_{label}"] = candidates
        result[f"N_COMP_{label}"] = counts
        result[f"ISOLATED_{label}"] = candidates & (counts == 0)
        log(
            f'{label}: {candidates.sum():,} candidates; {result[f"ISOLATED_{label}"].sum():,} isolated'
        )
    spec, noisy = result["ISOLATED_SPEC"], result["ISOLATED_NOISY"]
    common = result["CANDIDATE_SPEC"] & result["CANDIDATE_NOISY"]
    transition = [
        [int(np.count_nonzero(common & (spec == a) & (noisy == b))) for b in (False, True)]
        for a in (False, True)
    ]
    residual = (z_noisy - pool["Z_SPEC"]) / (1 + pool["Z_SPEC"])
    summary = {
        "status": "complete",
        "experiment": "one KiDS-like Gaussian draw on DESI BGS",
        "seed": args.seed,
        "sigma_z_over_1_plus_z": args.sigma,
        "n_realizations": 1,
        "cosmology": {"H0": 70, "Om0": 0.3},
        "isolation": {
            "coordinate": "D_A(z) times unit sky vector",
            "radius_mpc_h70": 4,
            "minimum_neighbour_stellar_mass_ratio": 0.1,
            "self_exclusion": "TARGETID",
        },
        "lens_cut": {
            "zmin_exclusive": 0.1,
            "zmax_exclusive": 0.5,
            "logmass_max_exclusive": 11.1,
            "redshift_cut_uses_each_branch_redshift": True,
            "preselect_group_centrals": False,
        },
        "stellar_mass_policy": "fixed DESI FastSpecFit masses for lenses AND neighbours",
        "neighbour_pool": "all reliable positive-redshift BGS_ANY galaxies with valid matched FastSpecFit mass; no final-lens z or mass cuts; no source-footprint cut",
        "spec_quality": "ZWARN=0, DELTACHI2>40, COADD_FIBERSTATUS=0, SPECTYPE=GALAXY, z>0",
        "nonpositive_draw_policy": "retain for audit, exclude from noisy distance and lens calculations; no clipping/redrawing",
        "completeness": "BGS flux limit and missing spectra remain; no new aperture-depth/boundary cuts",
        "baseline_interpretation": "zero-noise selection on the observed spectroscopic pool, not truth-level physical isolation",
        "audit": audit,
        "n_nonpositive_noisy_z": int((z_noisy <= 0).sum()),
        "normalized_residual_mean": float(residual.mean()),
        "normalized_residual_std": float(residual.std()),
        "n_isolated_spec": int(spec.sum()),
        "n_isolated_noisy": int(noisy.sum()),
        "n_isolated_intersection": int((spec & noisy).sum()),
        "n_noisy_selected_not_spec_selected": int((noisy & ~spec).sum()),
        "n_candidates_both_redshift_windows": int(common.sum()),
        "isolation_transition_common_candidates": {
            "rows": ["spec_nonisolated", "spec_isolated"],
            "columns": ["noisy_nonisolated", "noisy_isolated"],
            "counts": transition,
        },
        "n_entering_redshift_window": int(
            (result["CANDIDATE_NOISY"] & ~result["CANDIDATE_SPEC"]).sum()
        ),
        "n_leaving_redshift_window": int(
            (result["CANDIDATE_SPEC"] & ~result["CANDIDATE_NOISY"]).sum()
        ),
        "pool_targetid_sha256": hashlib.sha256(
            np.asarray(pool["TARGETID"], dtype="<i8").tobytes()
        ).hexdigest(),
        "noisy_z_sha256": hashlib.sha256(np.asarray(z_noisy, dtype="<f8").tobytes()).hexdigest(),
        "inputs": {"lss": str(args.lss), "fastspecfit": manifests},
        "elapsed_seconds": time.time() - start,
    }
    fitsio.write(str(args.outdir / "catalog.fits"), result, extname="PHOTOZ_TEST", clobber=False)
    np.savez_compressed(args.outdir / "bgs_any_availability.npz", nside=256, cspec=availability)
    (args.outdir / "catalog_summary.json").write_text(json.dumps(summary, indent=2))
    log(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
