"""Shared random-catalogue and jackknife-output helpers for GGL measurements."""
from pathlib import Path

import fitsio
import healpy as hp
import numpy as np
from astropy.table import Table
from dsigma.helpers import dsigma_table
from dsigma.stacking import excess_surface_density


def source_footprint(ra, dec, nside=256, relative_floor=0.05, absolute_floor=100):
    """Reproduce the source-density footprint cut for one source catalogue/region."""
    pix = hp.ang2pix(nside, ra, dec, lonlat=True)
    counts = np.bincount(pix, minlength=hp.nside2npix(nside))
    positive = counts[counts > 0]
    floor = max(float(absolute_floor), float(np.median(positive)) * relative_floor)
    return counts >= floor, floor


def apply_footprint(table, footprint, nside=256, ra="RA", dec="DEC"):
    pix = hp.ang2pix(nside, table[ra], table[dec], lonlat=True)
    return table[footprint[pix]]


def sample_randoms(
    random_path, footprint, lens, flags, weights, n, seed=920, nside=256, z_column="Z"
):
    """Build one random table per sample with that sample's weighted lens n(z)."""
    requested = (
        {name: int(n[name]) for name in flags}
        if isinstance(n, dict)
        else {name: int(n) for name in flags}
    )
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
        chunk = fitsio.read(candidate, columns=["RA", "DEC"])
        chunk = apply_footprint(chunk, footprint, nside=nside)
        accepted.append(chunk)
        if sum(len(part) for part in accepted) >= maximum:
            break
    if not accepted:
        raise FileNotFoundError(f"No random catalogues found for {random_path}")
    positions = np.concatenate(accepted)
    if len(positions) < maximum:
        raise ValueError(
            f"Random catalogues provide {len(positions)} footprint points; "
            f"{maximum} are required"
        )
    rng = np.random.default_rng(seed)
    if len(positions) > maximum:
        positions = positions[rng.choice(len(positions), maximum, replace=False)]
    result, audit = {}, {}
    for index, name in enumerate(flags):
        sample_positions = positions[: min(requested[name], len(positions))]
        if len(sample_positions) == 0:
            result[name] = None
            audit[name] = {"n_random_input": 0}
            continue
        selected = np.asarray(flags[name], bool)
        z = np.asarray(lens[z_column][selected], float)
        w = np.asarray(weights[name][selected], float)
        good = np.isfinite(z) & np.isfinite(w) & (w > 0)
        if not np.any(good):
            raise ValueError(f"{name}: no finite positive-weight lenses for random n(z)")
        z, w = z[good], w[good]
        probability = w / w.sum()
        # Separate streams keep every sample reproducible if the sample list changes later.
        srng = np.random.default_rng(seed + 1000 + index)
        random_z = z[srng.choice(len(z), len(sample_positions), replace=True, p=probability)]
        raw = Table()
        raw["ra"] = sample_positions["RA"]
        raw["dec"] = sample_positions["DEC"]
        raw["z"] = random_z
        raw["w_sys"] = np.ones(len(raw))
        result[name] = dsigma_table(
            raw, "lens", ra="ra", dec="dec", z="z", w_sys="w_sys", verbose=False
        )
        quantiles = [0.05, 0.25, 0.5, 0.75, 0.95]
        order = np.argsort(z)
        cumulative = np.cumsum(w[order]) / w.sum()
        lens_q = np.interp(quantiles, cumulative, z[order])
        audit[name] = {
            "n_lens": int(selected.sum()),
            "n_random_requested": requested[name],
            "n_random_input": len(raw),
            "lens_weighted_mean_z": float(np.average(z, weights=w)),
            "random_mean_z": float(np.mean(random_z)),
            "lens_weighted_z_quantiles": lens_q.tolist(),
            "random_z_quantiles": np.quantile(random_z, quantiles).tolist(),
        }
    return result, audit


def covariance(replicates):
    replicates = np.asarray(replicates)
    delta = replicates - replicates.mean(axis=0)
    return (len(replicates) - 1) / len(replicates) * delta.T @ delta


def correlation(cov):
    error = np.sqrt(np.clip(np.diag(cov), 0, None))
    denominator = np.outer(error, error)
    return np.divide(cov, denominator, out=np.zeros_like(cov), where=denominator > 0)


def measure_and_save(table_l, table_r, fields, estimator, directory, stem):
    """Always save lens-only and (when available) random-subtracted estimates/errors."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    products = {}
    modes = [("before_subtraction", False, None)]
    if table_r is not None:
        modes.append(("after_subtraction", True, table_r))
    for label, subtract, random_table in modes:
        options = dict(estimator, random_subtraction=subtract, return_table=True)
        if random_table is not None:
            options["table_r"] = random_table
        result = excess_surface_density(table_l, **options)
        reps = []
        for field in fields:
            lens_jk = table_l[np.asarray(table_l["field_jk"]) != field]
            jk_options = dict(estimator, random_subtraction=subtract, return_table=True)
            if random_table is not None:
                jk_options["table_r"] = random_table[np.asarray(random_table["field_jk"]) != field]
            reps.append(np.asarray(excess_surface_density(lens_jk, **jk_options)["ds"], float))
        reps = np.asarray(reps)
        cov = covariance(reps)
        result["ds_err"] = np.sqrt(np.clip(np.diag(cov), 0, None))
        prefix = f"{stem}_{label}"
        result.write(directory / f"{prefix}.csv", format="ascii.csv", overwrite=True)
        np.save(directory / f"{prefix}_jk_replicates.npy", reps)
        np.save(directory / f"{prefix}_covariance.npy", cov)
        np.save(directory / f"{prefix}_correlation.npy", correlation(cov))
        products[label] = {
            "csv": str(directory / f"{prefix}.csv"),
            "jk_replicates": str(directory / f"{prefix}_jk_replicates.npy"),
        }
        # Preserve historical filenames as aliases for the run's final estimator.
        if (table_r is None and not subtract) or subtract:
            result.write(directory / f"{stem}.csv", format="ascii.csv", overwrite=True)
            np.save(directory / f"{stem}_jk_replicates.npy", reps)
            np.save(directory / f"{stem}_covariance.npy", cov)
            np.save(directory / f"{stem}_correlation.npy", correlation(cov))
    return products
