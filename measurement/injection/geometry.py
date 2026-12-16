"""Numerical functions with no catalogue, cluster or plotting side effects."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import roots_legendre


def gaussian_redshifts(target_id, z_spec, *, seed, sigma=0.018):
    """Draw once per unique object, in TARGETID order, then restore row order.

    Both lenses and neighbours must index the returned array from the SAME
    full catalogue. Non-positive draws are retained for auditing, never clipped
    or redrawn. The caller excludes them from distance-based calculations.
    """
    ids, z = np.asarray(target_id), np.asarray(z_spec, float)
    if ids.ndim != 1 or z.shape != ids.shape:
        raise ValueError("TARGETID and z_spec must be matching vectors")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Resolve duplicate TARGETIDs before drawing redshifts")
    if not np.all(np.isfinite(z) & (z > 0)):
        raise ValueError("The input pool must contain only valid positive spec-z")
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and non-negative")
    order = np.argsort(ids, kind="stable")
    result = z.copy()
    result[order] += np.random.default_rng(seed).normal(size=len(z)) * sigma * (1 + z[order])
    return result


def unit_xyz(ra_deg, dec_deg):
    ra, dec = np.deg2rad(ra_deg), np.deg2rad(dec_deg)
    return np.column_stack((np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)))


def lens_candidates(z, logmass, *, zmin=0.1, zmax=0.5, logmass_max=11.1):
    """Mistele final-lens cuts; these cuts MUST NOT filter the neighbour pool."""
    z, mass = np.asarray(z, float), np.asarray(logmass, float)
    return np.isfinite(z) & (z > zmin) & (z < zmax) & np.isfinite(mass) & (mass < logmass_max)


def neighbour_counts(
    target_id,
    coordinates,
    logmass,
    candidates,
    *,
    radius=4.0,
    mass_ratio=0.1,
    n_jobs=1,
    chunk_size=10000,
):
    """Count massive companions in the original D_A Cartesian construction.

    coordinates has one row for EVERY object in the full quality-selected
    spectroscopic pool. Invalid noisy redshifts have NaN coordinates. Only
    query centres are restricted by candidates. The neighbour mass threshold
    is inclusive; self exclusion uses identity rather than angular separation.
    Return -1 for unqueried rows, so they cannot be mistaken for isolated ones.
    """
    ids = np.asarray(target_id)
    xyz = np.asarray(coordinates, float)
    mass = np.asarray(logmass, float)
    candidates = np.asarray(candidates, bool)
    if xyz.shape != (len(ids), 3) or mass.shape != ids.shape or candidates.shape != ids.shape:
        raise ValueError("Catalogue arrays have incompatible shapes")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Neighbour catalogue contains duplicate TARGETIDs")
    if not np.isfinite(radius) or radius <= 0 or not 0 < mass_ratio <= 1:
        raise ValueError("Require radius > 0 and 0 < mass_ratio <= 1")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    valid = np.isfinite(xyz).all(axis=1) & np.isfinite(mass)
    if np.any(candidates & ~valid):
        raise ValueError("Candidate lens lacks valid coordinates or mass")
    pool = np.flatnonzero(valid)
    query = np.flatnonzero(candidates)
    counts = np.full(len(ids), -1, dtype=np.int32)
    tree = cKDTree(xyz[pool])
    threshold = np.log10(mass_ratio)
    for start in range(0, len(query), chunk_size):
        rows = query[start : start + chunk_size]
        balls = tree.query_ball_point(xyz[rows], radius, workers=n_jobs, return_sorted=False)
        for i, ball in zip(rows, balls):
            other = pool[np.asarray(ball, dtype=int)]
            counts[i] = np.count_nonzero(
                (ids[other] != ids[i]) & (mass[other] >= mass[i] + threshold)
            )
    return counts


def da_coordinates(ra, dec, z, cosmology):
    z = np.asarray(z, float)
    valid = np.isfinite(z) & (z > 0)
    xyz = np.full((len(z), 3), np.nan)
    xyz[valid] = (
        unit_xyz(np.asarray(ra)[valid], np.asarray(dec)[valid])
        * cosmology.angular_diameter_distance(z[valid]).value[:, None]
    )
    return xyz


def jkcov(replicates):
    a = np.asarray(replicates, float)
    if a.ndim != 2 or len(a) < 3 or not np.isfinite(a).all():
        raise ValueError("Need at least three finite jackknife vectors")
    delta = a - a.mean(axis=0)
    return (len(a) - 1) / len(a) * delta.T @ delta


def deprojection_matrix(r, *, tail="rminus1", nquad=1200):
    """The project's log-R interpolation and Mistele integral, in (km/s)^2.

    Input DeltaSigma is in Msun/pc^2; r is in physical Mpc/h70 with h70=1.
    Keep signed V^2; never impose a positive-density or flat-profile prior.
    """
    r = np.asarray(r, float)
    if len(r) < 2 or not np.all(np.isfinite(r) & (r > 0)) or not np.all(np.diff(r) > 0):
        raise ValueError("Radii must be finite, positive and strictly increasing")
    if tail not in ("rminus1", "rminus2", "zero"):
        raise ValueError("Unknown outer continuation")
    u, weights = roots_legendre(nquad)
    theta, weights = (u + 1) * np.pi / 4, weights * np.pi / 4
    log_r = np.log(r)
    result = np.zeros((len(r), len(r)))
    for i, radius in enumerate(r):
        x = radius / np.sin(theta)
        inside = x < r[-1]
        j = np.clip(np.searchsorted(log_r, np.log(x[inside])) - 1, 0, len(r) - 2)
        fraction = (np.log(x[inside]) - log_r[j]) / (log_r[j + 1] - log_r[j])
        np.add.at(result[i], j, weights[inside] * (1 - fraction))
        np.add.at(result[i], j + 1, weights[inside] * fraction)
        if tail != "zero":
            power = 1 if tail == "rminus1" else 2
            result[i, -1] += np.sum(weights[~inside] * (r[-1] / x[~inside]) ** power)
        result[i] *= 4 * 4.30091e-6 * (radius * 1000) * 1e6
    return result
