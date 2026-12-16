"""Recompute the DESI spectroscopic-neighbour density figure on Perlmutter."""

from __future__ import annotations

import argparse
from pathlib import Path

import fitsio
import numpy as np
from astropy.cosmology import FlatLambdaCDM
from scipy.spatial import cKDTree


C_KM_S = 299792.458
EDGES = np.geomspace(0.05, 5.0, 16)
SAMPLE_NAMES = ("All analysis-ready", "LOW30", "MID40", "HIGH30")
EXPECTED_COUNTS = np.asarray((367455, 84850, 145397, 137208))


def unit_vectors(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra, dec = np.deg2rad(ra_deg), np.deg2rad(dec_deg)
    cos_dec = np.cos(dec)
    return np.column_stack((cos_dec * np.cos(ra), cos_dec * np.sin(ra), np.sin(dec)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--lenses", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--block-size", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument(
        "--max-search-radius",
        type=float,
        default=5.0,
        help="Search radius in Mpc; must match or exceed EDGES[-1] (default: 5.0)",
    )
    args = parser.parse_args()

    parent = fitsio.read(
        str(args.parent),
        columns=("TARGETID", "RA", "DEC", "Z", "ZWARN", "DELTACHI2", "COADD_FIBERSTATUS"),
    )
    lenses = fitsio.read(
        str(args.lenses),
        columns=("TARGETID", "RA", "DEC", "Z", "f_geom_ap", "C_spec_ap", "environment_sample"),
    )
    environment_sample = lenses["environment_sample"]
    if environment_sample.dtype.kind == "S":
        environment_sample = np.char.decode(environment_sample, "utf-8")
    else:
        environment_sample = environment_sample.astype(str)
    environment_sample = np.char.strip(environment_sample)
    ready = (lenses["f_geom_ap"] > 0.95) & (lenses["C_spec_ap"] > 0.80)
    masks = (
        ready,
        ready & (environment_sample == "LOW30"),
        ready & (environment_sample == "MIDDLE40"),
        ready & (environment_sample == "HIGH30"),
    )
    counts = np.asarray([np.count_nonzero(mask) for mask in masks])
    if not np.array_equal(counts, EXPECTED_COUNTS):
        raise RuntimeError(
            f"Sample-count mismatch: {counts.tolist()} != {EXPECTED_COUNTS.tolist()}"
        )

    group = np.full(len(lenses), -1, dtype=np.int8)
    group[masks[1]] = 1
    group[masks[2]] = 2
    group[masks[3]] = 3
    selected = np.flatnonzero(ready)
    lens_vectors = unit_vectors(lenses["RA"][selected], lenses["DEC"][selected])
    cosmology = FlatLambdaCDM(H0=70.0, Om0=0.3)
    angular_diameter = cosmology.angular_diameter_distance(lenses["Z"][selected]).value

    parent_vectors = unit_vectors(parent["RA"], parent["DEC"])
    tree = cKDTree(parent_vectors)
    spectroscopic = (
        (parent["ZWARN"] == 0)
        & (parent["DELTACHI2"] > 40)
        & (parent["COADD_FIBERSTATUS"] == 0)
        & (parent["Z"] > 0)
    )
    profiles = np.zeros((4, len(EDGES) - 1), dtype=np.int64)
    for start in range(0, len(selected), args.block_size):
        stop = min(start + args.block_size, len(selected))
        local = selected[start:stop]
        search_radius = max(float(args.max_search_radius), float(EDGES[-1]))
        radii = 2.0 * np.sin(0.5 * search_radius / angular_diameter[start:stop])
        neighbor_lists = tree.query_ball_point(
            lens_vectors[start:stop], radii, workers=args.workers
        )
        for offset, neighbors in enumerate(neighbor_lists):
            lens_index = local[offset]
            candidate = np.asarray(neighbors, dtype=np.int64)
            if len(candidate) == 0:
                continue
            candidate = candidate[parent["TARGETID"][candidate] != lenses["TARGETID"][lens_index]]
            if len(candidate) == 0:
                continue
            delta_velocity = (
                C_KM_S
                * np.abs(parent["Z"][candidate] - lenses["Z"][lens_index])
                / (1.0 + lenses["Z"][lens_index])
            )
            candidate = candidate[spectroscopic[candidate] & (delta_velocity < 1000.0)]
            if len(candidate) == 0:
                continue
            chord = np.linalg.norm(parent_vectors[candidate] - lens_vectors[start + offset], axis=1)
            projected_distance = (
                2.0 * np.arcsin(np.minimum(chord / 2.0, 1.0)) * angular_diameter[start + offset]
            )
            histogram = np.histogram(projected_distance, bins=EDGES)[0]
            profiles[0] += histogram
            if group[lens_index] >= 0:
                profiles[group[lens_index]] += histogram
        if start % (args.block_size * 25) == 0:
            print(f"Processed {stop:,} of {len(selected):,} lenses", flush=True)

    area = np.pi * (EDGES[1:] ** 2 - EDGES[:-1] ** 2)
    density = profiles / (counts[:, None] * area[None, :])
    rows = np.column_stack((np.sqrt(EDGES[:-1] * EDGES[1:]), density.T))
    header = "Rp_mpc_h70,all_analysis_ready,low30,middle40,high30"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(args.output, rows, delimiter=",", header=header, comments="")
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
