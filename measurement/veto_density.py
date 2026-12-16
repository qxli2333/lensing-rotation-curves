"""DESI spectroscopic-neighbour density around the depth-limited veto samples."""

from __future__ import annotations

import argparse
from pathlib import Path

import fitsio
import numpy as np
from astropy.cosmology import FlatLambdaCDM
from scipy.spatial import cKDTree

C_KM_S = 299792.458
EDGES = np.geomspace(0.05, 5.0, 16)
EXPECTED_COUNTS = np.asarray((66218, 33177))


def unit_vectors(ra_deg, dec_deg):
    ra, dec = np.deg2rad(ra_deg), np.deg2rad(dec_deg)
    cos_dec = np.cos(dec)
    return np.column_stack((cos_dec * np.cos(ra), cos_dec * np.sin(ra), np.sin(dec)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--lenses", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--block-size", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=64)
    args = parser.parse_args()

    parent = fitsio.read(
        str(args.parent),
        columns=("TARGETID", "RA", "DEC", "Z", "ZWARN", "DELTACHI2", "COADD_FIBERSTATUS"),
    )
    lenses = fitsio.read(
        str(args.lenses),
        columns=("TARGETID", "RA", "DEC", "Z", "MAG_Z", "clean_v2_a_1mpc", "clean_v2_a_2mpc"),
    )
    depth = np.asarray(lenses["MAG_Z"], float) + 0.753 <= 18.5
    masks = (
        np.asarray(lenses["clean_v2_a_1mpc"], bool) & depth,
        np.asarray(lenses["clean_v2_a_2mpc"], bool) & depth,
    )
    counts = np.asarray([np.count_nonzero(m) for m in masks])
    if not np.array_equal(counts, EXPECTED_COUNTS):
        raise RuntimeError(
            f"Sample-count mismatch: {counts.tolist()} != {EXPECTED_COUNTS.tolist()}"
        )

    selected = np.flatnonzero(masks[0] | masks[1])
    in1 = masks[0][selected]
    in2 = masks[1][selected]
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
    profiles = np.zeros((2, len(EDGES) - 1), dtype=np.int64)
    for start in range(0, len(selected), args.block_size):
        stop = min(start + args.block_size, len(selected))
        radii = 2.0 * np.sin(0.5 * EDGES[-1] / angular_diameter[start:stop])
        neighbor_lists = tree.query_ball_point(
            lens_vectors[start:stop], radii, workers=args.workers
        )
        for offset, neighbors in enumerate(neighbor_lists):
            i = start + offset
            lens_index = selected[i]
            cand = np.asarray(neighbors, dtype=np.int64)
            if len(cand) == 0:
                continue
            cand = cand[parent["TARGETID"][cand] != lenses["TARGETID"][lens_index]]
            zl = lenses["Z"][lens_index]
            dv = C_KM_S * np.abs(parent["Z"][cand] - zl) / (1.0 + zl)
            cand = cand[spectroscopic[cand] & (dv < 1000.0)]
            if len(cand) == 0:
                continue
            chord = np.linalg.norm(parent_vectors[cand] - lens_vectors[i], axis=1)
            rp = 2.0 * np.arcsin(np.minimum(chord / 2.0, 1.0)) * angular_diameter[i]
            hist = np.histogram(rp, bins=EDGES)[0]
            if in1[i]:
                profiles[0] += hist
            if in2[i]:
                profiles[1] += hist
        if start % (args.block_size * 10) == 0:
            print(f"Processed {stop:,} of {len(selected):,} lenses", flush=True)

    area = np.pi * (EDGES[1:] ** 2 - EDGES[:-1] ** 2)
    density = profiles / (counts[:, None] * area[None, :])
    rows = np.column_stack((np.sqrt(EDGES[:-1] * EDGES[1:]), density.T))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(args.output, rows, delimiter=",", header="Rp_mpc_h70,clean1,clean2", comments="")
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
