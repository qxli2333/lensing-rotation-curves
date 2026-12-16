"""Reproduce the KiDS-Bright isolation criterion used by Mistele et al. (2024)."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import sys
from pathlib import Path

import numpy as np


C_KM_S = 299792.458
LOG10_NEIGHBOR_FRACTION = math.log10(0.1)
BLOCK = 2880
CARD = 80
FORM_RE = re.compile(r"^(\d*)([A-Z])$")


def fits_value(cards: list[str], key: str, default=None):
    """Read a scalar FITS header keyword from 80-character cards."""
    for card in cards:
        if card[:8].strip() != key:
            continue
        if card[8:10] != "= ":
            return default
        raw = card[10:80].strip()
        if raw.startswith("'"):
            closing = raw.find("'", 1)
            return raw[1:closing].rstrip() if closing >= 0 else raw[1:].rstrip()
        raw = raw.split("/", 1)[0].strip()
        if raw == "T":
            return True
        if raw == "F":
            return False
        try:
            return int(raw)
        except ValueError:
            try:
                return float(raw.replace("D", "E"))
            except ValueError:
                return raw
    return default


def read_header(handle) -> list[str]:
    cards: list[str] = []
    while True:
        block = handle.read(BLOCK)
        if len(block) != BLOCK:
            raise ValueError("FITS header ends before a complete 2,880-byte block")
        for offset in range(0, BLOCK, CARD):
            card = block[offset : offset + CARD].decode("ascii", errors="strict")
            cards.append(card)
            if card[:8].strip() == "END":
                return cards


def hdu_data_size(cards: list[str]) -> int:
    """Return the unpadded byte length of an image or table HDU."""
    xtension = fits_value(cards, "XTENSION")
    naxis = fits_value(cards, "NAXIS", 0)
    pcount = fits_value(cards, "PCOUNT", 0) or 0
    gcount = fits_value(cards, "GCOUNT", 1) or 1
    if xtension in {"BINTABLE", "TABLE"}:
        return (fits_value(cards, "NAXIS1", 0) * fits_value(cards, "NAXIS2", 0) + pcount) * gcount
    axes = [fits_value(cards, f"NAXIS{i}", 0) for i in range(1, naxis + 1)]
    elements = math.prod(axes) if axes else 0
    return abs(fits_value(cards, "BITPIX", 8)) // 8 * elements * gcount + pcount


def binary_dtype(cards: list[str]) -> np.dtype:
    """Build a NumPy dtype for the fixed-width FITS binary-table types used here."""
    type_map = {
        "A": lambda count: f"S{count}",
        "B": lambda count: "u1" if count == 1 else (">u1", (count,)),
        "I": lambda count: ">i2" if count == 1 else (">i2", (count,)),
        "J": lambda count: ">i4" if count == 1 else (">i4", (count,)),
        "K": lambda count: ">i8" if count == 1 else (">i8", (count,)),
        "E": lambda count: ">f4" if count == 1 else (">f4", (count,)),
        "D": lambda count: ">f8" if count == 1 else (">f8", (count,)),
        # FITS logical values are stored as ASCII T/F bytes.  Preserve the
        # byte representation so callers can distinguish the two values.
        "L": lambda count: "S1" if count == 1 else ("S1", (count,)),
    }
    fields = []
    for index in range(1, fits_value(cards, "TFIELDS", 0) + 1):
        name = fits_value(cards, f"TTYPE{index}")
        form = fits_value(cards, f"TFORM{index}")
        match = FORM_RE.match(form or "")
        if not name or not match:
            raise ValueError(f"Cannot decode FITS column {index}: {name!r}, {form!r}")
        count = int(match.group(1) or "1")
        code = match.group(2)
        if code not in type_map:
            raise ValueError(f"Unsupported FITS binary-table code {code!r} in {name!r}")
        fields.append((name, type_map[code](count)))
    dtype = np.dtype(fields)
    row_bytes = fits_value(cards, "NAXIS1")
    if dtype.itemsize != row_bytes:
        raise ValueError(f"dtype size {dtype.itemsize} differs from FITS row width {row_bytes}")
    return dtype


def open_binary_table(path: Path) -> np.memmap:
    """Open the first BINTABLE extension in a FITS file as a read-only memmap."""
    with path.open("rb") as handle:
        file_size = path.stat().st_size
        while handle.tell() < file_size:
            cards = read_header(handle)
            data_offset = handle.tell()
            data_bytes = hdu_data_size(cards)
            if fits_value(cards, "XTENSION") == "BINTABLE":
                return np.memmap(
                    path,
                    mode="r",
                    offset=data_offset,
                    dtype=binary_dtype(cards),
                    shape=(fits_value(cards, "NAXIS2"),),
                )
            padded = ((data_bytes + BLOCK - 1) // BLOCK) * BLOCK
            handle.seek(padded, 1)
    raise ValueError(f"No BINTABLE extension found in {path}")


def stripped_ids(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    if values.dtype.kind != "S":
        raise TypeError("Expected a fixed-width byte string FITS ID column")
    return np.char.rstrip(values)


def open_bridge(path: Path) -> np.ndarray:
    """Open a binary-FITS bridge or a two-column ID/magnitude CSV bridge."""
    if path.suffix.lower() == ".csv":
        return np.genfromtxt(
            path,
            delimiter=",",
            names=True,
            dtype=[("ID", "S30"), ("MAG_GAAP_r", "f8")],
            encoding=None,
        )
    return open_binary_table(path)


def bridge_column(
    bright_ids: np.ndarray,
    bridges: list[np.ndarray],
    column: str,
    missing_output: Path | None = None,
) -> tuple[np.ndarray, int]:
    """Join one ESO bridge column from one or more tables by exact ID."""
    values = np.full(len(bright_ids), np.nan, dtype=np.float64)
    matched = np.zeros(len(bright_ids), dtype=bool)
    bridge_rows = 0
    for bridge in bridges:
        bridge_ids = stripped_ids(bridge["ID"])
        order = np.argsort(bridge_ids)
        sorted_ids = bridge_ids[order]
        positions = np.searchsorted(sorted_ids, bright_ids)
        valid_positions = positions < len(sorted_ids)
        present = np.zeros(len(bright_ids), dtype=bool)
        present[valid_positions] = (
            sorted_ids[positions[valid_positions]] == bright_ids[valid_positions]
        )
        add = present & ~matched
        values[add] = np.asarray(bridge[column][order[positions[add]]], dtype=np.float64)
        matched |= present
        bridge_rows += len(bridge_ids)
    if not np.all(matched):
        if missing_output is not None:
            missing_output.parent.mkdir(parents=True, exist_ok=True)
            missing_values = np.char.decode(bright_ids[~matched], "ascii")
            missing_output.write_text(
                "ID\n" + "\n".join(missing_values.tolist()) + "\n", encoding="utf-8"
            )
        examples = bright_ids[~matched][:5]
        decoded = [item.decode("ascii", errors="replace") for item in examples]
        raise RuntimeError(
            f"ESO bridge does not cover {np.count_nonzero(~matched)} Bright IDs; examples: {decoded}"
        )
    return values, bridge_rows


def comoving_distance_h70(redshift: np.ndarray, omega_m: float) -> np.ndarray:
    """Flat-LCDM line-of-sight comoving distance in h70^-1 Mpc."""
    max_z = float(np.nanmax(redshift))
    if not np.isfinite(max_z) or max_z <= 0:
        raise ValueError("No positive finite redshifts are available for the distance calculation")
    grid = np.linspace(0.0, max_z * 1.0001 + 1.0e-6, 200_001)
    inv_e = 1.0 / np.sqrt(omega_m * (1.0 + grid) ** 3 + (1.0 - omega_m))
    step = grid[1] - grid[0]
    integral = np.empty_like(grid)
    integral[0] = 0.0
    integral[1:] = np.cumsum((inv_e[:-1] + inv_e[1:]) * (0.5 * step))
    return np.interp(redshift, grid, integral) * (C_KM_S / 70.0)


def cartesian_coordinates(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    redshift: np.ndarray,
    omega_m: float,
    distance_mode: str,
) -> np.ndarray:
    """Return Cartesian positions for one explicitly recorded distance convention."""
    distance = comoving_distance_h70(redshift, omega_m)
    if distance_mode == "luminosity":
        distance = distance * (1.0 + redshift)
    elif distance_mode == "angular_diameter":
        distance = distance / (1.0 + redshift)
    ra = np.deg2rad(ra_deg)
    dec = np.deg2rad(dec_deg)
    cos_dec = np.cos(dec)
    return np.column_stack(
        (
            distance * cos_dec * np.cos(ra),
            distance * cos_dec * np.sin(ra),
            distance * np.sin(dec),
        )
    )


def cell_key(cells: np.ndarray, shift: int = 10_000, span: int = 20_001) -> np.ndarray:
    shifted = cells.astype(np.int64) + shift
    if np.any(shifted < 0) or np.any(shifted >= span):
        raise ValueError("Grid coordinate falls outside the fixed key encoding range")
    return (shifted[:, 0] * span + shifted[:, 1]) * span + shifted[:, 2]


def choose_blocking_neighbors(
    coordinates: np.ndarray,
    redshift: np.ndarray,
    log_mass: np.ndarray,
    lens_indices: np.ndarray,
    neighbor_indices: np.ndarray,
    radius: float,
    distance_mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Find one mass-qualified neighbor inside ``radius`` for each candidate lens.

    The grid is constructed in comoving coordinates.  For the physical-distance
    convention used in the paper, the pair separation is divided by one plus
    the pair-midpoint redshift.  The grid cell length is expanded accordingly,
    so all possible neighbors remain in the 27 adjacent cells.  A witness
    neighbor is sufficient for the selection; it is not guaranteed to be the
    nearest qualified neighbor.
    """
    neighbor_coordinates = coordinates[neighbor_indices]
    grid_cell_size = radius
    if distance_mode == "proper":
        grid_cell_size *= 1.0 + float(np.max(redshift[lens_indices]))
    neighbor_cells = np.floor(neighbor_coordinates / grid_cell_size).astype(np.int64)
    keys = cell_key(neighbor_cells)
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    unique_keys, starts, counts = np.unique(sorted_keys, return_index=True, return_counts=True)

    blocked = np.zeros(len(lens_indices), dtype=bool)
    blocker_index = np.full(len(lens_indices), -1, dtype=np.int64)
    blocker_distance = np.full(len(lens_indices), np.nan, dtype=np.float64)
    blocker_ratio = np.full(len(lens_indices), np.nan, dtype=np.float64)
    offsets = np.array(
        [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)],
        dtype=np.int64,
    )
    radius_sq = radius * radius
    lens_cells = np.floor(coordinates[lens_indices] / grid_cell_size).astype(np.int64)

    progress_step = 50_000
    for local_lens, global_lens in enumerate(lens_indices):
        if local_lens and local_lens % progress_step == 0:
            print(f"Checked {local_lens:,} of {len(lens_indices):,} candidate lenses", flush=True)
        threshold = log_mass[global_lens] + LOG10_NEIGHBOR_FRACTION
        for offset in offsets:
            target_key = cell_key((lens_cells[local_lens] + offset).reshape(1, 3))[0]
            location = np.searchsorted(unique_keys, target_key)
            if location == len(unique_keys) or unique_keys[location] != target_key:
                continue
            segment = order[starts[location] : starts[location] + counts[location]]
            candidates = neighbor_indices[segment]
            eligible = (candidates != global_lens) & (log_mass[candidates] >= threshold)
            if not np.any(eligible):
                continue
            candidates = candidates[eligible]
            delta = coordinates[candidates] - coordinates[global_lens]
            distances_sq = np.einsum("ij,ij->i", delta, delta)
            if distance_mode == "proper":
                midpoint_scale = 1.0 + 0.5 * (redshift[candidates] + redshift[global_lens])
                distances_sq = distances_sq / (midpoint_scale * midpoint_scale)
            inside = distances_sq < radius_sq
            if not np.any(inside):
                continue
            winner = np.flatnonzero(inside)[0]
            neighbor = candidates[winner]
            blocked[local_lens] = True
            blocker_index[local_lens] = neighbor
            blocker_distance[local_lens] = math.sqrt(float(distances_sq[winner]))
            blocker_ratio[local_lens] = 10.0 ** (log_mass[neighbor] - log_mass[global_lens])
            break
    return blocked, blocker_index, blocker_distance, blocker_ratio


def unit_sphere_coordinates(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    """Return unit vectors for sky positions expressed in degrees."""
    ra = np.deg2rad(ra_deg)
    dec = np.deg2rad(dec_deg)
    cos_dec = np.cos(dec)
    return np.column_stack((cos_dec * np.cos(ra), cos_dec * np.sin(ra), np.sin(dec)))


def choose_projected_dz_blocking_neighbors(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    redshift: np.ndarray,
    log_mass: np.ndarray,
    lens_indices: np.ndarray,
    neighbor_indices: np.ndarray,
    radius: float,
    delta_z_max: float,
    omega_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Find one neighbor satisfying projected-radius and raw-redshift cuts.

    The projected separation is evaluated at the lens angular-diameter
    distance: Rp = theta * D_A(z_lens).  Neighbor redshifts are indexed in
    bins of width ``delta_z_max`` so the sky search only visits bins that can
    satisfy the raw |Delta z| requirement.
    """
    try:
        from scipy.spatial import cKDTree
    except ImportError as exc:
        raise RuntimeError("The projected-dz selection requires scipy") from exc

    if delta_z_max <= 0.0:
        raise ValueError("delta_z_max must be positive")
    unit_vectors = unit_sphere_coordinates(ra_deg, dec_deg)
    angular_diameter = comoving_distance_h70(redshift, omega_m) / (1.0 + redshift)
    if np.any(~np.isfinite(angular_diameter[lens_indices])) or np.any(
        angular_diameter[lens_indices] <= 0.0
    ):
        raise ValueError("Candidate lenses require finite positive angular-diameter distances")

    neighbor_zbin = np.floor(redshift[neighbor_indices] / delta_z_max).astype(np.int64)
    spatial_bins: dict[int, tuple[np.ndarray, object]] = {}
    for zbin in np.unique(neighbor_zbin):
        members = neighbor_indices[neighbor_zbin == zbin]
        spatial_bins[int(zbin)] = (members, cKDTree(unit_vectors[members]))

    blocked = np.zeros(len(lens_indices), dtype=bool)
    blocker_index = np.full(len(lens_indices), -1, dtype=np.int64)
    blocker_distance = np.full(len(lens_indices), np.nan, dtype=np.float64)
    blocker_ratio = np.full(len(lens_indices), np.nan, dtype=np.float64)
    progress_step = 50_000
    for local_lens, global_lens in enumerate(lens_indices):
        if local_lens and local_lens % progress_step == 0:
            print(f"Checked {local_lens:,} of {len(lens_indices):,} candidate lenses", flush=True)
        theta_limit = radius / angular_diameter[global_lens]
        chord_limit = 2.0 * np.sin(0.5 * theta_limit)
        zbin = int(np.floor(redshift[global_lens] / delta_z_max))
        nearby_parts = []
        for nearby_zbin in (zbin - 1, zbin, zbin + 1):
            entry = spatial_bins.get(nearby_zbin)
            if entry is None:
                continue
            members, tree = entry
            local_neighbors = tree.query_ball_point(unit_vectors[global_lens], chord_limit)
            if local_neighbors:
                nearby_parts.append(members[np.asarray(local_neighbors, dtype=np.int64)])
        if not nearby_parts:
            continue
        candidates = np.concatenate(nearby_parts)
        threshold = log_mass[global_lens] + LOG10_NEIGHBOR_FRACTION
        eligible = (
            (candidates != global_lens)
            & (log_mass[candidates] >= threshold)
            & (np.abs(redshift[candidates] - redshift[global_lens]) < delta_z_max)
        )
        if not np.any(eligible):
            continue
        candidates = candidates[eligible]
        dot_product = np.clip(unit_vectors[candidates] @ unit_vectors[global_lens], -1.0, 1.0)
        projected_distance = np.arccos(dot_product) * angular_diameter[global_lens]
        inside = projected_distance < radius
        if not np.any(inside):
            continue
        winner = np.flatnonzero(inside)[0]
        neighbor = candidates[winner]
        blocked[local_lens] = True
        blocker_index[local_lens] = neighbor
        blocker_distance[local_lens] = projected_distance[winner]
        blocker_ratio[local_lens] = 10.0 ** (log_mass[neighbor] - log_mass[global_lens])
    return blocked, blocker_index, blocker_distance, blocker_ratio


def write_csv(path: Path, rows: list[tuple], header: tuple[str, ...]) -> None:
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        handle.write(",".join(header) + "\n")
        for row in rows:
            handle.write(",".join(str(value) for value in row) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bright", type=Path, required=True)
    parser.add_argument("--lephare", type=Path, required=True)
    parser.add_argument("--gaap-r", type=Path, action="append", required=True)
    parser.add_argument("--gaap-u", type=Path, action="append")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--missing-id-output", type=Path)
    parser.add_argument("--radius", type=float, default=4.0, help="Isolation radius in h70^-1 Mpc")
    parser.add_argument("--omega-m", type=float, default=0.2793)
    parser.add_argument(
        "--distance-mode",
        choices=("proper", "comoving", "luminosity", "angular_diameter"),
        default="proper",
        help="Choose the cosmological distance used to construct 3D Cartesian coordinates",
    )
    parser.add_argument("--neighbor-policy", choices=("all", "unmasked"), default="all")
    parser.add_argument(
        "--selection-method",
        choices=("three_dimensional", "projected_dz"),
        default="three_dimensional",
        help="Use either the three-dimensional sphere or projected-radius plus redshift-window criterion",
    )
    parser.add_argument(
        "--delta-z-max",
        type=float,
        default=0.02,
        help="Raw |Delta z| limit for --selection-method projected_dz",
    )
    parser.add_argument(
        "--apply-mistele-jcap-mass-cut",
        action="store_true",
        help="Write the published JCAP sample after the color-dependent stellar-mass cut.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    bright = open_binary_table(args.bright)
    lephare = open_binary_table(args.lephare)
    bridges = [open_bridge(path) for path in args.gaap_r]
    u_bridges = [open_bridge(path) for path in args.gaap_u] if args.gaap_u else []

    required_bright = {"ID", "RAJ2000", "DECJ2000", "MAG_AUTO_CALIB", "zphot_ANNz2", "masked"}
    required_lephare = {"ID", "MASS_BEST"}
    required_bridge = {"ID", "MAG_GAAP_r"}
    if not required_bright.issubset(bright.dtype.names):
        raise ValueError(
            f"Bright table misses columns: {required_bright - set(bright.dtype.names)}"
        )
    if not required_lephare.issubset(lephare.dtype.names):
        raise ValueError(
            f"LePhare table misses columns: {required_lephare - set(lephare.dtype.names)}"
        )
    for bridge in bridges:
        if not required_bridge.issubset(bridge.dtype.names):
            raise ValueError(
                f"ESO bridge table misses columns: {required_bridge - set(bridge.dtype.names)}"
            )
    if args.apply_mistele_jcap_mass_cut and not u_bridges:
        raise ValueError("--apply-mistele-jcap-mass-cut requires at least one --gaap-u bridge")
    for bridge in u_bridges:
        required_u_bridge = {"ID", "MAG_GAAP_u"}
        if not required_u_bridge.issubset(bridge.dtype.names):
            raise ValueError(
                f"ESO bridge table misses columns: {required_u_bridge - set(bridge.dtype.names)}"
            )

    bright_ids = stripped_ids(bright["ID"])
    lephare_ids = stripped_ids(lephare["ID"])
    if len(bright_ids) != len(lephare_ids) or not np.array_equal(bright_ids, lephare_ids):
        raise RuntimeError("Bright and LePhare tables do not have an identical ID order")
    gaap_r, bridge_rows = bridge_column(bright_ids, bridges, "MAG_GAAP_r", args.missing_id_output)
    print(
        f"Joined MAG_GAAP_r for {len(gaap_r):,} Bright objects from {bridge_rows:,} ESO rows",
        flush=True,
    )
    gaap_u = None
    u_bridge_rows = 0
    if u_bridges:
        gaap_u, u_bridge_rows = bridge_column(bright_ids, u_bridges, "MAG_GAAP_u")
        print(
            f"Joined MAG_GAAP_u for {len(gaap_u):,} Bright objects from {u_bridge_rows:,} ESO rows",
            flush=True,
        )

    ra = np.asarray(bright["RAJ2000"], dtype=np.float64)
    dec = np.asarray(bright["DECJ2000"], dtype=np.float64)
    redshift = np.asarray(bright["zphot_ANNz2"], dtype=np.float64)
    masked = np.asarray(bright["masked"], dtype=np.int16)
    mass_best = np.asarray(lephare["MASS_BEST"], dtype=np.float64)
    mag_auto = np.asarray(bright["MAG_AUTO_CALIB"], dtype=np.float64)
    log_mass = mass_best + (gaap_r - mag_auto) / 2.5 + 0.056

    finite = (
        np.isfinite(ra)
        & np.isfinite(dec)
        & np.isfinite(redshift)
        & np.isfinite(log_mass)
        & np.isfinite(gaap_r)
        & (redshift > 0.0)
    )
    lens_mask = finite & (masked == 0) & (redshift > 0.1) & (redshift < 0.5)
    neighbor_mask = finite if args.neighbor_policy == "all" else finite & (masked == 0)
    lens_indices = np.flatnonzero(lens_mask)
    neighbor_indices = np.flatnonzero(neighbor_mask)
    print(
        f"Candidate lenses: {len(lens_indices):,}; neighbor catalog: {len(neighbor_indices):,}",
        flush=True,
    )

    if args.selection_method == "three_dimensional":
        coordinates = cartesian_coordinates(ra, dec, redshift, args.omega_m, args.distance_mode)
        blocked, blocker_index, blocker_distance, blocker_ratio = choose_blocking_neighbors(
            coordinates,
            redshift,
            log_mass,
            lens_indices,
            neighbor_indices,
            args.radius,
            args.distance_mode,
        )
        witness_distance_definition = "three-dimensional separation in h70^-1 Mpc"
    else:
        (
            blocked,
            blocker_index,
            blocker_distance,
            blocker_ratio,
        ) = choose_projected_dz_blocking_neighbors(
            ra,
            dec,
            redshift,
            log_mass,
            lens_indices,
            neighbor_indices,
            args.radius,
            args.delta_z_max,
            args.omega_m,
        )
        witness_distance_definition = (
            "projected separation Rp at the lens angular-diameter distance in h70^-1 Mpc"
        )
    isolated = ~blocked
    print(f"Isolated at R={args.radius:g} h70^-1 Mpc: {np.count_nonzero(isolated):,}", flush=True)

    decoded_ids = np.char.decode(bright_ids[lens_indices], "ascii")
    blocker_ids = np.full(len(lens_indices), "", dtype=object)
    good_blockers = blocker_index >= 0
    blocker_ids[good_blockers] = np.char.decode(bright_ids[blocker_index[good_blockers]], "ascii")
    header = (
        "ID",
        "RA_deg",
        "DEC_deg",
        "zphot_ANNz2",
        "log10_Mstar_Brouwer_h70eq1",
        "isolated_R4_h70invMpc",
        "witness_neighbor_ID",
        "witness_distance_h70invMpc",
        "witness_mass_ratio",
    )
    rows = [
        (
            decoded_ids[i],
            f"{ra[global_index]:.8f}",
            f"{dec[global_index]:.8f}",
            f"{redshift[global_index]:.8f}",
            f"{log_mass[global_index]:.8f}",
            int(isolated[i]),
            blocker_ids[i],
            "" if not blocked[i] else f"{blocker_distance[i]:.8f}",
            "" if not blocked[i] else f"{blocker_ratio[i]:.8f}",
        )
        for i, global_index in enumerate(lens_indices)
    ]
    audit_path = args.output_dir / "mistele_Risol4_audit.csv.gz"
    isolated_path = args.output_dir / "mistele_Risol4_isolated.csv.gz"
    write_csv(audit_path, rows, header)
    write_csv(isolated_path, [row for row in rows if row[5] == 1], header)

    final_path = None
    final_count = None
    if args.apply_mistele_jcap_mass_cut:
        assert gaap_u is not None
        color_ur = gaap_u - gaap_r
        is_etg = color_ur > 2.5
        log_mass_mistele = (
            log_mass - 2.0 * math.log10(73.0 / 70.0) + np.where(is_etg, math.log10(1.4), 0.0)
        )
        final_selected = isolated & (log_mass_mistele[lens_indices] < 11.1)
        final_header = header + ("u_minus_r", "morphology", "log10_Mstar_Mistele_h73")
        final_rows = [
            rows[i]
            + (
                f"{color_ur[global_index]:.8f}",
                "ETG" if is_etg[global_index] else "LTG",
                f"{log_mass_mistele[global_index]:.8f}",
            )
            for i, global_index in enumerate(lens_indices)
            if final_selected[i]
        ]
        final_path = args.output_dir / "mistele_JCAP_final_lenses.csv.gz"
        write_csv(final_path, final_rows, final_header)
        final_count = len(final_rows)
        print(f"After the published JCAP mass cut: {final_count:,}", flush=True)

    summary = {
        "paper": "Mistele et al. (2024), JCAP 04 020",
        "isolation_rule": "No neighbor with Mstar_neighbor / Mstar_lens >= 0.1 inside R_isol.",
        "selection_method": args.selection_method,
        "delta_z_max": args.delta_z_max if args.selection_method == "projected_dz" else None,
        "witness_distance_definition": witness_distance_definition,
        "R_isol_h70invMpc": args.radius,
        "distance_coordinates": (
            "Flat-LCDM proper pair separation at the pair-midpoint redshift"
            if args.distance_mode == "proper"
            else (
                "Flat-LCDM luminosity-distance Cartesian coordinates"
                if args.distance_mode == "luminosity"
                else (
                    "Flat-LCDM angular-diameter-distance Cartesian coordinates"
                    if args.distance_mode == "angular_diameter"
                    else "Flat-LCDM comoving Cartesian coordinates"
                )
            )
        ),
        "distance_mode": args.distance_mode,
        "omega_m": args.omega_m,
        "mass_definition": "MASS_BEST + (MAG_GAAP_r - MAG_AUTO_CALIB)/2.5 + 0.056",
        "lens_criteria": "masked == 0, 0.1 < zphot_ANNz2 < 0.5, and finite coordinates, redshift, and mass",
        "neighbor_policy": args.neighbor_policy,
        "neighbor_criteria": "finite coordinates, redshift > 0, and finite stellar mass",
        "bright_rows": int(len(bright_ids)),
        "bridge_rows": int(bridge_rows),
        "u_bridge_rows": int(u_bridge_rows),
        "candidate_lenses": int(len(lens_indices)),
        "neighbor_rows": int(len(neighbor_indices)),
        "isolated_lenses": int(np.count_nonzero(isolated)),
        "non_isolated_lenses": int(np.count_nonzero(blocked)),
        "inputs": {
            "bright": str(args.bright),
            "lephare": str(args.lephare),
            "gaap_r_bridges": [str(path) for path in args.gaap_r],
        },
        "outputs": {"audit": str(audit_path), "isolated": str(isolated_path)},
    }
    if args.apply_mistele_jcap_mass_cut:
        summary["mistele_jcap_final_selection"] = {
            "color_split": "ETG when MAG_GAAP_u - MAG_GAAP_r > 2.5; otherwise LTG",
            "stellar_mass": "Brouwer mass - 2 log10(73/70) + log10(1.4) for ETGs",
            "cut": "log10_Mstar_Mistele_h73 < 11.1",
            "selected_lenses": int(final_count),
            "output": str(final_path),
            "gaap_u_bridges": [str(path) for path in args.gaap_u],
        }
    (args.output_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
