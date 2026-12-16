"""Build an unweighted, distribution-matched non-environment control sample."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from select_kids import bridge_column, open_binary_table, open_bridge, stripped_ids


def ks_distance(first: np.ndarray, second: np.ndarray) -> float:
    """Two-sample Kolmogorov--Smirnov distance without a SciPy dependency."""
    values = np.sort(np.concatenate((first, second)))
    first_sorted = np.sort(first)
    second_sorted = np.sort(second)
    cdf_first = np.searchsorted(first_sorted, values, side="right") / len(first_sorted)
    cdf_second = np.searchsorted(second_sorted, values, side="right") / len(second_sorted)
    return float(np.max(np.abs(cdf_first - cdf_second)))


def cell_keys(
    log_mass: np.ndarray,
    redshift: np.ndarray,
    color: np.ndarray,
    is_etg: np.ndarray,
    widths: tuple[float, float, float],
) -> np.ndarray:
    """Return structured coarsened-exact-matching cell identifiers."""
    mass_width, redshift_width, color_width = widths
    keys = np.empty(
        len(log_mass), dtype=[("mass", "i4"), ("redshift", "i4"), ("color", "i4"), ("type", "i1")]
    )
    keys["mass"] = np.floor(log_mass / mass_width).astype(np.int32)
    keys["redshift"] = np.floor(redshift / redshift_width).astype(np.int32)
    keys["color"] = np.floor(color / color_width).astype(np.int32)
    keys["type"] = is_etg.astype(np.int8)
    return keys


def match_cells(
    target_indices: np.ndarray,
    control_indices: np.ndarray,
    keys: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Sample equal target/control counts in every populated matching cell."""
    targets_by_cell: dict[tuple[int, int, int, int], list[int]] = defaultdict(list)
    controls_by_cell: dict[tuple[int, int, int, int], list[int]] = defaultdict(list)
    for index in target_indices:
        key = tuple(int(keys[name][index]) for name in keys.dtype.names)
        targets_by_cell[key].append(int(index))
    for index in control_indices:
        key = tuple(int(keys[name][index]) for name in keys.dtype.names)
        controls_by_cell[key].append(int(index))

    selected_target: list[np.ndarray] = []
    selected_control: list[np.ndarray] = []
    cells_used = 0
    for key, target_cell in targets_by_cell.items():
        control_cell = controls_by_cell.get(key)
        if not control_cell:
            continue
        count = min(len(target_cell), len(control_cell))
        selected_target.append(rng.choice(np.asarray(target_cell), size=count, replace=False))
        selected_control.append(rng.choice(np.asarray(control_cell), size=count, replace=False))
        cells_used += 1
    if not selected_target:
        raise RuntimeError("No matching cells contain both target and control galaxies")
    return np.concatenate(selected_target), np.concatenate(selected_control), cells_used


def write_catalogue(path: Path, columns: dict[str, np.ndarray], indices: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        header = list(columns)
        writer.writerow(header)
        for index in indices:
            writer.writerow(
                [
                    columns[name][index].decode("ascii")
                    if columns[name].dtype.kind == "S"
                    else columns[name][index]
                    for name in header
                ]
            )


def make_diagnostic_plot(
    path: Path,
    columns: dict[str, np.ndarray],
    target: np.ndarray,
    control: np.ndarray,
    summary: dict,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 7.5,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
        }
    )
    figure, axes = plt.subplots(1, 3, figsize=(6.95, 2.1), constrained_layout=True)
    panels = [
        ("log10_Mstar_Mistele_h73", r"$\log_{10}(M_\star/M_\odot)$", np.linspace(8.5, 11.1, 42)),
        ("zphot_ANNz2", r"$z_{\rm phot}$", np.linspace(0.1, 0.5, 42)),
        ("u_minus_r", r"$u-r$", np.linspace(0.0, 5.0, 42)),
    ]
    for axis, (name, label, bins) in zip(axes, panels):
        axis.hist(
            columns[name][target],
            bins=bins,
            density=True,
            histtype="step",
            lw=1.1,
            color="#2878B5",
            label="Mistele isolated",
        )
        axis.hist(
            columns[name][control],
            bins=bins,
            density=True,
            histtype="step",
            lw=1.1,
            color="#C83C3C",
            label="matched control",
        )
        axis.set_xlabel(label)
        axis.set_ylabel("Probability density")
        axis.tick_params(direction="in", top=True, right=True)
    axes[0].legend(frameon=False, fontsize=6.5, loc="upper left")
    figure.savefig(path, dpi=400, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bright", type=Path, required=True)
    parser.add_argument("--lephare", type=Path, required=True)
    parser.add_argument("--gaap-r", type=Path, nargs="+", required=True)
    parser.add_argument("--gaap-u", type=Path, nargs="+", required=True)
    parser.add_argument("--mistele-lenses", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260920)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    bright = open_binary_table(args.bright)
    lephare = open_binary_table(args.lephare)
    bright_ids = stripped_ids(bright["ID"])
    if not np.array_equal(bright_ids, stripped_ids(lephare["ID"])):
        raise RuntimeError("KiDS Bright and LePhare rows must have identical ID order")
    gaap_r, _ = bridge_column(bright_ids, [open_bridge(path) for path in args.gaap_r], "MAG_GAAP_r")
    gaap_u, _ = bridge_column(bright_ids, [open_bridge(path) for path in args.gaap_u], "MAG_GAAP_u")

    redshift = np.asarray(bright["zphot_ANNz2"], dtype=float)
    masked = np.asarray(bright["masked"], dtype=np.int16)
    mass_brouwer = (
        np.asarray(lephare["MASS_BEST"], dtype=float)
        + (gaap_r - np.asarray(bright["MAG_AUTO_CALIB"], dtype=float)) / 2.5
        + 0.056
    )
    color = gaap_u - gaap_r
    is_etg = color > 2.5
    mass_mistele = (
        mass_brouwer - 2.0 * math.log10(73.0 / 70.0) + np.where(is_etg, math.log10(1.4), 0.0)
    )
    finite = (
        np.isfinite(redshift)
        & np.isfinite(mass_brouwer)
        & np.isfinite(color)
        & np.isfinite(mass_mistele)
    )
    parent = finite & (masked == 0) & (redshift > 0.1) & (redshift < 0.5) & (mass_mistele < 11.1)

    with gzip.open(args.mistele_lenses, "rt", encoding="utf-8", newline="") as handle:
        published_ids = {row["ID"].encode("ascii") for row in csv.DictReader(handle)}
    target = np.flatnonzero(np.isin(bright_ids, list(published_ids)))
    if len(target) != len(published_ids):
        raise RuntimeError("Some published Mistele lens IDs were not found in KiDS Bright")
    if not np.all(parent[target]):
        raise RuntimeError(
            "Published Mistele lenses must satisfy the non-environment parent selection"
        )
    control_pool = np.flatnonzero(parent & ~np.isin(bright_ids, list(published_ids)))

    schemes = {
        "fine": (0.05, 0.0125, 0.075),
        "fiducial": (0.10, 0.025, 0.15),
        "coarse": (0.15, 0.040, 0.20),
        "broad": (0.20, 0.050, 0.25),
    }
    scan_rows = []
    matches = {}
    for number, (name, widths) in enumerate(schemes.items()):
        keys = cell_keys(mass_mistele, redshift, color, is_etg, widths)
        chosen_target, chosen_control, cells_used = match_cells(
            target, control_pool, keys, np.random.default_rng(args.seed + number)
        )
        statistics = {
            "scheme": name,
            "mass_bin_dex": widths[0],
            "redshift_bin": widths[1],
            "color_bin_mag": widths[2],
            "matched_pairs": int(len(chosen_target)),
            "target_coverage": float(len(chosen_target) / len(target)),
            "occupied_cells": int(cells_used),
            "ks_log10_stellar_mass": ks_distance(
                mass_mistele[chosen_target], mass_mistele[chosen_control]
            ),
            "ks_redshift": ks_distance(redshift[chosen_target], redshift[chosen_control]),
            "ks_u_minus_r": ks_distance(color[chosen_target], color[chosen_control]),
            "etg_fraction_target": float(np.mean(is_etg[chosen_target])),
            "etg_fraction_control": float(np.mean(is_etg[chosen_control])),
        }
        scan_rows.append(statistics)
        matches[name] = (chosen_target, chosen_control, statistics)

    # The fiducial cells retain a large sample while controlling residual within-cell variation.
    chosen_target, chosen_control, chosen_summary = matches["fiducial"]
    columns = {
        "ID": bright_ids,
        "RA_deg": np.asarray(bright["RAJ2000"], dtype=float),
        "DEC_deg": np.asarray(bright["DECJ2000"], dtype=float),
        "zphot_ANNz2": redshift,
        "log10_Mstar_Brouwer_h70eq1": mass_brouwer,
        "u_minus_r": color,
        "morphology": np.where(is_etg, "ETG", "LTG").astype("S3"),
        "log10_Mstar_Mistele_h73": mass_mistele,
    }
    target_path = args.output_dir / "matched_mistele_isolated_lenses.csv.gz"
    control_path = args.output_dir / "matched_nonenvironment_control.csv.gz"
    write_catalogue(target_path, columns, chosen_target)
    write_catalogue(control_path, columns, chosen_control)

    with (args.output_dir / "matching_scan.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scan_rows[0]))
        writer.writeheader()
        writer.writerows(scan_rows)
    summary = {
        "description": "Unweighted coarsened-exact-matching control with no isolation or other environmental criterion.",
        "published_mistele_lenses": int(len(target)),
        "non_environment_parent_pool_after_excluding_published_lenses": int(len(control_pool)),
        "chosen_scheme": chosen_summary,
        "all_schemes": scan_rows,
        "selection": {
            "shared_non_environment_parent": "finite MAG_GAAP_u, MAG_GAAP_r, zphot_ANNz2 and stellar mass; masked == 0; 0.1 < zphot_ANNz2 < 0.5; Mistele stellar mass < 11.1",
            "matching_variables": "Mistele stellar mass, KiDS ANNz2 photo-z, foreground-extinction-corrected observed MAG_GAAP_u - MAG_GAAP_r, and ETG/LTG class defined by u-r > 2.5",
            "environmental_selection": "The control pool is not filtered by neighbors, isolation, group membership, or local density. Published isolated lenses are excluded to keep the two catalogues disjoint.",
        },
        "outputs": {
            "matched_mistele_lenses": str(target_path),
            "matched_control": str(control_path),
        },
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    make_diagnostic_plot(
        args.output_dir / "matching_diagnostics.png",
        columns,
        chosen_target,
        chosen_control,
        chosen_summary,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
