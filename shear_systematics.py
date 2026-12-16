"""Quantify outer-profile, physical-bound, and covariance diagnostics."""

from __future__ import annotations

import json
import itertools


import mpmath
import numpy as np


from paths import DATA, output_dir

TOTAL = DATA / "lensing/combined"
DECADE = DATA / "lensing/decade"
V2 = DATA / "rotation"
SAMPLES = ("low30", "middle40", "high30", "clean1", "clean2")
LABELS = {
    "low30": "LOW30",
    "middle40": "MID40",
    "high30": "HIGH30",
    "clean1": "1 Mpc clean",
    "clean2": "2 Mpc clean",
}
N_JACKKNIFE = 64
RCOND = 1e-10


def read(path):
    return np.genfromtxt(path, delimiter=",", names=True)


def transform_matrix(radius, tail="rminus1", nquad=1200):
    """Mistele deprojection matrix with a specified outer continuation."""
    nodes, weights = np.polynomial.legendre.leggauss(nquad)
    theta = (nodes + 1) * np.pi / 4
    weights = weights * np.pi / 4
    log_radius = np.log(radius)
    matrix = np.zeros((len(radius), len(radius)))
    gravitational_constant = 4.30091e-6  # kpc (km/s)^2 / Msun
    for row, projected_radius in enumerate(radius):
        integration_radius = projected_radius / np.sin(theta)
        for value, log_value, weight in zip(
            integration_radius, np.log(integration_radius), weights
        ):
            if value >= radius[-1]:
                if tail == "rminus1":
                    matrix[row, -1] += weight * radius[-1] / value
                elif tail == "rminus2":
                    matrix[row, -1] += weight * (radius[-1] / value) ** 2
                continue
            index = np.searchsorted(log_radius, log_value) - 1
            index = max(0, min(index, len(radius) - 2))
            fraction = (log_value - log_radius[index]) / (log_radius[index + 1] - log_radius[index])
            matrix[row, index] += weight * (1 - fraction)
            matrix[row, index + 1] += weight * fraction
        matrix[row] *= 4 * gravitational_constant * projected_radius * 1000 * 1e6
    return matrix


def fit(signal, covariance, radius):
    mask = (radius > 0.3) & (radius < 1.0)
    values = signal[mask]
    subcovariance = covariance[np.ix_(mask, mask)]
    precision = pinv(subcovariance)
    x = np.log(radius[mask] / 0.5)
    constant_design = np.ones((len(x), 1))
    constant_covariance = pinv(constant_design.T @ precision @ constant_design)
    constant_fit = constant_covariance @ constant_design.T @ precision @ values
    constant_residual = values - constant_design @ constant_fit
    design = np.column_stack([np.ones(len(x)), x])
    parameter_covariance = pinv(design.T @ precision @ design)
    parameters = parameter_covariance @ design.T @ precision @ values
    residual = values - design @ parameters
    return {
        "range_mpc_h70": "0.3<R<1.0",
        "n_bins": int(mask.sum()),
        "constant": float(constant_fit[0]),
        "constant_error": float(np.sqrt(constant_covariance[0, 0])),
        "constant_chi2": float(constant_residual @ precision @ constant_residual),
        "constant_dof": int(len(x) - 1),
        "a_at_0p5mpc": float(parameters[0]),
        "a_error": float(np.sqrt(parameter_covariance[0, 0])),
        "b_dV2_dlnR": float(parameters[1]),
        "b_error": float(np.sqrt(parameter_covariance[1, 1])),
        "b_over_sigma": float(parameters[1] / np.sqrt(parameter_covariance[1, 1])),
        "linear_chi2": float(residual @ precision @ residual),
        "linear_dof": int(len(x) - 2),
    }


def pinv(matrix):
    return np.linalg.pinv(matrix, rcond=RCOND)


def hartlap_factor(dimension, n_realizations=N_JACKKNIFE):
    return (n_realizations - dimension - 2) / (n_realizations - 1)


def chi2_survival(chi2, dof):
    return float(mpmath.gammainc(dof / 2, chi2 / 2, mpmath.inf) / mpmath.gamma(dof / 2))


def hotelling_survival(raw_chi2, dimension, n_realizations=N_JACKKNIFE):
    """Hotelling T^2 tail probability for a jackknife covariance.

    For a Gaussian data vector and a covariance estimated from N jackknife
    realizations, T^2 (N-p) / (p (N-1)) follows F(p, N-p). The Hartlap factor
    fixes only the mean of the inverse covariance, so its chi2 tail is
    optimistic. Using N=64 is conservative for inverse-covariance combinations
    of several independent jackknife partitions.
    """
    dfd = n_realizations - dimension
    value = raw_chi2 * dfd / (dimension * (n_realizations - 1))
    return float(
        mpmath.betainc(dfd / 2, dimension / 2, 0, dfd / (dfd + dimension * value), regularized=True)
    )


def recover_second_component(total_signal, total_covariance, first_signal, first_covariance):
    total_precision = pinv(total_covariance)
    first_precision = pinv(first_covariance)
    second_precision = total_precision - first_precision
    second_covariance = pinv(second_precision)
    second_signal = second_covariance @ (
        total_precision @ total_signal - first_precision @ first_signal
    )
    return second_signal, second_covariance


def null_test(signal, covariance, mask):
    values = np.asarray(signal)[mask]
    subcovariance = covariance[np.ix_(mask, mask)]
    dimension = int(mask.sum())
    raw = float(values @ pinv(subcovariance) @ values)
    alpha = hartlap_factor(dimension)
    corrected = alpha * raw
    one = np.ones(dimension)
    precision = pinv(subcovariance)
    mean_error = float((one @ precision @ one) ** -0.5)
    mean = float(mean_error**2 * (one @ precision @ values))
    residual = values - mean
    residual_raw = float(residual @ precision @ residual)
    residual_corrected = alpha * residual_raw
    return {
        "n_bins": dimension,
        "hartlap_factor": alpha,
        "raw_chi2": raw,
        "hartlap_chi2": corrected,
        "hartlap_p_value": chi2_survival(corrected, dimension),
        "hotelling_p_value": hotelling_survival(raw, dimension),
        "mean": mean,
        "mean_error": mean_error,
        "constant_subtracted_hartlap_chi2": residual_corrected,
        "constant_subtracted_dof": dimension - 1,
        "constant_subtracted_hartlap_p_value": chi2_survival(residual_corrected, dimension - 1),
    }


def cutoff_transform_matrix(radius, cutoff, nquad=1200):
    """Linear deprojection with DeltaSigma set to zero above cutoff."""
    nodes, weights = np.polynomial.legendre.leggauss(nquad)
    theta = (nodes + 1) * np.pi / 4
    weights = weights * np.pi / 4
    log_radius = np.log(radius)
    matrix = np.zeros((len(radius), len(radius)))
    gravitational_constant = 4.30091e-6  # kpc (km/s)^2 / Msun
    for row, projected_radius in enumerate(radius):
        integration_radius = projected_radius / np.sin(theta)
        for value, log_value, weight in zip(
            integration_radius, np.log(integration_radius), weights
        ):
            if value > cutoff:
                continue
            index = np.searchsorted(log_radius, log_value) - 1
            index = max(0, min(index, len(radius) - 2))
            fraction = (log_value - log_radius[index]) / (log_radius[index + 1] - log_radius[index])
            matrix[row, index] += weight * (1 - fraction)
            matrix[row, index + 1] += weight * fraction
        matrix[row] *= 4 * gravitational_constant * projected_radius * 1000 * 1e6
    return matrix


def hartlap_fit(signal, covariance, radius):
    result = fit(signal, covariance, radius)
    alpha = hartlap_factor(result["n_bins"])
    scale = alpha**-0.5
    result["hartlap_factor"] = alpha
    result["b_error_raw"] = result["b_error"]
    result["b_over_sigma_raw"] = result["b_over_sigma"]
    result["b_error"] *= scale
    result["a_error"] *= scale
    result["constant_error"] *= scale
    result["b_over_sigma"] *= alpha**0.5
    result["constant_chi2"] *= alpha
    result["linear_chi2"] *= alpha
    return result


def covariance_spectrum(covariance):
    eigenvalues = np.linalg.eigvalsh(covariance)
    positive = eigenvalues[eigenvalues > 0]
    maximum = float(positive.max())
    threshold = RCOND * maximum
    retained = positive[positive > threshold]
    return {
        "dimension": int(len(eigenvalues)),
        "positive_eigenvalues": int(len(positive)),
        "retained_at_rcond_1e-10": int(len(retained)),
        "minimum_positive_eigenvalue": float(positive.min()),
        "maximum_eigenvalue": maximum,
        "condition_number": float(maximum / positive.min()),
    }


def physical_bound(
    signal,
    covariance,
    radius,
    anchor_index,
    target_index,
    mean_redshift=0.23665,
    omega_m=0.3,
    h0=70.0,
):
    r0 = float(radius[anchor_index])
    r1 = float(radius[target_index])
    coefficient = 0.5 * omega_m * h0**2 * (1 + mean_redshift) ** 3
    bound = (r0 / r1) * signal[anchor_index] - coefficient * (r1**2 - r0**3 / r1)
    contrast = float(signal[target_index] - bound)
    vector = np.zeros(len(radius))
    vector[target_index] = 1.0
    vector[anchor_index] = -r0 / r1
    error = float(np.sqrt(vector @ covariance @ vector))
    return {
        "anchor_mpc_h70": r0,
        "target_mpc_h70": r1,
        "mean_density_coefficient_km2_s2_mpc2": coefficient,
        "measured_v2": float(signal[target_index]),
        "lower_bound_v2": float(bound),
        "margin_measured_minus_bound": contrast,
        "margin_error": error,
        "margin_over_error": contrast / error,
    }


def constrained_physical_bound(
    signal, covariance, radius, maximum_radius=1.2, mean_redshift=0.23665, omega_m=0.3, h0=70.0
):
    """Project V2 onto the non-negative-density shell constraints."""
    mask = (radius > 0.3) & (radius < maximum_radius)
    selected_radius = radius[mask]
    values = signal[mask]
    selected_covariance = covariance[np.ix_(mask, mask)]
    precision = pinv(selected_covariance)
    coefficient = 0.5 * omega_m * h0**2 * (1 + mean_redshift) ** 3
    constraints = np.zeros((len(selected_radius) - 1, len(selected_radius)))
    lower = np.zeros(len(selected_radius) - 1)
    for index, (inner, outer) in enumerate(zip(selected_radius[:-1], selected_radius[1:])):
        constraints[index, index] = -inner / outer
        constraints[index, index + 1] = 1.0
        lower[index] = -coefficient * (outer**2 - inner**3 / outer)

    best = None
    n_constraints = len(lower)
    for count in range(n_constraints + 1):
        for active in itertools.combinations(range(n_constraints), count):
            if count == 0:
                candidate = values.copy()
                multipliers = np.empty(0)
            else:
                active_constraints = constraints[list(active)]
                active_lower = lower[list(active)]
                gram = active_constraints @ selected_covariance @ active_constraints.T
                multipliers = pinv(gram) @ (active_lower - active_constraints @ values)
                candidate = values + selected_covariance @ active_constraints.T @ multipliers
            if np.any(multipliers < -1e-8):
                continue
            if np.any(constraints @ candidate < lower - 1e-7):
                continue
            residual = candidate - values
            chi2 = float(residual @ precision @ residual)
            if best is None or chi2 < best[0]:
                best = (chi2, active, candidate)
    if best is None:
        raise RuntimeError("No feasible physical-bound projection found")
    alpha = hartlap_factor(len(selected_radius))
    return {
        "range_mpc_h70": [float(selected_radius[0]), float(selected_radius[-1])],
        "n_bins": int(len(selected_radius)),
        "n_constraints": int(n_constraints),
        "active_constraints": [int(value) for value in best[1]],
        "raw_delta_chi2": float(best[0]),
        "hartlap_factor": alpha,
        "hartlap_delta_chi2": float(alpha * best[0]),
        "measured_v2": [float(value) for value in values],
        "nearest_physical_v2": [float(value) for value in best[2]],
    }


def primary_bin_diagnostics(signal, covariance, mask, radius):
    """Per-bin pulls and leave-one-bin-out Hotelling probabilities."""
    values = np.asarray(signal)[mask]
    subcovariance = covariance[np.ix_(mask, mask)]
    pulls = values / np.sqrt(np.diag(subcovariance))
    leave_one_out = []
    for index in range(len(values)):
        keep = np.arange(len(values)) != index
        kept = values[keep]
        raw = float(kept @ pinv(subcovariance[np.ix_(keep, keep)]) @ kept)
        leave_one_out.append(hotelling_survival(raw, int(keep.sum())))
    return {
        "radius_mpc_h70": [float(value) for value in radius[mask]],
        "pull": [float(value) for value in pulls],
        "leave_one_out_hotelling_p_value": leave_one_out,
    }


def jackknife_covariance(replicates):
    delta = replicates - replicates.mean(axis=0)
    return (len(replicates) - 1) / len(replicates) * delta.T @ delta


def combine(first_signal, first_covariance, second_signal, second_covariance):
    first_precision = pinv(first_covariance)
    second_precision = pinv(second_covariance)
    covariance = pinv(first_precision + second_precision)
    signal = covariance @ (first_precision @ first_signal + second_precision @ second_signal)
    return signal, covariance


def three_catalogue_difference(stem):
    """Combine paired LOW−HIGH differences over independent footprints."""
    component = {"cross_sigma": "cross", "delta_sigma": "tangential"}[stem]
    region = DATA / "lensing/regions/desy3"
    with np.load(region / "low30.npz") as low, np.load(region / "high30.npz") as high:
        des_signal = low[component] - high[component]
        des_covariance = jackknife_covariance(low[component + "_jk"] - high[component + "_jk"])
    decade = read(DECADE / f"low30_minus_high30_{stem}.csv")
    decade_covariance = np.load(DECADE / f"low30_minus_high30_{stem}_covariance.npy")
    return combine(np.asarray(decade["ds"]), decade_covariance, des_signal, des_covariance)


def cross_slope_bound(matrix, radius, cross, cross_covariance, tangential, tangential_covariance):
    """Pass the cross component through the fiducial deprojection and slope fit."""
    cross_fit = hartlap_fit(matrix @ cross, matrix @ cross_covariance @ matrix.T, radius)
    tangential_fit = hartlap_fit(
        matrix @ tangential, matrix @ tangential_covariance @ matrix.T, radius
    )
    b_cross = cross_fit["b_dV2_dlnR"]
    b_tangential = tangential_fit["b_dV2_dlnR"]
    return {
        "cross": cross_fit,
        "tangential": tangential_fit,
        "cross_over_tangential": float(b_cross / b_tangential),
        "tangential_minus_cross": float(b_tangential - b_cross),
    }


def main():
    OUT = output_dir()
    first = read(TOTAL / "low30_delta_sigma.csv")
    radius = np.asarray(first["R_mpc_h70"], float)
    full_mask = np.ones(len(radius), dtype=bool)
    inside_1mpc_mask = radius < 1.0
    core_mask = (radius > 0.3) & (radius < 1.0)
    report = {
        "hartlap": {
            "n_jackknife": N_JACKKNIFE,
            "full_20_bin_factor": hartlap_factor(20),
            "inside_1mpc_13_bin_factor": hartlap_factor(int(inside_1mpc_mask.sum())),
            "primary_5_bin_factor": hartlap_factor(5),
        },
        "cross_component": {},
        "outer_delta_sigma": {},
        "radial_cut_slopes": {},
        "physical_bound": {},
        "covariance_spectra": {},
    }

    fiducial_matrix = transform_matrix(radius, tail="rminus1")
    cutoff_matrices = {
        "cut_2mpc": cutoff_transform_matrix(radius, 2.0),
        "cut_3mpc": cutoff_transform_matrix(radius, 3.0),
    }

    for sample in SAMPLES:
        total_cross = read(TOTAL / f"{sample}_cross_sigma.csv")
        total_cross_covariance = np.load(TOTAL / f"{sample}_cross_sigma_covariance.npy")
        decade_cross = read(DECADE / sample / "cross_sigma.csv")
        decade_cross_covariance = np.load(DECADE / sample / "cross_sigma_covariance.npy")
        des_cross, des_cross_covariance = recover_second_component(
            np.asarray(total_cross["signal"]),
            total_cross_covariance,
            np.asarray(decade_cross["ds"]),
            decade_cross_covariance,
        )
        report["cross_component"][sample] = {}
        for name, values, covariance in (
            ("combined", np.asarray(total_cross["signal"]), total_cross_covariance),
            ("decade", np.asarray(decade_cross["ds"]), decade_cross_covariance),
            ("des_y3", des_cross, des_cross_covariance),
        ):
            report["cross_component"][sample][name] = {
                "full": null_test(values, covariance, full_mask),
                "inside_1mpc": null_test(values, covariance, inside_1mpc_mask),
                "primary": null_test(values, covariance, core_mask),
            }
            if name == "combined":
                report["cross_component"][sample][name]["primary_bins"] = primary_bin_diagnostics(
                    values, covariance, core_mask, radius
                )

        delta_sigma = read(TOTAL / f"{sample}_delta_sigma.csv")
        delta_covariance = np.load(TOTAL / f"{sample}_delta_sigma_covariance.npy")
        values = np.asarray(delta_sigma["signal"])
        outer_mask = radius > 3.0
        report["outer_delta_sigma"][sample] = null_test(values, delta_covariance, outer_mask)
        report["outer_delta_sigma"][sample]["bins"] = [
            {
                "radius_mpc_h70": float(r_value),
                "delta_sigma": float(signal_value),
                "error": float(error_value),
                "radius_times_delta_sigma": float(r_value * signal_value),
            }
            for r_value, signal_value, error_value in zip(
                radius[outer_mask],
                values[outer_mask],
                np.sqrt(np.diag(delta_covariance))[outer_mask],
            )
        ]
        report["radial_cut_slopes"][sample] = {}
        for name, matrix in {
            "fiducial_5mpc_rminus1": fiducial_matrix,
            **cutoff_matrices,
        }.items():
            v2_values = matrix @ values
            v2_covariance = matrix @ delta_covariance @ matrix.T
            report["radial_cut_slopes"][sample][name] = hartlap_fit(
                v2_values, v2_covariance, radius
            )

        v2_table = read(V2 / f"{sample}_v2.csv")
        v2_covariance = np.load(V2 / f"{sample}_v2_covariance.npy")
        v2_values = np.asarray(v2_table["V2_km2_s2"])
        anchor_index = int(np.argmin(np.abs(radius - 0.7063)))
        targets = [
            int(np.argmin(np.abs(radius - 0.8891))),
            int(np.argmin(np.abs(radius - 1.1194))),
        ]
        report["physical_bound"][sample] = {
            "pairwise": [
                physical_bound(v2_values, v2_covariance, radius, anchor_index, target)
                for target in targets
            ],
            "constrained_profile": constrained_physical_bound(v2_values, v2_covariance, radius),
        }

        report["covariance_spectra"][sample] = {
            "delta_sigma_20": covariance_spectrum(delta_covariance),
            "cross_20": covariance_spectrum(total_cross_covariance),
            "v2_20": covariance_spectrum(v2_covariance),
            "v2_primary_5": covariance_spectrum(v2_covariance[np.ix_(core_mask, core_mask)]),
        }

    # Recover the LOW30-HIGH30 DeltaSigma difference from the square fiducial
    # transform, then apply the same radial cut transforms.
    difference_v2 = read(V2 / "low30_minus_high30_v2.csv")
    difference_covariance = np.load(V2 / "low30_minus_high30_v2_covariance.npy")
    inverse_transform = pinv(fiducial_matrix)
    difference_delta = inverse_transform @ np.asarray(difference_v2["V2_km2_s2"])
    difference_delta_covariance = inverse_transform @ difference_covariance @ inverse_transform.T
    report["radial_cut_slopes"]["low30_minus_high30"] = {}
    for name, matrix in {
        "fiducial_5mpc_rminus1": fiducial_matrix,
        **cutoff_matrices,
    }.items():
        values = matrix @ difference_delta
        covariance = matrix @ difference_delta_covariance @ matrix.T
        report["radial_cut_slopes"]["low30_minus_high30"][name] = hartlap_fit(
            values, covariance, radius
        )

    # Cross-component slope bound (Section 5.1): treat the measured cross
    # component as a DeltaSigma signal and pass it through the fiducial
    # transform and primary-interval fit, next to the tangential slope.
    report["cross_slopes"] = {"samples": {}}
    for sample in SAMPLES:
        total_cross = read(TOTAL / f"{sample}_cross_sigma.csv")
        total_delta = read(TOTAL / f"{sample}_delta_sigma.csv")
        decade_cross = read(DECADE / sample / "cross_sigma.csv")
        decade_delta = read(DECADE / sample / "delta_sigma.csv")
        decade_radius_col = "rp" if "rp" in decade_cross.dtype.names else "R_mpc_h70"
        if not np.allclose(np.asarray(decade_cross[decade_radius_col]), radius):
            raise ValueError(f"{sample}: DECADE and combined radial grids differ")
        report["cross_slopes"]["samples"][sample] = {
            "combined": cross_slope_bound(
                fiducial_matrix,
                radius,
                np.asarray(total_cross["signal"]),
                np.load(TOTAL / f"{sample}_cross_sigma_covariance.npy"),
                np.asarray(total_delta["signal"]),
                np.load(TOTAL / f"{sample}_delta_sigma_covariance.npy"),
            ),
            "decade": cross_slope_bound(
                fiducial_matrix,
                radius,
                np.asarray(decade_cross["ds"]),
                np.load(DECADE / sample / "cross_sigma_covariance.npy"),
                np.asarray(decade_delta["ds"]),
                np.load(DECADE / sample / "delta_sigma_covariance.npy"),
            ),
        }
    decade_pair = {
        stem: (
            np.asarray(read(DECADE / f"low30_minus_high30_{stem}.csv")["ds"]),
            np.load(DECADE / f"low30_minus_high30_{stem}_covariance.npy"),
        )
        for stem in ("cross_sigma", "delta_sigma")
    }
    report["cross_slopes"]["low30_minus_high30"] = {
        "decade": cross_slope_bound(
            fiducial_matrix, radius, *decade_pair["cross_sigma"], *decade_pair["delta_sigma"]
        ),
    }
    report["cross_slopes"]["low30_minus_high30"]["decade"]["cross_null"] = {
        "full": null_test(*decade_pair["cross_sigma"], full_mask),
        "inside_1mpc": null_test(*decade_pair["cross_sigma"], inside_1mpc_mask),
        "primary": null_test(*decade_pair["cross_sigma"], core_mask),
    }
    three_cross = three_catalogue_difference("cross_sigma")
    three_delta = three_catalogue_difference("delta_sigma")
    if three_cross is not None and three_delta is not None:
        entry = cross_slope_bound(fiducial_matrix, radius, *three_cross, *three_delta)
        reference = json.loads((OUT / "slopes.json").read_text())
        entry["reference_fiducial_b"] = reference["low30_minus_high30"]["b_dV2_dlnR"]
        entry["cross_null"] = {
            "full": null_test(*three_cross, full_mask),
            "inside_1mpc": null_test(*three_cross, inside_1mpc_mask),
            "primary": null_test(*three_cross, core_mask),
        }
        report["cross_slopes"]["low30_minus_high30"]["combined"] = entry

    # DES Y3 versus DECADE tangential consistency, with the 20-bin Hartlap factor.
    comparison = json.loads((DATA / "fits/survey_comparison.json").read_text())
    report["desy3_vs_decade"] = {}
    for sample in SAMPLES:
        record = comparison["samples"][sample]
        raw = record["desy3_vs_decade"]["chi2"]
        dof = record["desy3_vs_decade"]["dof"]
        corrected = hartlap_factor(dof) * raw
        total_delta = read(TOTAL / f"{sample}_delta_sigma.csv")
        decade_delta = read(DECADE / sample / "delta_sigma.csv")
        total_covariance = np.load(TOTAL / f"{sample}_delta_sigma_covariance.npy")
        decade_covariance = np.load(DECADE / sample / "delta_sigma_covariance.npy")
        des_signal, des_covariance = recover_second_component(
            np.asarray(total_delta["signal"]),
            total_covariance,
            np.asarray(decade_delta["ds"]),
            decade_covariance,
        )
        inside_1mpc_test = null_test(
            des_signal - np.asarray(decade_delta["ds"]),
            des_covariance + decade_covariance,
            inside_1mpc_mask,
        )
        report["desy3_vs_decade"][sample] = {
            "raw_chi2": raw,
            "dof": dof,
            "hartlap_chi2": corrected,
            "hartlap_p_value": chi2_survival(corrected, dof),
            "inside_1mpc": inside_1mpc_test,
            "decade_core": record["decade_core"],
            "desy3_core": record["desy3_core"],
        }

    # HEALPix source-footprint areas provide an area-based jackknife scale.
    completeness = json.loads((DATA / "lensing/footprint_area.json").read_text())
    nside = int(completeness["nside"])
    pixel_area = 41252.96124941927 / (12 * nside**2)
    areas = {
        "decade": completeness["n_decade_pixels"] * pixel_area,
        "des_y3": completeness["n_desy3_pixels"] * pixel_area,
    }
    report["jackknife_area_scale"] = {
        key: {
            "footprint_area_deg2": float(area),
            "mean_region_area_deg2": float(area / N_JACKKNIFE),
            "sqrt_mean_region_area_deg": float(np.sqrt(area / N_JACKKNIFE)),
        }
        for key, area in areas.items()
    }
    report["jackknife_area_scale"]["five_mpc_angle_deg"] = {
        "z_0p1": 0.753,
        "z_0p23665": 0.365,
    }

    (OUT / "shear_systematics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
