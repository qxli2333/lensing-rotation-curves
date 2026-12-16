"""Combine independent footprints, retaining paired noise/baseline covariance."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2

from .geometry import deprojection_matrix, jkcov

NAMES = ("spec", "noisy")


def combine(values, covariances):
    precision = [np.linalg.pinv(c, rcond=1e-10) for c in covariances]
    covariance = np.linalg.pinv(sum(precision), rcond=1e-10)
    weights = [covariance @ p for p in precision]
    return sum(w @ y for w, y in zip(weights, values)), covariance, weights


def fit_profile(r, y, covariance, n_jk, *, rmin=0.3, rmax=1.0):
    mask = (r > rmin) & (r < rmax)
    yy, cc = y[mask], covariance[np.ix_(mask, mask)]
    eigenvalues = np.linalg.eigvalsh(cc)
    rank = int(np.count_nonzero(eigenvalues > eigenvalues.max() * 1e-10))
    if rank != len(yy) or n_jk <= len(yy) + 2:
        raise ValueError("Primary-interval covariance lacks full rank or enough jackknife regions")
    hartlap = (n_jk - len(yy) - 2) / (n_jk - 1)
    precision = np.linalg.pinv(cc, rcond=1e-10) * hartlap
    constant_design = np.ones((len(yy), 1))
    linear_design = np.column_stack((np.ones(len(yy)), np.log(r[mask] / 0.5)))
    outputs = {}
    for label, design in [("constant", constant_design), ("linear", linear_design)]:
        parameter_cov = np.linalg.inv(design.T @ precision @ design)
        parameters = parameter_cov @ design.T @ precision @ yy
        residual = yy - design @ parameters
        statistic = float(residual @ precision @ residual)
        dof = len(yy) - len(parameters)
        outputs[label] = {
            "parameters": parameters.tolist(),
            "errors": np.sqrt(np.diag(parameter_cov)).tolist(),
            "parameter_covariance": parameter_cov.tolist(),
            "chi2": statistic,
            "dof": dof,
            "p_value": float(chi2.sf(statistic, dof)),
        }
    b, error = outputs["linear"]["parameters"][1], outputs["linear"]["errors"][1]
    return {
        "range_mpc_h70": [rmin, rmax],
        "strict_inequalities": True,
        "covariance_rank": rank,
        "hartlap_approximation": hartlap,
        "b_dprofile_dlnR": b,
        "b_error": error,
        "b_over_sigma": b / error,
        **outputs,
    }


def null_test(r, y, covariance, n_jk):
    mask = (r > 0.3) & (r < 1)
    c = covariance[np.ix_(mask, mask)]
    rank = np.linalg.matrix_rank(c, tol=np.linalg.eigvalsh(c).max() * 1e-10)
    h = (n_jk - rank - 2) / (n_jk - 1)
    statistic = float(y[mask] @ np.linalg.pinv(c, rcond=1e-10) @ y[mask] * h)
    return {"chi2": statistic, "dof": int(rank), "p_value": float(chi2.sf(statistic, rank))}


def load_region(
    root, region, estimator, *, components=("delta_sigma", "cross_sigma"), allow_incomplete=False
):
    directory = root / region
    metadata = json.loads((directory / "metadata.json").read_text())
    if metadata["smoke_test"] or (metadata["status"] != "complete" and not allow_incomplete):
        raise ValueError(f"{region} is incomplete or only a smoke test")
    result, r = {}, None
    for component in components:
        for name in NAMES:
            if allow_incomplete and component not in metadata.get("branches", {}).get(name, {}):
                raise ValueError(f"{region}/{name}/{component} was not marked complete")
            stem = f"{component}_{estimator}"
            table = np.genfromtxt(directory / name / f"{stem}.csv", delimiter=",", names=True)
            replicas = np.load(directory / name / f"{stem}_jk_replicates.npy")
            radii = np.asarray(table["rp"], float)
            if r is not None:
                np.testing.assert_allclose(radii, r, rtol=1e-12)
            r = radii
            y = np.asarray(table["ds"], float)
            if not np.isfinite(y).all():
                raise ValueError(f"{region}/{name}/{component} has non-finite bins")
            if len(replicas) != metadata["n_jackknife"]:
                raise ValueError("Jackknife vector count does not match metadata")
            result[component, name] = (y, replicas)
    return r, result, metadata


def analyze_estimator(
    root,
    regions,
    out,
    estimator,
    *,
    components=("delta_sigma", "cross_sigma"),
    allow_incomplete=False,
):
    data, metadata, r = {}, {}, None
    for region in regions:
        rr, data[region], metadata[region] = load_region(
            root, region, estimator, components=components, allow_incomplete=allow_incomplete
        )
        if r is not None:
            np.testing.assert_allclose(rr, r, rtol=1e-12)
        r = rr
    hashes = {m["catalog_noisy_z_sha256"] for m in metadata.values()}
    if len(hashes) != 1:
        raise ValueError("Footprints used different noise realizations")
    n_jk = min(m["n_jackknife"] for m in metadata.values())
    matrices = {
        "delta_sigma": np.eye(len(r)),
        "r_delta_sigma": np.diag(r),
        "v2": deprojection_matrix(r),
        "v2_tail_zero": deprojection_matrix(r, tail="zero"),
        "v2_tail_rminus2": deprojection_matrix(r, tail="rminus2"),
    }
    summary, plotted = {}, {}
    for label, matrix in matrices.items():
        for component in components:
            combined, weight, transformed_reps = {}, {}, {}
            fits = {}
            for name in NAMES:
                values, covs, reps = [], [], []
                for region in regions:
                    y, jk = data[region][component, name]
                    values.append(matrix @ y)
                    reps.append(jk @ matrix.T)
                    covs.append(jkcov(reps[-1]))
                y, covariance, weights = combine(values, covs)
                combined[name], weight[name], transformed_reps[name] = y, weights, reps
                fits[name] = (
                    null_test(r, y, covariance, n_jk)
                    if component == "cross_sigma"
                    else fit_profile(r, y, covariance, n_jk)
                )
                prefix = out / f"{component}_{label}_{name}"
                np.savetxt(
                    prefix.with_suffix(".csv"),
                    np.column_stack((r, y, np.sqrt(np.diag(covariance)))),
                    delimiter=",",
                    header="R_mpc_h70,profile,error",
                    comments="",
                )
                np.save(str(prefix) + "_covariance.npy", covariance)
                if label in ("r_delta_sigma", "v2") and component == "delta_sigma":
                    plotted[label, name] = (y, covariance)
            # Use each sample's OWN regional combination matrices. This makes
            # the paired mean exactly noisy_combined - spec_combined while
            # retaining the shared-region/source covariance in its uncertainty.
            difference = combined["noisy"] - combined["spec"]
            paired_cov = sum(
                jkcov(
                    transformed_reps["noisy"][i] @ weight["noisy"][i].T
                    - transformed_reps["spec"][i] @ weight["spec"][i].T
                )
                for i in range(len(regions))
            )
            fits["noisy_minus_spec"] = (
                null_test(r, difference, paired_cov, n_jk)
                if component == "cross_sigma"
                else fit_profile(r, difference, paired_cov, n_jk)
            )
            prefix = out / f"{component}_{label}_noisy_minus_spec"
            np.savetxt(
                prefix.with_suffix(".csv"),
                np.column_stack((r, difference, np.sqrt(np.diag(paired_cov)))),
                delimiter=",",
                header="R_mpc_h70,profile,error",
                comments="",
            )
            np.save(str(prefix) + "_covariance.npy", paired_cov)
            summary[label, component] = fits
    serial = {f"{label}/{component}": fits for (label, component), fits in summary.items()}
    (out / "fit_summary.json").write_text(json.dumps(serial, indent=2))
    (out / "analysis_scope.json").write_text(
        json.dumps(
            {
                "regions": regions,
                "components": list(components),
                "allow_incomplete_job_with_completed_components": allow_incomplete,
                "source_job_status": {region: metadata[region]["status"] for region in regions},
            },
            indent=2,
        )
    )
    if "delta_sigma" not in components:
        return serial, metadata
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, label, ylabel in zip(
        axes,
        ("r_delta_sigma", "v2"),
        (
            r"$R\Delta\Sigma\ [\mathrm{Mpc}\,M_\odot/\mathrm{pc}^2]$",
            r"$V^2\ [(\mathrm{km}/\mathrm{s})^2]$",
        ),
    ):
        for name, display, color in [
            ("spec", "Zero-noise DESI", "C0"),
            ("noisy", "One KiDS-like noise draw", "C1"),
        ]:
            y, c = plotted[label, name]
            ax.errorbar(r, y, np.sqrt(np.diag(c)), fmt="o-", ms=3, color=color, label=display)
        ax.axvspan(0.3, 1, color="gray", alpha=0.12)
        ax.axhline(0, color="black", lw=0.7)
        ax.set(xscale="log", xlim=(0.05, 2), xlabel=r"$R\ [\mathrm{Mpc}/h_{70}]$", ylabel=ylabel)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=180)
    fig.savefig(out / "comparison.pdf")
    plt.close(fig)
    return serial, metadata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--regions", nargs="+", default=["ngc", "sgc", "desy3"])
    p.add_argument(
        "--allow-missing-cross",
        action="store_true",
        help="Analyze completed tangential components from stopped jobs; cross tests use only available regions and are explicitly incomplete",
    )
    args = p.parse_args()
    out = args.run_dir / "analysis"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    out.mkdir()
    analyses = {}
    cross_regions = list(args.regions)
    if args.allow_missing_cross:
        cross_regions = []
        for region in args.regions:
            m = json.loads((args.run_dir / "ggl" / region / "metadata.json").read_text())
            if all("cross_sigma" in m["branches"][name] for name in NAMES):
                cross_regions.append(region)
    for estimator in ("after_subtraction", "before_subtraction"):
        directory = out / estimator
        directory.mkdir()
        analyses[estimator], metadata = analyze_estimator(
            args.run_dir / "ggl",
            args.regions,
            directory,
            estimator,
            components=("delta_sigma",)
            if args.allow_missing_cross
            else ("delta_sigma", "cross_sigma"),
            allow_incomplete=args.allow_missing_cross,
        )
        if args.allow_missing_cross and cross_regions:
            cross_out = directory / "cross_available_regions"
            cross_out.mkdir()
            cross_fits, _ = analyze_estimator(
                args.run_dir / "ggl",
                cross_regions,
                cross_out,
                estimator,
                components=("cross_sigma",),
                allow_incomplete=True,
            )
            analyses[estimator].update(cross_fits)
    catalogue = json.loads((args.run_dir / "catalog" / "catalog_summary.json").read_text())
    fit = analyses["after_subtraction"]["v2/delta_sigma"]
    cross = analyses["after_subtraction"].get("v2/cross_sigma", {}).get("noisy")
    noisy = fit["noisy"]
    flat = noisy["constant"]["p_value"] >= 0.05 and noisy["constant"]["parameters"][0] > 0
    lines = [
        "# DESI with one KiDS-like redshift-noise realization",
        "",
        f'Validation status: tangential regions = {", ".join(args.regions)}; available cross-component regions = {", ".join(cross_regions) or "none"}.',
        (
            "CROSS VALIDATION INCOMPLETE: do not interpret the available-region cross test as validation of the full combined tangential result."
            if cross_regions != list(args.regions)
            else "Both components are available for every region."
        ),
        "",
        "Primary estimator: random-subtracted; all three original source regions, unless listed otherwise.",
        f'Regions: {", ".join(args.regions)}. Seed: {catalogue["seed"]}. Noise: sigma_z=0.018(1+z_spec).',
        "",
        f'Observed-pool isolation selection: zero noise {catalogue["n_isolated_spec"]:,}; noisy {catalogue["n_isolated_noisy"]:,}; intersection {catalogue["n_isolated_intersection"]:,}.',
        "",
        "Fits use signed V² = a + b ln(R/0.5 Mpc), 0.3<R<1 Mpc/h70.",
        "",
        "| Profile | b [(km/s)²] | b/error | Constant-profile p |",
        "|---|---:|---:|---:|",
    ]
    for name in ("spec", "noisy", "noisy_minus_spec"):
        s = fit[name]
        lines.append(
            f'| {name} | {s["b_dprofile_dlnR"]:.1f} ± {s["b_error"]:.1f} | {s["b_over_sigma"]:.2f} | {s["constant"]["p_value"]:.4g} |'
        )
    lines.extend(
        [
            "",
            f"Noisy-profile compatibility with a positive constant V² at the 5% goodness-of-fit threshold: {flat}.",
            (
                f'Noisy deprojected cross-component null p (primary interval, ONLY {", ".join(cross_regions)}): {cross["p_value"]:.4g}.'
                if cross is not None
                else "Cross-component null test unavailable."
            ),
            "",
            "A passing constant-profile fit means compatibility, not evidence for equivalence to an indefinitely flat circular-velocity curve. Inspect slope precision, paired change, cross tests and direct R DeltaSigma fits together.",
            "",
            "The paired b in the difference row is the slope of the paired profile difference, fitted with its own covariance. It is not the numerical difference of two separately weighted fitted b values.",
            "",
            "Fixed DESI FastSpecFit masses; no group-central preselection; final lens cut logMstar<11.1 and 0.1<z_branch<0.5. Every valid-mass good BGS spectrum remains in the neighbour pool, including objects outside these lens cuts. No lens-redshift PDF integration is applied.",
            "",
            "Limitations: one noise draw does not estimate noise-realization scatter. The spectroscopic reference is isolation in the observed BGS pool, not truth-level isolation; flux limits, unobserved neighbours and survey boundaries remain. DESI masses and source calibrations differ from KiDS. The noisy and reference samples may have different mass/redshift distributions. This experiment includes both selection and lensing-distance effects.",
            "",
            "Covariances preserve shared jackknife replicates within each footprint and combine disjoint footprints. Finite-jackknife Hartlap factors use the smallest regional jackknife count; after combining footprints this is an approximation, recorded alongside the raw saved covariance. Outer-continuation and no-random-subtraction checks are saved separately.",
            "",
        ]
    )
    (out / "report.md").write_text("\n".join(lines))
    (out / "summary.json").write_text(
        json.dumps(
            {
                "status": (
                    "tangential_complete_cross_incomplete"
                    if cross_regions != list(args.regions)
                    else "complete"
                ),
                "regions": args.regions,
                "cross_regions": cross_regions,
                "catalogue": catalogue,
                "region_metadata": metadata,
                "fits": analyses,
            },
            indent=2,
        )
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
