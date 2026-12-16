"""Draw lens-only R DeltaSigma for matched Mistele and KiDS-1000 controls."""
import json
from survey_paths import WORK


import numpy as np
from scipy.stats import chi2


def read_csv(path):
    return np.genfromtxt(path, delimiter=",", names=True)


ROOT = WORK
GGL = ROOT / "mistele_kids" / "ggl_full"
OUT = ROOT / "mistele_kids" / "comparison"
SAMPLES = ("mistele", "control")
LABELS = {"mistele": "Mistele isolated", "control": "Matched control"}
COLORS = {"mistele": "#7E57C2", "control": "#D77B29"}
MARKERS = {"mistele": "o", "control": "s"}
LINESTYLES = {"mistele": "-", "control": "--"}
OFFSETS = {"mistele": -0.012, "control": 0.012}
PRIMARY = (0.3, 1.0)


def jackknife_covariance(replicates):
    delta = replicates - replicates.mean(axis=0)
    return (len(replicates) - 1) / len(replicates) * delta.T @ delta


def uncertainty(covariance):
    return np.sqrt(np.clip(np.diag(covariance), 0, None))


def build_series(stem):
    """Return the radial grid, jackknife count, and (signal, covariance) per series."""
    input_stem = f"{stem}_before_subtraction"
    tables = {s: read_csv(GGL / s / f"{input_stem}.csv") for s in SAMPLES}
    replicates = {s: np.load(GGL / s / f"{input_stem}_jk_replicates.npy") for s in SAMPLES}
    radius = np.asarray(tables["mistele"]["rp"], float)
    if not np.array_equal(radius, np.asarray(tables["control"]["rp"], float)):
        raise ValueError("Mistele and control radial grids differ")
    n_jackknife = len(replicates["mistele"])
    scaled = {}
    series = {}
    for sample in SAMPLES:
        reps = replicates[sample]
        if reps.shape != (n_jackknife, len(radius)):
            raise ValueError(f"unexpected replicate shape for {sample}: {reps.shape}")
        if not np.allclose(
            uncertainty(jackknife_covariance(reps)), tables[sample]["ds_err"], rtol=1e-6
        ):
            raise ValueError(f"{sample} replicates do not reproduce the tabulated errors")
        scaled[sample] = radius * reps
        series[sample] = (radius * tables[sample]["ds"], jackknife_covariance(scaled[sample]))
    difference = scaled["mistele"] - scaled["control"]
    series["mistele_minus_control"] = (
        series["mistele"][0] - series["control"][0],
        jackknife_covariance(difference),
    )
    return radius, n_jackknife, series


def write_tables(radius, series):
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (signal, covariance) in series.items():
        path = OUT / f"{name}_r_delta_sigma.csv"
        np.savetxt(
            path,
            np.column_stack([radius, signal, uncertainty(covariance)]),
            delimiter=",",
            header="R_mpc_h70,R_DeltaSigma,R_DeltaSigma_error",
            comments="",
        )
        np.save(OUT / f"{name}_r_delta_sigma_covariance.npy", covariance)


def radial_ranges(radius):
    return (
        ("R<0.3", radius < PRIMARY[0]),
        ("0.3<R<1 (primary)", (radius > PRIMARY[0]) & (radius < PRIMARY[1])),
        ("R>=1", radius >= PRIMARY[1]),
        ("all bins", np.ones(len(radius), bool)),
    )


def report_nulls(radius, n_jackknife, rows):
    """Print chi2/bins and p against zero, with the Hartlap correction, per radial range."""
    ranges = radial_ranges(radius)
    print(f"{'':26s}" + "".join(f"{name:>22s}" for name, _ in ranges))
    results = {}
    for label, (signal, covariance) in rows:
        cells = []
        results[label] = {}
        for name, select in ranges:
            y, c = signal[select], covariance[np.ix_(select, select)]
            alpha = (n_jackknife - len(y) - 2) / (n_jackknife - 1)
            value = float(y @ (alpha * np.linalg.pinv(c, rcond=1e-10)) @ y)
            cells.append(f"{value:.1f}/{len(y)} p={chi2.sf(value, len(y)):.2g}")
            results[label][name] = {
                "n_bins": int(len(y)),
                "hartlap_chi2": value,
                "p": float(chi2.sf(value, len(y))),
            }
        print(f"{label:26s}" + "".join(f"{cell:>22s}" for cell in cells))
    return results


def report_means(radius, series):
    """Covariance-weighted R DeltaSigma means per radial range (raw jackknife errors).

    The paired significance uses the Mistele-minus-control profile and its
    shared-jackknife covariance; the suppression compares the two stack means.
    """
    results = {}
    for name, select in radial_ranges(radius)[:3]:
        entry = {}
        for sample in (*SAMPLES, "mistele_minus_control"):
            signal, covariance = series[sample]
            precision = np.linalg.pinv(covariance[np.ix_(select, select)], rcond=1e-10)
            one = np.ones(select.sum())
            error = float((one @ precision @ one) ** -0.5)
            entry[sample] = {
                "mean": float(error**2 * (one @ precision @ signal[select])),
                "error": error,
            }
        difference = entry["mistele_minus_control"]
        entry["suppression"] = 1 - entry["mistele"]["mean"] / entry["control"]["mean"]
        entry["paired_sigma"] = difference["mean"] / difference["error"]
        results[name] = entry
        print(
            f"{name:20s} Mistele {entry['mistele']['mean']:.2f}+-{entry['mistele']['error']:.2f}"
            f"  control {entry['control']['mean']:.2f}+-{entry['control']['error']:.2f}"
            f"  suppression {100 * entry['suppression']:.0f}%"
            f"  paired {entry['paired_sigma']:+.1f} sigma"
        )
    return results


if __name__ == "__main__":
    radius, n_jackknife, series = build_series("delta_sigma")
    _, _, cross = build_series("cross_sigma")
    write_tables(radius, series)
    nulls = report_nulls(
        radius,
        n_jackknife,
        (
            ("R DeltaSigma  M-C", series["mistele_minus_control"]),
            ("R DeltaSigma_x  M-C", cross["mistele_minus_control"]),
            ("R DeltaSigma_x  Mistele", cross["mistele"]),
            ("R DeltaSigma_x  control", cross["control"]),
        ),
    )
    means = report_means(radius, series)
    metadata = json.loads((GGL / "metadata.json").read_text())
    (OUT / "r_delta_sigma_summary.json").write_text(
        json.dumps(
            {
                "quantity": "R DeltaSigma [Mpc Msun pc^-2 / h70]",
                "n_lens": {s: metadata["tangential"][s.upper()]["n_lens"] for s in SAMPLES},
                "n_jackknife": n_jackknife,
                "means": means,
                "null_tests": nulls,
            },
            indent=2,
        )
    )
