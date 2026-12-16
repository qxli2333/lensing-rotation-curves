"""Combine bgs faint."""
from __future__ import annotations

import json

from survey_paths import WORK
import numpy as np

ROOT = WORK
BF_DIR = ROOT / "ggl_bf"
BASE_FID = ROOT / "ggl_total_fiducial"
OUT = BF_DIR / "total_combined"
V2_OUT = BF_DIR / "total_v2"


REGIONS = [BF_DIR / "ngc", BF_DIR / "sgc", BF_DIR / "desy3"]
REGION_NAMES = ["decade_ngc", "decade_sgc", "desy3"]
SAMPLES = ["low30", "middle40", "high30"]
G_CONST = 4.30091e-6  # kpc (km/s)^2 / Msun
N_JK = 64
HARTLAP_5BIN = (N_JK - 5 - 2) / (N_JK - 1)  # 57 / 63 = 0.90476


def read_csv(path):
    a = np.genfromtxt(path, delimiter=",", names=True)
    return a, np.asarray(a["ds"], float)


def jkcov(reps):
    d = reps - reps.mean(0)
    return (len(reps) - 1) / len(reps) * (d.T @ d)


def pinv(c):
    return np.linalg.pinv(c, rcond=1e-10)


def combine(y1, c1, y2, c2):
    p1 = pinv(c1)
    p2 = pinv(c2)
    c = pinv(p1 + p2)
    return c @ (p1 @ y1 + p2 @ y2), c


def combine_many(vals):
    y, c = vals[0]
    for yy, cc in vals[1:]:
        y, c = combine(y, c, yy, cc)
    return y, c


def transform_matrix(r, tail="rminus1", nquad=1200):
    u, w = np.polynomial.legendre.leggauss(nquad)
    theta = (u + 1) * np.pi / 4
    w = w * np.pi / 4
    lr = np.log(r)
    A = np.zeros((len(r), len(r)))
    for a, R in enumerate(r):
        x = R / np.sin(theta)
        lx = np.log(x)
        for q, (xx, ll, ww) in enumerate(zip(x, lx, w)):
            if xx >= r[-1]:
                if tail == "rminus1":
                    A[a, -1] += ww * r[-1] / xx
                elif tail == "rminus2":
                    A[a, -1] += ww * (r[-1] / xx) ** 2
            else:
                j = np.searchsorted(lr, ll) - 1
                j = max(0, min(j, len(r) - 2))
                t = (ll - lr[j]) / (lr[j + 1] - lr[j])
                A[a, j] += ww * (1 - t)
                A[a, j + 1] += ww * t
        A[a] *= 4 * G_CONST * (R * 1000) * 1e6
    return A


def hartlap_fit(signal, covariance, radius, range_min=0.3, range_max=1.0):
    mask = (radius > range_min) & (radius < range_max)
    values = signal[mask]
    subcov = covariance[np.ix_(mask, mask)]
    precision = pinv(subcov) * HARTLAP_5BIN
    x = np.log(radius[mask] / 0.5)

    x0 = np.ones((len(x), 1))
    c0 = pinv(x0.T @ precision @ x0)
    b0 = c0 @ x0.T @ precision @ values
    res0 = values - x0 @ b0

    X = np.column_stack([np.ones(len(x)), x])
    cp = pinv(X.T @ precision @ X)
    bp = cp @ X.T @ precision @ values
    res = values - X @ bp

    b_val = float(bp[1])
    b_err = float(np.sqrt(cp[1, 1]))
    return {
        "range_mpc_h70": f"{range_min}<R<{range_max}",
        "n_bins": int(mask.sum()),
        "hartlap_factor": float(HARTLAP_5BIN),
        "constant": float(b0[0]),
        "constant_error": float(np.sqrt(c0[0, 0])),
        "constant_chi2": float(res0 @ precision @ res0),
        "constant_dof": int(len(x) - 1),
        "a_at_0p5mpc": float(bp[0]),
        "a_error": float(np.sqrt(cp[0, 0])),
        "b_dV2_dlnR": b_val,
        "b_error": b_err,
        "b_over_sigma": float(b_val / b_err) if b_err > 0 else 0.0,
        "linear_chi2": float(res @ precision @ res),
        "linear_dof": int(len(x) - 2),
    }


def core_amplitude(signal, covariance, radius, r_min=0.3, r_max=1.0):
    q = (radius > r_min) & (radius < r_max)
    subcov = covariance[np.ix_(q, q)]
    p = pinv(subcov)
    one = np.ones(q.sum())
    e = float((one @ p @ one) ** -0.5)
    m = float(e * e * (one @ p @ signal[q]))
    return {"mean": m, "error": e, "snr": float(m / e) if e > 0 else 0.0}


def save_csv(path, radius, signal, covariance):
    header = "R_mpc_h70,signal,error"
    err = np.sqrt(np.maximum(0.0, np.diag(covariance)))
    np.savetxt(path, np.c_[radius, signal, err], delimiter=",", header=header, comments="")


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    V2_OUT.mkdir(exist_ok=True, parents=True)
    print("=== Step 6 Extension: Full Combination of DECADE + DES Y3 for BF Environment ===")
    r = np.asarray(read_csv(REGIONS[0] / "low30" / "delta_sigma.csv")[0]["rp"])
    A_rminus1 = transform_matrix(r, "rminus1")

    summary = {
        "name": "step6_bf_total_decade_plus_desy3",
        "description": "DECADE (NGC + SGC) + disjoint DES Y3 for BGS_FAINT redefined environment",
        "n_jackknife": N_JK,
        "samples": {},
        "cross_shear_null": {},
    }

    # Store deprojected signals and replicates per region and sample
    stored_v2 = {s: [] for s in SAMPLES}

    for s in SAMPLES:
        # Combine delta_sigma across regions
        ds_vals = []
        for reg in REGIONS:
            tab, ds = read_csv(reg / s / "delta_sigma.csv")
            cov = np.load(reg / s / "delta_sigma_covariance.npy")
            rep = np.load(reg / s / "delta_sigma_jk_replicates.npy")
            ds_vals.append((ds, cov))

            # Deproject replicates to V^2
            vr = rep @ A_rminus1.T
            c_v2 = jkcov(vr)
            y_v2 = A_rminus1 @ ds
            stored_v2[s].append((y_v2, vr, c_v2))

        # Total combined DeltaSigma
        y_ds_tot, c_ds_tot = combine_many(ds_vals)
        save_csv(OUT / f"{s}_delta_sigma.csv", r, y_ds_tot, c_ds_tot)
        np.save(OUT / f"{s}_delta_sigma_covariance.npy", c_ds_tot)

        # Total combined V^2
        y_v2_tot, c_v2_tot = combine_many([(q[0], q[2]) for q in stored_v2[s]])
        save_csv(V2_OUT / f"{s}_v2.csv", r, y_v2_tot, c_v2_tot)
        np.save(V2_OUT / f"{s}_v2_covariance.npy", c_v2_tot)

        fit_res = hartlap_fit(y_v2_tot, c_v2_tot, r)
        core_res = core_amplitude(y_ds_tot, c_ds_tot, r)
        summary["samples"][s] = {
            "delta_sigma_core": core_res,
            "v2_fit": fit_res,
        }
        print(
            f"{s.upper()} Total: b = {fit_res['b_dV2_dlnR']:.1f} +/- {fit_res['b_error']:.1f} (SNR={fit_res['b_over_sigma']:.2f})"
        )

    # Paired difference LOW30 - HIGH30 preserving intra-region jackknife covariance
    diff_vals = []
    for k in range(len(REGIONS)):
        y_diff = stored_v2["low30"][k][0] - stored_v2["high30"][k][0]
        rep_diff = stored_v2["low30"][k][1] - stored_v2["high30"][k][1]
        c_diff = jkcov(rep_diff)
        diff_vals.append((y_diff, c_diff))

    y_diff_tot, c_diff_tot = combine_many(diff_vals)
    save_csv(V2_OUT / "low30_minus_high30_v2.csv", r, y_diff_tot, c_diff_tot)
    np.save(V2_OUT / "low30_minus_high30_v2_covariance.npy", c_diff_tot)

    diff_fit = hartlap_fit(y_diff_tot, c_diff_tot, r)
    summary["low30_minus_high30"] = diff_fit
    print("\nPAIRED CONTRAST (LOW30 - HIGH30) Total:")
    print(
        f"  Delta b = {diff_fit['b_dV2_dlnR']:.1f} +/- {diff_fit['b_error']:.1f} (SNR = {diff_fit['b_over_sigma']:.2f} sigma)"
    )
    print(f"  Linear fit chi2/dof = {diff_fit['linear_chi2']:.2f} / {diff_fit['linear_dof']}")

    # Cross-shear null tests
    for s in SAMPLES:
        cross_vals = []
        for reg in REGIONS:
            tab, cs = read_csv(reg / s / "cross_sigma.csv")
            ccov = np.load(reg / s / "cross_sigma_covariance.npy")
            cross_vals.append((cs, ccov))
        y_cs_tot, c_cs_tot = combine_many(cross_vals)
        save_csv(OUT / f"{s}_cross_sigma.csv", r, y_cs_tot, c_cs_tot)
        np.save(OUT / f"{s}_cross_sigma_covariance.npy", c_cs_tot)

        chi2_val = float(y_cs_tot @ pinv(c_cs_tot) @ y_cs_tot)
        core_cs = core_amplitude(y_cs_tot, c_cs_tot, r)
        summary["cross_shear_null"][s] = {
            "chi2": chi2_val,
            "dof": len(r),
            "p_value_approx": None,
            "core": core_cs,
        }
        print(
            f"Cross-shear {s.upper()}: chi2 = {chi2_val:.2f}/{len(r)}, core = {core_cs['mean']:.3f} +/- {core_cs['error']:.3f}"
        )

    # Comparison to Baseline Fiducial Total Result
    base_summary_file = BASE_FID / "v2" / "fiducial_v2_summary.json"
    if base_summary_file.exists():
        base_meta = json.loads(base_summary_file.read_text())
        b_base = base_meta["samples"]["low30_minus_high30"]["fit"]["b_dV2_dlnR"]
        err_base = base_meta["samples"]["low30_minus_high30"]["fit"]["b_error"]
        b_bf = diff_fit["b_dV2_dlnR"]
        err_bf = diff_fit["b_error"]
        delta_b = b_bf - b_base
        # Conservatively evaluate error on difference using quadrature of difference or shared covariance
        err_shift_conservative = (
            float(np.sqrt(np.abs(err_bf**2 - err_base**2)))
            if err_bf >= err_base
            else float(np.sqrt(err_base**2 - err_bf**2))
        )
        summary["shift_vs_baseline_fiducial"] = {
            "baseline_total_b": b_base,
            "baseline_total_error": err_base,
            "bf_total_b": b_bf,
            "bf_total_error": err_bf,
            "delta_b": delta_b,
            "conservative_shift_error": err_shift_conservative,
            "shift_significance": delta_b / err_shift_conservative
            if err_shift_conservative > 0
            else 0.0,
        }
        print("\nSHIFT VS BASELINE FIDUCIAL:")
        print(f"  Baseline Total: {b_base:.1f} +/- {err_base:.1f}")
        print(f"  BF Total:       {b_bf:.1f} +/- {err_bf:.1f}")
        print(f"  Delta b:        {delta_b:+.1f} +/- {err_shift_conservative:.1f}")

    out_summary_file = ROOT / "step6_bf_total_ggl_summary.json"
    out_summary_file.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved total combination summary to {out_summary_file}")


if __name__ == "__main__":
    main()
