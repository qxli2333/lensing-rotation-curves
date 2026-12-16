"""Fit the low-redshift or mass-complete subset across DECADE footprints."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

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


def combine(y1, c1, y2, c2):
    p1 = np.linalg.pinv(c1, rcond=1e-10)
    p2 = np.linalg.pinv(c2, rcond=1e-10)
    c = np.linalg.pinv(p1 + p2, rcond=1e-10)
    return c @ (p1 @ y1 + p2 @ y2), c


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
    precision = np.linalg.pinv(subcov, rcond=1e-10) * HARTLAP_5BIN
    x = np.log(radius[mask] / 0.5)

    x0 = np.ones((len(x), 1))
    c0 = np.linalg.pinv(x0.T @ precision @ x0, rcond=1e-10)
    b0 = c0 @ x0.T @ precision @ values
    res0 = values - x0 @ b0

    X = np.column_stack([np.ones(len(x)), x])
    cp = np.linalg.pinv(X.T @ precision @ X, rcond=1e-10)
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


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("low_redshift", "mass_envelope"))
    parser.add_argument("region_dir", type=Path)
    args = parser.parse_args()
    global ROOT, OUT, V2_OUT
    ROOT = args.region_dir
    OUT = ROOT / "combined"
    V2_OUT = ROOT / "v2"

    OUT.mkdir(parents=True, exist_ok=True)
    V2_OUT.mkdir(parents=True, exist_ok=True)

    print("Combining DECADE NGC and SGC...", flush=True)
    raw = {}
    for component, stem in [("tangential", "delta_sigma"), ("cross", "cross_sigma")]:
        raw[component] = {}
        for sample in SAMPLES:
            region = []
            for sky in ["ngc", "sgc"]:
                csv_path = ROOT / sky / sample / f"{stem}.csv"
                jk_path = ROOT / sky / sample / f"{stem}_jk_replicates.npy"
                if not csv_path.is_file() or not jk_path.is_file():
                    raise FileNotFoundError(f"Missing measurement file: {csv_path} or {jk_path}")
                base, y = read_csv(csv_path)
                reps = np.load(jk_path)
                region.append((base, y, reps, jkcov(reps)))
            y, c = combine(region[0][1], region[0][3], region[1][1], region[1][3])
            d = OUT / sample
            d.mkdir(parents=True, exist_ok=True)
            arr = np.column_stack(
                [
                    region[0][0]["rp_min"],
                    region[0][0]["rp_max"],
                    region[0][0]["rp"],
                    y,
                    np.sqrt(np.clip(np.diag(c), 0, None)),
                ]
            )
            np.savetxt(
                d / f"{stem}.csv",
                arr,
                delimiter=",",
                header="rp_min,rp_max,rp,ds,ds_err",
                comments="",
            )
            np.save(d / f"{stem}_covariance.npy", c)
            raw[component][sample] = (region, y, c)

    # Paired LOW30 - HIGH30 difference
    for component, stem in [("tangential", "delta_sigma"), ("cross", "cross_sigma")]:
        lo = raw[component]["low30"][0]
        hi = raw[component]["high30"][0]
        reg = []
        for k in range(2):
            y = lo[k][1] - hi[k][1]
            reps = lo[k][2] - hi[k][2]
            reg.append((y, jkcov(reps)))
        y, c = combine(reg[0][0], reg[0][1], reg[1][0], reg[1][1])
        base = lo[0][0]
        arr = np.column_stack(
            [base["rp_min"], base["rp_max"], base["rp"], y, np.sqrt(np.clip(np.diag(c), 0, None))]
        )
        np.savetxt(
            OUT / f"low30_minus_high30_{stem}.csv",
            arr,
            delimiter=",",
            header="rp_min,rp_max,rp,ds,ds_err",
            comments="",
        )
        np.save(OUT / f"low30_minus_high30_{stem}_covariance.npy", c)
        raw[component]["diff"] = (base, y, c, reg)

    # Mistele Deprojection to V^2
    print("Deprojecting to V^2(R) and fitting primary interval slopes...", flush=True)
    base = raw["tangential"]["low30"][0][0][0]
    radius = np.asarray(base["rp"], float)
    matrix = transform_matrix(radius)

    report = {
        "subsample": args.kind,
        "n_jackknife": N_JK,
        "hartlap_factor_5bin": float(HARTLAP_5BIN),
        "fits": {},
        "cross_null_slopes": {},
    }

    regional_v2 = {}
    for sample in SAMPLES:
        reg_v2 = []
        for sky_idx, sky in enumerate(["ngc", "sgc"]):
            ds = raw["tangential"][sample][0][sky_idx][1]
            reps = raw["tangential"][sample][0][sky_idx][2]
            v = matrix @ ds
            vr = reps @ matrix.T
            c = jkcov(vr)
            reg_v2.append((v, vr, c))
        v, c = combine(reg_v2[0][0], reg_v2[0][2], reg_v2[1][0], reg_v2[1][2])
        regional_v2[sample] = reg_v2
        np.savetxt(
            V2_OUT / f"{sample}_v2.csv",
            np.column_stack([radius, v, np.sqrt(np.clip(np.diag(c), 0, None))]),
            delimiter=",",
            header="R_mpc_h70,V2_km2_s2,V2_error",
            comments="",
        )
        np.save(V2_OUT / f"{sample}_v2_covariance.npy", c)
        report["fits"][sample] = hartlap_fit(v, c, radius)
        print(
            f"Sample {sample.upper()} slope b = {report['fits'][sample]['b_dV2_dlnR']:.2f} +/- {report['fits'][sample]['b_error']:.2f} (b/sigma = {report['fits'][sample]['b_over_sigma']:.2f} sigma)"
        )

        # Cross component slope bound
        cross_reg = []
        for sky_idx, sky in enumerate(["ngc", "sgc"]):
            cds = raw["cross"][sample][0][sky_idx][1]
            creps = raw["cross"][sample][0][sky_idx][2]
            cv = matrix @ cds
            cvr = creps @ matrix.T
            ccov = jkcov(cvr)
            cross_reg.append((cv, cvr, ccov))
        cv, ccov = combine(cross_reg[0][0], cross_reg[0][2], cross_reg[1][0], cross_reg[1][2])
        report["cross_null_slopes"][sample] = hartlap_fit(cv, ccov, radius)

    # Paired difference LOW30 - HIGH30 V^2
    diff_v2_reg = []
    for k in range(2):
        y = regional_v2["low30"][k][0] - regional_v2["high30"][k][0]
        reps = regional_v2["low30"][k][1] - regional_v2["high30"][k][1]
        diff_v2_reg.append((y, jkcov(reps)))
    y_diff, c_diff = combine(
        diff_v2_reg[0][0], diff_v2_reg[0][1], diff_v2_reg[1][0], diff_v2_reg[1][1]
    )
    np.savetxt(
        V2_OUT / "low30_minus_high30_v2.csv",
        np.column_stack([radius, y_diff, np.sqrt(np.clip(np.diag(c_diff), 0, None))]),
        delimiter=",",
        header="R_mpc_h70,V2_km2_s2,V2_error",
        comments="",
    )
    np.save(V2_OUT / "low30_minus_high30_v2_covariance.npy", c_diff)
    report["fits"]["low30_minus_high30"] = hartlap_fit(y_diff, c_diff, radius)
    diff_fit = report["fits"]["low30_minus_high30"]
    print(
        f"Paired LOW30 - HIGH30 slope contrast: Delta b = {diff_fit['b_dV2_dlnR']:.2f} +/- {diff_fit['b_error']:.2f} (b/sigma = {diff_fit['b_over_sigma']:.2f} sigma)"
    )

    # Save summary
    summary_path = ROOT / f"{args.kind}_fits.json"
    summary_path.write_text(json.dumps(report, indent=2))
    print(f"Saved fit summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
