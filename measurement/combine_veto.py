"""Combine the veto-depth Clean-v2 A GGL products (DECADE NGC + SGC, DES Y3)."""
from __future__ import annotations

import json

import numpy as np
from scipy import stats

from survey_paths import WORK

HERE = WORK

CLEAN_DIR = WORK / "ggl_clean_vd"
OUT = CLEAN_DIR / "total_combined"
DEC_OUT = CLEAN_DIR / "decade_combined"
V2_OUT = CLEAN_DIR / "total_v2"
REGION_KEYS = ("ngc", "sgc", "desy3")
REGIONS = [CLEAN_DIR / r for r in REGION_KEYS]
SAMPLES = [
    "clean1_vd",
    "clean2_vd",
    "clean1_vd_nt4",
    "clean2_vd_nt4",
    "veto1_vd_1mpc",
    "all_veto_vd_1mpc",
    "veto1_vd_2mpc",
    "all_veto_vd_2mpc",
    "clean1_vd_b",
    "clean1_vd_c",
]
SAMPLE_LABELS = {
    "clean1_vd": "Veto-depth clean, 1 Mpc",
    "clean2_vd": "Veto-depth clean, 2 Mpc",
    "clean1_vd_nt4": "Veto-depth clean, 1 Mpc, NTILE>=4",
    "clean2_vd_nt4": "Veto-depth clean, 2 Mpc, NTILE>=4",
    "veto1_vd_1mpc": "Veto-depth parent, exactly one veto companion, 1 Mpc",
    "all_veto_vd_1mpc": "Veto-depth parent, any veto companion, 1 Mpc",
    "veto1_vd_2mpc": "Veto-depth parent, exactly one veto companion, 2 Mpc",
    "all_veto_vd_2mpc": "Veto-depth parent, any veto companion, 2 Mpc",
    "clean1_vd_b": "Veto-depth clean 1 Mpc with P_clean>0.9",
    "clean1_vd_c": "Veto-depth clean 1 Mpc with 2-sigma photo-z veto",
}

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


def hartlap_factor(dimension, n_realizations=N_JK):
    return (n_realizations - dimension - 2) / (n_realizations - 1)


def null_test(signal, covariance, mask):
    """Hartlap-corrected chi2 and Hotelling T^2 tail probabilities, as in analyze_v2_systematics.py."""
    values = np.asarray(signal)[mask]
    dim = int(mask.sum())
    raw = float(values @ pinv(covariance[np.ix_(mask, mask)]) @ values)
    alpha = hartlap_factor(dim)
    dfd = N_JK - dim
    return {
        "n_bins": dim,
        "raw_chi2": raw,
        "hartlap_factor": alpha,
        "hartlap_chi2": alpha * raw,
        "hartlap_p_value": float(stats.chi2.sf(alpha * raw, dim)),
        "hotelling_p_value": float(stats.f.sf(raw * dfd / (dim * (N_JK - 1)), dim, dfd)),
    }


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


def save_csv(path, radius, signal, covariance, col_name="signal"):
    header = f"R_mpc_h70,{col_name},error"
    err = np.sqrt(np.maximum(0.0, np.diag(covariance)))
    np.savetxt(path, np.c_[radius, signal, err], delimiter=",", header=header, comments="")


def effective_redshift_and_counts():
    counts, mean_z, per_region = {}, {}, {}
    for key, base in zip(REGION_KEYS, REGIONS):
        meta = json.loads((base / "metadata.json").read_text())["tangential"]
        per_region[key] = {}
        for s in SAMPLES:
            n = int(meta["products"][s]["n"])
            per_region[key][s] = n
            counts[s] = counts.get(s, 0) + n
            mean_z[s] = mean_z.get(s, 0.0) + n * float(meta["random_audit"][s]["lens_mean_z"])
    return counts, {s: mean_z[s] / counts[s] for s in SAMPLES}, per_region


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    DEC_OUT.mkdir(exist_ok=True, parents=True)
    V2_OUT.mkdir(exist_ok=True, parents=True)
    counts, mean_z, per_region = effective_redshift_and_counts()
    centers = [np.load(b / "jackknife_centers.npy") for b in REGIONS]
    summary = {
        "combination": "DECADE (NGC + SGC) + disjoint DES Y3 (inverse-covariance weighting)",
        "veto_depth_cut": "MAG_Z + 0.753 <= 18.5",
        "hartlap_factor_5bin": HARTLAP_5BIN,
        "effective_counts": counts,
        "effective_counts_by_region": per_region,
        "effective_mean_redshift": mean_z,
        "n_jackknife_centres_by_region": {k: int(len(c)) for k, c in zip(REGION_KEYS, centers)},
        "samples": {},
    }
    base_tab, _ = read_csv(REGIONS[0] / SAMPLES[0] / "delta_sigma.csv")
    radius = np.asarray(base_tab["rp"])
    mats = {tail: transform_matrix(radius, tail=tail) for tail in ["rminus1", "rminus2", "zero"]}

    stacked = {}
    for comp, stem in [
        ("tangential", "delta_sigma"),
        ("cross", "cross_sigma"),
        ("lens_only", "delta_sigma_before_subtraction"),
    ]:
        stacked[comp] = {}
        for s in SAMPLES:
            reg_signals, reg_reps, reg_covs = [], [], []
            for b in REGIONS:
                p = b / s / f"{stem}.csv"
                tab, sig = read_csv(p)
                if not np.allclose(np.asarray(tab["rp"]), radius):
                    raise ValueError(f"{p}: radial grid differs")
                rep = np.load(b / s / f"{p.stem}_jk_replicates.npy")
                reg_signals.append(sig)
                reg_reps.append(rep)
                reg_covs.append(jkcov(rep))
            y_dec, c_dec = combine(reg_signals[0], reg_covs[0], reg_signals[1], reg_covs[1])
            y_tot, c_tot = combine(y_dec, c_dec, reg_signals[2], reg_covs[2])
            stacked[comp][s] = {
                "decade": (y_dec, c_dec),
                "desy3": (reg_signals[2], reg_covs[2]),
                "total": (y_tot, c_tot),
                "regions": list(zip(reg_signals, reg_reps, reg_covs)),
            }
            s_out = OUT / s
            s_out.mkdir(exist_ok=True, parents=True)
            save_csv(s_out / f"{stem}.csv", radius, y_tot, c_tot, col_name="ds")
            np.save(s_out / f"{stem}_covariance.npy", c_tot)
            s_dec_out = DEC_OUT / s
            s_dec_out.mkdir(exist_ok=True, parents=True)
            save_csv(s_dec_out / f"{stem}.csv", radius, y_dec, c_dec, col_name="ds")
            np.save(s_dec_out / f"{stem}_covariance.npy", c_dec)

    for s in SAMPLES:
        reg_v2 = []
        for reg_idx in range(len(REGIONS)):
            sig, rep, _ = stacked["tangential"][s]["regions"][reg_idx]
            vr_reg = rep @ mats["rminus1"].T
            reg_v2.append((mats["rminus1"] @ sig, vr_reg, jkcov(vr_reg)))
        v_dec, c_dec = combine(reg_v2[0][0], reg_v2[0][2], reg_v2[1][0], reg_v2[1][2])
        v_tot, c_tot = combine(v_dec, c_dec, reg_v2[2][0], reg_v2[2][2])
        tail_sens = {}
        for tail, A in mats.items():
            vals = []
            for reg_idx in range(len(REGIONS)):
                sig, rep, _ = stacked["tangential"][s]["regions"][reg_idx]
                vals.append((A @ sig, jkcov(rep @ A.T)))
            vt, ct = combine_many(vals)
            tail_sens[tail] = hartlap_fit(vt, ct, radius)
        y_cross, c_cross = stacked["cross"][s]["total"]
        s_v2_out = V2_OUT / s
        s_v2_out.mkdir(exist_ok=True, parents=True)
        save_csv(s_v2_out / "v2.csv", radius, v_tot, c_tot, col_name="V2_km2_s2")
        np.save(s_v2_out / "v2_covariance.npy", c_tot)
        fit_tot = hartlap_fit(v_tot, c_tot, radius)
        dec_minus_y3 = stacked["tangential"][s]["decade"][0] - stacked["tangential"][s]["desy3"][0]
        dec_plus_y3 = stacked["tangential"][s]["decade"][1] + stacked["tangential"][s]["desy3"][1]
        summary["samples"][s] = {
            "label": SAMPLE_LABELS[s],
            "fit_total": fit_tot,
            "fit_decade": hartlap_fit(v_dec, c_dec, radius),
            "fit_desy3": hartlap_fit(reg_v2[2][0], reg_v2[2][2], radius),
            "tail_sensitivity": tail_sens,
            "core_v2_amplitude": core_amplitude(v_tot, c_tot, radius),
            "cross_null_full": null_test(y_cross, c_cross, np.ones(len(radius), bool)),
            "cross_null_primary": null_test(y_cross, c_cross, (radius > 0.3) & (radius < 1.0)),
            "core_cross_amplitude": core_amplitude(y_cross, c_cross, radius),
            "decade_vs_desy3": {
                "tangential_full": null_test(dec_minus_y3, dec_plus_y3, np.ones(len(radius), bool)),
                "tangential_primary": null_test(
                    dec_minus_y3, dec_plus_y3, (radius > 0.3) & (radius < 1.0)
                ),
            },
        }
        print(
            f"{s:18s} N={counts[s]:6d} <z>={mean_z[s]:.4f} | b = {fit_tot['b_dV2_dlnR']/1e4:+6.2f} +/- "
            f"{fit_tot['b_error']/1e4:5.2f} ({fit_tot['b_over_sigma']:+5.2f} sigma) | "
            f"cross p(prim) = {summary['samples'][s]['cross_null_primary']['hartlap_p_value']:.3f}",
            flush=True,
        )

    # Mixture correction, replicate by replicate inside each region (shared partition).
    cont = json.loads((HERE / "vd_contamination.json").read_text())
    summary["mixture_corrections"] = {}
    A = mats["rminus1"]
    for tag, s_clean, vetoes in (
        ("1mpc", "clean1_vd", ("veto1_vd_1mpc", "all_veto_vd_1mpc")),
        ("2mpc", "clean2_vd", ("veto1_vd_2mpc", "all_veto_vd_2mpc")),
    ):
        for c_name, c_key in (("negative_binomial", "c"), ("poisson_upper", "c_poisson")):
            c_val = float(cont[tag]["veto_depth"][c_key])
            for s_veto in vetoes:
                vals = []
                for reg_idx in range(len(REGIONS)):
                    sig_c, rep_c, _ = stacked["tangential"][s_clean]["regions"][reg_idx]
                    sig_v, rep_v, _ = stacked["tangential"][s_veto]["regions"][reg_idx]
                    sig = (sig_c - c_val * sig_v) / (1.0 - c_val)
                    rep = (rep_c - c_val * rep_v) / (1.0 - c_val)
                    vals.append((A @ sig, jkcov(rep @ A.T)))
                v_corr, cov_corr = combine_many(vals)
                fit_corr = hartlap_fit(v_corr, cov_corr, radius)
                key = f"{s_clean}_{s_veto}_{c_name}"
                summary["mixture_corrections"][key] = {
                    "clean_sample": s_clean,
                    "veto_sample": s_veto,
                    "c_source": c_name,
                    "c_fraction": c_val,
                    "fit_total": fit_corr,
                }
                print(
                    f"mixture {key:52s} c={c_val:.4f}: b = {fit_corr['b_dV2_dlnR']/1e4:+6.2f} +/- "
                    f"{fit_corr['b_error']/1e4:5.2f}",
                    flush=True,
                )

    out_json = CLEAN_DIR / "clean_vd_ggl_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
