"""Paired lens-only JK comparison of matched Mistele and KiDS controls."""
import json
from survey_paths import WORK

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2

BASE = WORK
ROOT = BASE / "mistele_kids/ggl_full"
OUT = BASE / "mistele_kids/comparison"
OUT.mkdir(parents=True, exist_ok=True)
SAMPLES = ("mistele", "control")
G = 4.30091e-6


def read(path):
    return np.genfromtxt(path, delimiter=",", names=True)


def jkcov(x):
    d = x - x.mean(0)
    return (len(x) - 1) / len(x) * d.T @ d


def transform_matrix(r, nquad=1200):
    u, w = np.polynomial.legendre.leggauss(nquad)
    theta = (u + 1) * np.pi / 4
    w = w * np.pi / 4
    lr = np.log(r)
    A = np.zeros((len(r), len(r)))
    for a, R in enumerate(r):
        x = R / np.sin(theta)
        lx = np.log(x)
        for xx, ll, ww in zip(x, lx, w):
            if xx >= r[-1]:
                A[a, -1] += ww * r[-1] / xx
            else:
                j = np.searchsorted(lr, ll) - 1
                j = max(0, min(j, len(r) - 2))
                t = (ll - lr[j]) / (lr[j + 1] - lr[j])
                A[a, j] += ww * (1 - t)
                A[a, j + 1] += ww * t
        A[a] *= 4 * G * (R * 1000) * 1e6
    return A


def save(path, r, y, c, label):
    np.savetxt(
        path,
        np.column_stack([r, y, np.sqrt(np.clip(np.diag(c), 0, None))]),
        delimiter=",",
        header=f"R_mpc_h70,{label},{label}_error",
        comments="",
    )


def hartlap(njk, p):
    return (njk - p - 2) / (njk - 1) if njk > p + 2 else np.nan


def fit_slope(r, y, c, njk):
    q = (r > 0.3) & (r < 1.0)
    x = np.log(r[q] / 0.5)
    yy = y[q]
    cc = c[np.ix_(q, q)]
    alpha = hartlap(njk, len(x))
    P = alpha * np.linalg.pinv(cc, rcond=1e-10)
    X = np.column_stack([np.ones(len(x)), x])
    cp = np.linalg.pinv(X.T @ P @ X)
    b = cp @ X.T @ P @ yy
    res = yy - X @ b
    ch = float(res @ P @ res)
    return {
        "range": "0.3<R<1 Mpc/h70",
        "n_bins": int(q.sum()),
        "hartlap_alpha": float(alpha),
        "a_at_0p5": float(b[0]),
        "a_error": float(np.sqrt(cp[0, 0])),
        "b_dV2_dlnR": float(b[1]),
        "b_error": float(np.sqrt(cp[1, 1])),
        "b_over_sigma": float(b[1] / np.sqrt(cp[1, 1])),
        "chi2": ch,
        "dof": int(q.sum() - 2),
        "p": float(chi2.sf(ch, q.sum() - 2)),
    }


def null_test(r, y, c, njk, core):
    q = ((r > 0.3) & (r < 1.0)) if core else (r <= 1.0)
    yy = y[q]
    cc = c[np.ix_(q, q)]
    alpha = hartlap(njk, len(yy))
    val = float(yy @ (alpha * np.linalg.pinv(cc, rcond=1e-10)) @ yy)
    return {
        "n_bins": int(q.sum()),
        "hartlap_alpha": float(alpha),
        "chi2": val,
        "p": float(chi2.sf(val, q.sum())),
    }


def main():
    base = read(ROOT / "mistele/delta_sigma_before_subtraction.csv")
    r = np.asarray(base["rp"])
    A = transform_matrix(r)
    njk = 64
    data = {}
    for s in SAMPLES:
        ds = np.asarray(read(ROOT / s / "delta_sigma_before_subtraction.csv")["ds"])
        dsrep = np.load(ROOT / s / "delta_sigma_before_subtraction_jk_replicates.npy")
        xc = np.asarray(read(ROOT / s / "cross_sigma_before_subtraction.csv")["ds"])
        xrep = np.load(ROOT / s / "cross_sigma_before_subtraction_jk_replicates.npy")
        vc = A @ ds
        vrep = dsrep @ A.T
        dc = jkcov(dsrep)
        vcov = jkcov(vrep)
        xcov = jkcov(xrep)
        data[s] = {
            "ds": ds,
            "dsrep": dsrep,
            "dscov": dc,
            "cross": xc,
            "crossrep": xrep,
            "crosscov": xcov,
            "v2": vc,
            "v2rep": vrep,
            "v2cov": vcov,
        }
        save(OUT / f"{s}_delta_sigma.csv", r, ds, dc, "DeltaSigma")
        np.save(OUT / f"{s}_delta_sigma_covariance.npy", dc)
        rd = r * ds
        rdcov = (r[:, None] * dc) * r[None, :]
        data[s]["rds"] = rd
        data[s]["rdscov"] = rdcov
        data[s]["rdsrep"] = dsrep * r[None, :]
        save(OUT / f"{s}_r_delta_sigma.csv", r, rd, rdcov, "R_DeltaSigma")
        np.save(OUT / f"{s}_r_delta_sigma_covariance.npy", rdcov)
        save(OUT / f"{s}_v2.csv", r, vc, vcov, "V2_km2_s2")
        np.save(OUT / f"{s}_v2_covariance.npy", vcov)
    diff = {}
    for key, stem, label in [
        ("ds", "delta_sigma", "DeltaSigma"),
        ("rds", "r_delta_sigma", "R_DeltaSigma"),
        ("cross", "cross_sigma", "CrossSigma"),
        ("v2", "v2", "V2_km2_s2"),
    ]:
        reps = data["mistele"][key + "rep"] - data["control"][key + "rep"]
        y = data["mistele"][key] - data["control"][key]
        c = jkcov(reps)
        diff[key] = (y, reps, c)
        save(OUT / f"mistele_minus_control_{stem}.csv", r, y, c, label)
        np.save(OUT / f"mistele_minus_control_{stem}_covariance.npy", c)
    summary = {
        "status": "complete",
        "measurement": "lens-only; no random subtraction",
        "reason": "KiDS footprint extends south of the DESI BGS random catalogue",
        "n_jackknife": njk,
        "paired_covariance": True,
        "v2_formula": "V2(R)=4 G R integral_0^(pi/2) DeltaSigma(R/sin(theta)) dtheta",
        "v2_tail": "DeltaSigma proportional to R^-1 beyond final bin",
        "samples": {},
        "difference": {},
    }
    for s in SAMPLES:
        summary["samples"][s] = {
            "v2_slope": fit_slope(r, data[s]["v2"], data[s]["v2cov"], njk),
            "cross_core_null": null_test(r, data[s]["cross"], data[s]["crosscov"], njk, True),
            "cross_r_le_1_null": null_test(r, data[s]["cross"], data[s]["crosscov"], njk, False),
        }
    summary["difference"] = {
        "v2_slope": fit_slope(r, diff["v2"][0], diff["v2"][2], njk),
        "cross_core_null": null_test(r, diff["cross"][0], diff["cross"][2], njk, True),
        "cross_r_le_1_null": null_test(r, diff["cross"][0], diff["cross"][2], njk, False),
    }
    checks = {}
    for p in OUT.glob("*covariance.npy"):
        c = np.load(p)
        checks[p.name] = {
            "finite": bool(np.isfinite(c).all()),
            "min_eigenvalue": float(np.linalg.eigvalsh((c + c.T) / 2).min()),
        }
    summary["covariance_checks"] = checks
    (OUT / "mistele_kids_comparison_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    colors = {"mistele": "C0", "control": "C3"}
    labels = {"mistele": "Mistele isolated", "control": "matched non-environment control"}
    for key, ylabel, name in [
        ("ds", r"$\Delta\Sigma$", "delta_sigma_comparison.png"),
        ("v2", r"$V^2\ [({\rm km\ s^{-1}})^2]$", "v2_comparison.png"),
    ]:
        fig, ax = plt.subplots(figsize=(6.5, 5))
        for s in SAMPLES:
            y = data[s][key]
            c = data[s][key + "cov"]
            q = r <= 1
            ax.errorbar(
                r[q], y[q], np.sqrt(np.diag(c))[q], fmt="o-", ms=3, label=labels[s], color=colors[s]
            )
        ax.axvspan(0.3, 1, color="grey", alpha=0.12)
        ax.set_xscale("log")
        ax.set_xlim(0.05, 1.02)
        ax.set_xlabel(r"$R\ [{\rm Mpc}/h_{70}]$")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.2)
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT / name, dpi=180)
        plt.close(fig)
    fig, axes = plt.subplots(
        2, 1, figsize=(7, 7), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]}
    )
    ax = axes[0]
    for s in SAMPLES:
        y = data[s]["rds"]
        c = data[s]["rdscov"]
        q = r <= 1
        ax.errorbar(
            r[q], y[q], np.sqrt(np.diag(c))[q], fmt="o-", ms=3, label=labels[s], color=colors[s]
        )
    ax.axvspan(0.3, 1, color="grey", alpha=0.12)
    ax.set_ylabel(r"$R\,\Delta\Sigma$")
    ax.grid(alpha=0.2)
    ax.legend()
    ax = axes[1]
    y, c = diff["rds"][0], diff["rds"][2]
    q = r <= 1
    ax.errorbar(r[q], y[q], np.sqrt(np.diag(c))[q], fmt="o-", ms=3, color="C2")
    ax.axhline(0, color="k", lw=0.8)
    ax.axvspan(0.3, 1, color="grey", alpha=0.12)
    ax.set_ylabel(r"$\Delta(R\Delta\Sigma)$")
    ax.set_xlabel(r"$R\ [{\rm Mpc}/h_{70}]$")
    ax.grid(alpha=0.2)
    ax.set_xscale("log")
    ax.set_xlim(0.05, 1.02)
    fig.tight_layout()
    fig.savefig(OUT / "r_delta_sigma_mistele_control.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    y, c = diff["v2"][0], diff["v2"][2]
    q = r <= 1
    ax.errorbar(r[q], y[q], np.sqrt(np.diag(c))[q], fmt="o-", ms=3)
    ax.axhline(0, color="k", lw=0.8)
    ax.axvspan(0.3, 1, color="grey", alpha=0.12)
    ax.set_xscale("log")
    ax.set_xlim(0.05, 1.02)
    ax.set_xlabel(r"$R\ [{\rm Mpc}/h_{70}]$")
    ax.set_ylabel(r"$V^2_{\rm Mistele}-V^2_{\rm control}$")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "v2_mistele_minus_control.png", dpi=180)


if __name__ == "__main__":
    main()
