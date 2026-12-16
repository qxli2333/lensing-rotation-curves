"""Combine footprints."""
import json

from survey_paths import WORK
import numpy as np
from scipy.stats import chi2, f as f_dist

from footprint_statistics import read, jkcov, combine_many, transform_matrix, fit_raw, save

ROOT = WORK
REG = [ROOT / "pairwise_redo" / "ggl_pairwise_env_fp" / x for x in ("ngc", "sgc", "desy3")]
OUT = ROOT / "pairwise_redo" / "ggl_pairwise_env_fp_combined"
VOUT = OUT / "v2"
OUT.mkdir(parents=True, exist_ok=True)
VOUT.mkdir(exist_ok=True)

ENV = ["low30", "mid40", "high30"]
MORPH_SAMPLES = [f"{m}_{e}" for m in ("late", "early") for e in ENV]
MASS_SAMPLES = [f"mass{b}_{e}" for b in (1, 2, 3) for e in ENV]
FULL_SAMPLES = [f"full_{e}" for e in ENV]
SAMPLES = MORPH_SAMPLES + MASS_SAMPLES + FULL_SAMPLES

A5 = 57 / 63  # Hartlap, N_JK=64, 5-bin core fit, 2 params
A13 = 49 / 63  # Hartlap, N_JK=64, 13-bin inside-1mpc null
A20 = 42 / 63  # Hartlap, N_JK=64, 20-bin full null


def get(base, s, stem):
    tab = read(base / s / f"{stem}.csv")
    y = np.asarray(tab["ds"])
    reps = np.load(base / s / f"{stem}_jk_replicates.npy")
    return np.asarray(tab["rp"]), y, reps, jkcov(reps)


def csv(path, r, y, c, kind="signal"):
    np.savetxt(
        path,
        np.c_[r, y, np.sqrt(np.clip(np.diag(c), 0, None))],
        delimiter=",",
        header=f"R_mpc_h70,{kind},{kind}_error",
        comments="",
    )


def corrected(f):
    f = dict(f)
    f["b_error_raw"] = f["b_error"]
    f["a_error_raw"] = f["a_error"]
    f["constant_error_raw"] = f["constant_error"]
    f["b_error"] = f["b_error"] / np.sqrt(A5)
    f["b_over_sigma"] = f["b_over_sigma"] * np.sqrt(A5)
    f["a_error"] = f["a_error"] / np.sqrt(A5)
    f["constant_error"] = f["constant_error"] / np.sqrt(A5)
    f["constant_chi2_raw"] = f["constant_chi2"]
    f["linear_chi2_raw"] = f["linear_chi2"]
    f["constant_chi2"] *= A5
    f["linear_chi2"] *= A5
    f["hartlap_factor_primary_5bin"] = A5
    return f


def fitted(y, c, r):
    mask = (r > 0.3) & (r < 1.0)
    x = np.log(r[mask] / 0.5)
    return corrected(fit_raw(y[mask], c[np.ix_(mask, mask)], x))


def hotelling_p(raw_chi2, dim, n_jk=64):
    dfd = n_jk - dim
    if dfd <= 0 or dim <= 0:
        return None
    stat = raw_chi2 * dfd / (dim * (n_jk - 1))
    return float(f_dist.sf(stat, dim, dfd))


def null_stats(y, c, r):
    out = {}
    for name, mask, alpha in [
        ("core_5bin", (r > 0.3) & (r < 1.0), A5),
        ("inside_1mpc_13bin", r < 1.0, A13),
        ("full_20bin", np.ones(len(r), bool), A20),
    ]:
        yy = y[mask]
        cc = c[np.ix_(mask, mask)]
        dim = int(mask.sum())
        raw = float(yy @ np.linalg.pinv(cc, rcond=1e-10) @ yy)
        corr = alpha * raw
        out[name] = {
            "n_bins": dim,
            "hartlap_factor": alpha,
            "raw_chi2": raw,
            "hartlap_chi2": corr,
            "hartlap_p_value": float(chi2.sf(corr, dim)),
            "hotelling_p_value": hotelling_p(raw, dim),
        }
    return out


def paired(a, b, stem, A=None):
    """Per-catalogue paired difference (shared JK replicates), then combined across catalogues."""
    vals = []
    for reg in REG:
        r, ya, ra, _ = get(reg, a, stem)
        _, yb, rb, _ = get(reg, b, stem)
        if A is not None:
            ya = A @ ya
            yb = A @ yb
            ra = ra @ A.T
            rb = rb @ A.T
        vals.append((ya - yb, jkcov(ra - rb)))
    y, c = combine_many(vals)
    return r, y, c


def main():
    r = np.asarray(read(REG[0] / SAMPLES[0] / "delta_sigma.csv")["rp"])
    A = transform_matrix(r, "rminus1")
    summary = {
        "fiducial": "DECADE NGC + DECADE SGC + disjoint DES Y3, per-footprint pairwise-corrected weights",
        "matching": "within each bin (late/early morphology class, or mass tercile, or full sample), "
        "LOW30/MID40/HIGH30 raked per footprint toward the bin ALL-SKY pooled target in "
        "logM*, z, and the morphology/colour composite; E never matched",
        "combination": "standard paired estimator (Stage 1 verdict; common-weight variants were "
        "diagnostic only)",
        "samples": {},
        "differences": {},
    }
    store = {}
    for s in SAMPLES:
        store[s] = {}
        for stem in ["delta_sigma", "cross_sigma"]:
            vals = []
            for reg in REG:
                _, y, reps, c = get(reg, s, stem)
                vals.append((y, c))
            y, c = combine_many(vals)
            csv(OUT / f"{s}_{stem}.csv", r, y, c, "ds")
            np.save(OUT / f"{s}_{stem}_covariance.npy", c)
            transformed = []
            for reg in REG:
                _, ry, reps, _ = get(reg, s, stem)
                vr = reps @ A.T
                transformed.append((A @ ry, jkcov(vr)))
            vy, vc = combine_many(transformed)
            save(VOUT / f"{s}_{stem}_v2.csv", r, vy, vc)
            np.save(VOUT / f"{s}_{stem}_v2_covariance.npy", vc)
            store[s][stem] = (y, c, vy, vc)
        summary["samples"][s] = {
            "tangential": fitted(*store[s]["delta_sigma"][2:], r),
            "cross": fitted(*store[s]["cross_sigma"][2:], r),
            "cross_null_delta_sigma": null_stats(*store[s]["cross_sigma"][:2], r),
        }
    pairs = []
    for prefix in ["late", "early"] + [f"mass{b}" for b in (1, 2, 3)] + ["full"]:
        pairs.append((f"{prefix}_low30_minus_high30", f"{prefix}_low30", f"{prefix}_high30"))
        pairs.append((f"{prefix}_low30_minus_mid40", f"{prefix}_low30", f"{prefix}_mid40"))
        pairs.append((f"{prefix}_mid40_minus_high30", f"{prefix}_mid40", f"{prefix}_high30"))
    for name, a, b in pairs:
        summary["differences"][name] = {}
        for stem in ["delta_sigma", "cross_sigma"]:
            _, y, c = paired(a, b, stem)
            csv(OUT / f"{name}_{stem}.csv", r, y, c, "ds")
            np.save(OUT / f"{name}_{stem}_covariance.npy", c)
            _, vy, vc = paired(a, b, stem, A)
            save(VOUT / f"{name}_{stem}_v2.csv", r, vy, vc)
            np.save(VOUT / f"{name}_{stem}_v2_covariance.npy", vc)
            key = "tangential" if stem == "delta_sigma" else "cross"
            summary["differences"][name][key] = fitted(vy, vc, r)
            if stem == "cross_sigma":
                summary["differences"][name]["cross_null_delta_sigma"] = null_stats(y, c, r)
    summary["hartlap"] = {"primary_5bin": A5, "inside_1mpc_13bin": A13, "full_20bin": A20}
    (OUT / "pairwise_env_fp_analysis_summary.json").write_text(json.dumps(summary, indent=2))
    print(
        json.dumps(
            {"status": "complete", "n_samples": len(SAMPLES), "n_differences": len(pairs)}, indent=2
        )
    )


if __name__ == "__main__":
    main()
