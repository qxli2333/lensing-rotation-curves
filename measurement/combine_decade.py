"""Combine independent DECADE NGC/SGC measurements with full JK covariance."""
import json

from survey_paths import WORK

import numpy as np

ROOT = WORK / "ggl_full"
OUT = ROOT / "combined"
SAMPLES = ["low30", "middle40", "high30", "clean1", "clean2"]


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


def write(path, base, y, c):
    arr = np.column_stack(
        [base["rp_min"], base["rp_max"], base["rp"], y, np.sqrt(np.clip(np.diag(c), 0, None))]
    )
    np.savetxt(path, arr, delimiter=",", header="rp_min,rp_max,rp,ds,ds_err", comments="")


def chisq(y, c):
    return float(y @ np.linalg.pinv(c, rcond=1e-10) @ y)


def constant_fit(y, c, mask):
    yy = y[mask]
    cc = c[np.ix_(mask, mask)]
    p = np.linalg.pinv(cc, rcond=1e-10)
    one = np.ones(len(yy))
    var = 1 / float(one @ p @ one)
    return {
        "mean": float(var * (one @ p @ yy)),
        "error": float(np.sqrt(var)),
        "n_bins": int(mask.sum()),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    products = {}
    raw = {}
    for component, stem in [("tangential", "delta_sigma"), ("cross", "cross_sigma")]:
        raw[component] = {}
        for sample in SAMPLES:
            region = []
            for sky in ["ngc", "sgc"]:
                base, y = read_csv(ROOT / sky / sample / f"{stem}.csv")
                reps = np.load(ROOT / sky / sample / f"{stem}_jk_replicates.npy")
                region.append((base, y, reps, jkcov(reps)))
            y, c = combine(region[0][1], region[0][3], region[1][1], region[1][3])
            d = OUT / sample
            d.mkdir(exist_ok=True)
            write(d / f"{stem}.csv", region[0][0], y, c)
            np.save(d / f"{stem}_covariance.npy", c)
            raw[component][sample] = (region, y, c)
            products[f"{component}_{sample}"] = {"chi2_zero": chisq(y, c), "dof": len(y)}
            core = (region[0][0]["rp"] >= 0.3) & (region[0][0]["rp"] <= 1.0)
            products[f"{component}_{sample}"]["core_0p3_1mpc"] = constant_fit(y, c, core)
            products[f"{component}_{sample}"]["ngc_sgc_consistency_chi2"] = chisq(
                region[0][1] - region[1][1], region[0][3] + region[1][3]
            )

    # LOW-HIGH is formed inside each region before region combination, retaining
    # the LOW/HIGH cross-covariance from their shared jackknife regions.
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
        write(OUT / f"low30_minus_high30_{stem}.csv", base, y, c)
        np.save(OUT / f"low30_minus_high30_{stem}_covariance.npy", c)
        raw[component]["difference"] = (base, y, c)
        products[f"{component}_low_minus_high"] = {
            "chi2_zero": chisq(y, c),
            "dof": len(y),
            "core_0p3_1mpc": constant_fit(y, c, (base["rp"] >= 0.3) & (base["rp"] <= 1.0)),
        }

    meta = {
        "status": "complete",
        "environment_definition_frozen": True,
        "region_combination": "independent NGC/SGC inverse-covariance combination",
        "difference_covariance": "formed from LOW-HIGH within each shared-JK region before NGC/SGC combination; includes LOW/HIGH cross-covariance",
        "products": products,
    }
    (OUT / "combined_summary.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
