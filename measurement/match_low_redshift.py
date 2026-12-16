"""Match low redshift."""
from __future__ import annotations

import json

from survey_paths import WORK
import fitsio
import numpy as np

ROOT = WORK
IN_FILE = ROOT / "lens_environment_analysis.fits"
OUT_FILE = ROOT / "lens_environment_z20.fits"
SUMMARY_FILE = ROOT / "step1_z20_reweight_summary.json"
VARS = ["LOGMSTAR", "Z", "G_MINUS_R", "MORPH_CODE"]


def rake_weights(groups, variables, nbins, iterations=50, cap=12.0):
    """Iterative marginal raking of weights for groups to match pooled distribution."""
    valid = groups >= 0
    w = np.zeros(len(groups), dtype=float)
    w[valid] = 1.0
    for it in range(iterations):
        for x, n in zip(variables, nbins):
            # Bin edges from quantile on valid pooled population
            edges = np.unique(np.quantile(x[valid], [i / n for i in range(n + 1)]))
            b = np.clip(np.digitize(x, edges[1:-1]), 0, len(edges) - 2)
            target = np.bincount(b[valid], minlength=len(edges) - 1).astype(float)
            target /= target.sum()
            for g in np.unique(groups[valid]):
                sel = groups == g
                cur = np.bincount(b[sel], weights=w[sel], minlength=len(target))
                if cur.sum() > 0:
                    cur /= cur.sum()
                    ratio = np.divide(target, cur, out=np.ones_like(target), where=cur > 0)
                    w[sel] *= ratio[b[sel]]
                    w[sel] /= np.mean(w[sel])
                    w[sel] = np.minimum(w[sel], cap)
    return w


def wstats(x, w):
    good = np.isfinite(x) & np.isfinite(w) & (w > 0)
    x = x[good]
    w = w[good]
    if len(x) == 0:
        return {"mean": None, "std": None, "median": None, "p16": None, "p84": None}
    order = np.argsort(x)
    x = x[order]
    w = w[order]
    c = np.cumsum(w) / w.sum()
    mean = float(np.average(x, weights=w))
    std = float(np.sqrt(np.average((x - mean) ** 2, weights=w)))
    return {
        "mean": mean,
        "std": std,
        "median": float(np.interp(0.5, c, x)),
        "p16": float(np.interp(0.16, c, x)),
        "p84": float(np.interp(0.84, c, x)),
    }


def main():
    print(f"Reading {IN_FILE}...", flush=True)
    data = fitsio.read(str(IN_FILE))
    env = np.char.strip(data["environment_sample"].astype("U16"))
    ready = (env != "INCOMPLETE") & (data["f_geom_ap"] > 0.95) & (data["C_spec_ap"] > 0.80)
    z = data["Z"].astype(float)
    subsample_mask = ready & (z <= 0.20)
    print(
        f"Total lenses: {len(data):,}, Ready: {np.count_nonzero(ready):,}, Ready & z<=0.20: {np.count_nonzero(subsample_mask):,}",
        flush=True,
    )

    # Assign group codes: 0 = LOW30, 1 = MIDDLE40, 2 = HIGH30
    group_labels = ["LOW30", "MIDDLE40", "HIGH30"]
    group = np.full(len(data), -1, dtype=np.int8)
    for code, name in enumerate(group_labels):
        group[subsample_mask & (env == name)] = code

    variables = [
        data["LOGMSTAR"].astype(float),
        data["Z"].astype(float),
        np.nan_to_num(data["G_MINUS_R"].astype(float), nan=-9.0),
        data["MORPH_CODE"].astype(float),
    ]
    # Bins: 14 for M*, 10 for z (restricted range), 12 for g-r, 6 for morph
    nbins = [14, 10, 12, 6]

    print("Running iterative marginal raking for z <= 0.20 subsample...", flush=True)
    raked_weights = np.zeros(len(data), dtype=np.float32)
    raked = rake_weights(group, [x for x in variables], nbins, iterations=50, cap=12.0)
    raked_weights[subsample_mask] = raked[subsample_mask]

    # Compute validation statistics
    summary = {
        "status": "COMPLETE",
        "subsample": "ready & (Z <= 0.20)",
        "total_lenses": len(data),
        "total_ready": int(np.count_nonzero(ready)),
        "n_z20_ready": int(np.count_nonzero(subsample_mask)),
        "variables_matched": VARS,
        "nbins": nbins,
        "cap": 12.0,
        "groups": {},
    }

    pooled_w = np.ones(len(data))
    summary["pooled_target"] = {
        "n": int(subsample_mask.sum()),
        "logmstar": wstats(data["LOGMSTAR"][subsample_mask], pooled_w[subsample_mask]),
        "z": wstats(data["Z"][subsample_mask], pooled_w[subsample_mask]),
        "g_minus_r": wstats(data["G_MINUS_R"][subsample_mask], pooled_w[subsample_mask]),
    }

    for code, name in enumerate(group_labels):
        sel = subsample_mask & (group == code)
        w = raked_weights[sel]
        n_sel = int(sel.sum())
        eff_n = float(w.sum() ** 2 / np.sum(w**2))
        morph_frac = {
            str(q): float(np.sum(w[data["MORPH_CODE"][sel] == q]) / w.sum()) for q in range(6)
        }
        summary["groups"][name] = {
            "n": n_sel,
            "sum_weight": float(w.sum()),
            "effective_n": eff_n,
            "fraction_effective": eff_n / n_sel,
            "unweighted": {
                "logmstar": wstats(data["LOGMSTAR"][sel], np.ones(n_sel)),
                "z": wstats(data["Z"][sel], np.ones(n_sel)),
                "g_minus_r": wstats(data["G_MINUS_R"][sel], np.ones(n_sel)),
            },
            "weighted": {
                "logmstar": wstats(data["LOGMSTAR"][sel], w),
                "z": wstats(data["Z"][sel], w),
                "g_minus_r": wstats(data["G_MINUS_R"][sel], w),
            },
            "weighted_morph_fractions": morph_frac,
            "strict_clean_1mpc_count": int(np.count_nonzero(data["strict_clean_1mpc"][sel])),
            "strict_clean_2mpc_count": int(np.count_nonzero(data["strict_clean_2mpc"][sel])),
        }
        print(f"Group {name}: N = {n_sel:,}, N_eff = {eff_n:,.1f} ({eff_n/n_sel*100:.1f}%)")
        print(
            f"  M* weighted mean: {summary['groups'][name]['weighted']['logmstar']['mean']:.4f} (unweighted: {summary['groups'][name]['unweighted']['logmstar']['mean']:.4f})"
        )
        print(
            f"  z weighted mean:  {summary['groups'][name]['weighted']['z']['mean']:.4f} (unweighted: {summary['groups'][name]['unweighted']['z']['mean']:.4f})"
        )
        print(
            f"  g-r weighted mean:{summary['groups'][name]['weighted']['g_minus_r']['mean']:.4f} (unweighted: {summary['groups'][name]['unweighted']['g_minus_r']['mean']:.4f})"
        )

    # Add column to new catalog
    print(f"Saving catalog to {OUT_FILE}...", flush=True)
    extra = [("LENS_WEIGHT_Z20", "f4"), ("SUBSET_Z20_READY", "?")]
    out_table = np.empty(len(data), dtype=data.dtype.descr + extra)
    for name in data.dtype.names:
        out_table[name] = data[name]
    out_table["LENS_WEIGHT_Z20"] = raked_weights
    out_table["SUBSET_Z20_READY"] = subsample_mask
    fitsio.write(str(OUT_FILE), out_table, extname="LENS_ENV", clobber=True)

    SUMMARY_FILE.write_text(json.dumps(summary, indent=2))
    print(f"Saved summary to {SUMMARY_FILE}", flush=True)


if __name__ == "__main__":
    main()
