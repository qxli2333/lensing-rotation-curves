"""Match bgs faint."""
from __future__ import annotations

import json

from survey_paths import WORK
import fitsio
import numpy as np
from scipy.stats import rankdata

ROOT = WORK
ANA_FILE = ROOT / "lens_environment_analysis.fits"
BF_FILE = ROOT / "bf_stage1_results" / "bf_lens_diagnosis.fits"
OUT_FILE = ROOT / "lens_environment_bf.fits"
SUMMARY_FILE = ROOT / "step6_bf_reweight_summary.json"


def conditional_percentile(x, m, z):
    key = np.floor((m - 8.0) / 0.2).astype("i4") * 100 + np.floor((z - 0.1) / 0.025).astype("i4")
    order = np.argsort(key, kind="stable")
    k = key[order]
    cuts = np.r_[0, 1 + np.flatnonzero(k[1:] != k[:-1]), len(k)]
    ans = np.empty(len(x), "f4")
    for a, b in zip(cuts[:-1], cuts[1:]):
        ii = order[a:b]
        ans[ii] = (
            0.5 if len(ii) == 1 else (rankdata(x[ii], method="average") - 1.0) / (len(ii) - 1.0)
        )
    return ans


def rake_weights(groups, variables, nbins, iterations=30, cap=10.0):
    w = np.ones(len(groups), dtype=float)
    valid = groups >= 0
    for it in range(iterations):
        for x, n in zip(variables, nbins):
            edges = np.unique(np.quantile(x[valid], [i / n for i in range(n + 1)]))
            b = np.clip(np.digitize(x, edges[1:-1]), 0, len(edges) - 2)
            target = np.bincount(b[valid], minlength=len(edges) - 1).astype(float)
            target /= target.sum()
            for g in range(3):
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
    print(f"Reading {ANA_FILE} and {BF_FILE}...", flush=True)
    ana = fitsio.read(str(ANA_FILE))
    bf = fitsio.read(str(BF_FILE))
    assert len(ana) == len(bf), f"Length mismatch: ana={len(ana)}, bf={len(bf)}"
    assert np.array_equal(ana["TARGETID"], bf["TARGETID"]), "TARGETID mismatch between ana and bf"

    # Base ready flag
    ready = (
        (ana["f_geom_ap"] > 0.95)
        & (ana["C_spec_ap"] > 0.80)
        & (ana["environment_sample"] != "INCOMPLETE")
    )
    n_ready = int(ready.sum())
    print(f"Total lenses: {len(ana):,}, Analysis-ready: {n_ready:,}", flush=True)

    # Compute conditional percentile across all parent lenses using SCORE_BF
    print("Computing conditional percentiles from SCORE_BF...", flush=True)
    pct_bf = conditional_percentile(
        bf["SCORE_BF"].astype(float), ana["LOGMSTAR"].astype(float), ana["Z"].astype(float)
    )
    pct_base = ana["environment_percentile_mstarz"].astype(float)

    # Define environmental categories under BF
    env_class_30_bf = np.where(pct_bf < 0.3, "LOW30", np.where(pct_bf >= 0.7, "HIGH30", "MIDDLE40"))
    env_sample_bf = np.where(ready, env_class_30_bf, "INCOMPLETE")

    # Migration statistics on ready lenses
    terc_base = np.where(pct_base[ready] < 0.3, 0, np.where(pct_base[ready] < 0.7, 1, 2))
    terc_bf = np.where(pct_bf[ready] < 0.3, 0, np.where(pct_bf[ready] < 0.7, 1, 2))
    migrating = int((terc_base != terc_bf).sum())
    migrating_frac = float(migrating / n_ready)
    print(
        f"Migrating ready lenses: {migrating:,} / {n_ready:,} ({migrating_frac*100:.3f}%)",
        flush=True,
    )

    # Rake weights on the ready population under BF environment definition
    print("Running iterative marginal raking for BF environment...", flush=True)
    label = np.full(len(ana), -1, dtype=np.int8)
    label[ready & (env_sample_bf == "LOW30")] = 0
    label[ready & (env_sample_bf == "MIDDLE40")] = 1
    label[ready & (env_sample_bf == "HIGH30")] = 2

    variables = [
        ana["LOGMSTAR"].astype(float),
        ana["Z"].astype(float),
        np.nan_to_num(ana["G_MINUS_R"].astype(float), nan=-9.0),
        ana["MORPH_CODE"].astype(float),
    ]
    nbins = [14, 14, 12, 6]

    raked_weights = np.zeros(len(ana), dtype=np.float32)
    raked_weights[ready] = rake_weights(
        label[ready], [x[ready] for x in variables], nbins, iterations=30, cap=10.0
    )

    # Save output catalog
    print(f"Writing {OUT_FILE}...", flush=True)
    out_table = {}
    for col in ana.dtype.names:
        out_table[col] = ana[col]
    out_table["SCORE_BF"] = bf["SCORE_BF"].astype(np.float32)
    out_table["PCT_BF"] = pct_bf.astype(np.float32)
    out_table["ENV_CLASS_30_BF"] = env_class_30_bf
    out_table["ENV_SAMPLE_BF"] = env_sample_bf
    out_table["environment_sample"] = env_sample_bf
    out_table["LENS_WEIGHT_BF"] = raked_weights
    out_table["SUBSET_BF_READY"] = ready.astype(np.bool_)

    fitsio.write(str(OUT_FILE), out_table, clobber=True)

    # Validation summary
    summary = {
        "status": "COMPLETE",
        "total_lenses": len(ana),
        "analysis_ready": n_ready,
        "migrating_lenses": migrating,
        "migrating_fraction": migrating_frac,
        "transition_matrix": {
            "low30_to_low30": int(((terc_base == 0) & (terc_bf == 0)).sum()),
            "low30_to_mid40": int(((terc_base == 0) & (terc_bf == 1)).sum()),
            "low30_to_high30": int(((terc_base == 0) & (terc_bf == 2)).sum()),
            "mid40_to_low30": int(((terc_base == 1) & (terc_bf == 0)).sum()),
            "mid40_to_mid40": int(((terc_base == 1) & (terc_bf == 1)).sum()),
            "mid40_to_high30": int(((terc_base == 1) & (terc_bf == 2)).sum()),
            "high30_to_low30": int(((terc_base == 2) & (terc_bf == 0)).sum()),
            "high30_to_mid40": int(((terc_base == 2) & (terc_bf == 1)).sum()),
            "high30_to_high30": int(((terc_base == 2) & (terc_bf == 2)).sum()),
        },
        "subsamples": {},
    }

    for name in ["LOW30", "MIDDLE40", "HIGH30"]:
        sel = ready & (env_sample_bf == name)
        w = raked_weights[sel]
        neff = float((w.sum() ** 2) / ((w**2).sum())) if len(w) > 0 else 0.0
        summary["subsamples"][name.lower()] = {
            "raw_count": int(sel.sum()),
            "effective_count": neff,
            "effective_fraction": neff / float(sel.sum()) if sel.sum() > 0 else 0.0,
            "logmstar": wstats(ana["LOGMSTAR"][sel], w),
            "redshift": wstats(ana["Z"][sel], w),
            "g_minus_r": wstats(ana["G_MINUS_R"][sel], w),
            "sersic_type5_frac": float(np.average((ana["MORPH_CODE"][sel] == 5), weights=w)),
        }

    with open(SUMMARY_FILE, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to {SUMMARY_FILE}", flush=True)


if __name__ == "__main__":
    main()
