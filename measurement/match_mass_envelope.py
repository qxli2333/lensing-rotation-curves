"""Match mass envelope."""
from __future__ import annotations

import json

from survey_paths import WORK
import fitsio
import numpy as np

ROOT = WORK
IN_FILE = ROOT / "lens_environment_analysis.fits"
OUT_FILE = ROOT / "lens_environment_mass_envelope.fits"
SUMMARY_FILE = ROOT / "step2_mass_envelope_summary.json"
VARS = ["LOGMSTAR", "Z", "G_MINUS_R", "MORPH_CODE"]


def rake_weights(groups, variables, nbins, iterations=50, cap=12.0):
    valid = groups >= 0
    w = np.zeros(len(groups), dtype=float)
    w[valid] = 1.0
    for it in range(iterations):
        for x, n in zip(variables, nbins):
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
    logm = data["LOGMSTAR"].astype(float)

    # Quadratic empirical envelope M_complete(z) with corrected de-reddening (FLUX_R / MW_TRANSMISSION_R)
    # Note: 95th percentile near faint limit is an empirical sensitivity threshold, NOT 100% completeness
    # logM_complete_95(z) = 9.043693 + 10.553948 * z - 12.289139 * z^2
    poly95 = [-12.289139265780516, 10.553948332151664, 9.043692887304193]
    m_comp_z = np.polyval(poly95, z)

    # Condition: 0.5 M_lens >= M_complete(z)
    half_mass_logm = logm - np.log10(2.0)
    env_complete_mask = ready & (half_mass_logm >= m_comp_z)
    fixed_tracer_100_mask = ready & (half_mass_logm >= 10.0)  # logM_lens >= 10.301

    n_ready = int(np.count_nonzero(ready))
    n_env = int(np.count_nonzero(env_complete_mask))
    n_fixed = int(np.count_nonzero(fixed_tracer_100_mask))
    print(f"Total ready: {n_ready:,}")
    print(f"Envelope-complete (0.5 M_lens >= M_comp(z)): {n_env:,} ({n_env/n_ready*100:.1f}%)")
    print(f"Fixed companion tracer (logM_comp >= 10.0): {n_fixed:,} ({n_fixed/n_ready*100:.1f}%)")

    # Groups on envelope domain
    group_labels = ["LOW30", "MIDDLE40", "HIGH30"]
    group = np.full(len(data), -1, dtype=np.int8)
    for code, name in enumerate(group_labels):
        group[env_complete_mask & (env == name)] = code

    variables = [
        logm,
        z,
        np.nan_to_num(data["G_MINUS_R"].astype(float), nan=-9.0),
        data["MORPH_CODE"].astype(float),
    ]
    nbins = [12, 12, 10, 6]

    print("Re-raking weights on envelope-complete domain...", flush=True)
    raked_weights = np.zeros(len(data), dtype=np.float32)
    raked = rake_weights(group, [x for x in variables], nbins, iterations=50, cap=12.0)
    raked_weights[env_complete_mask] = raked[env_complete_mask]

    summary = {
        "status": "COMPLETE",
        "empirical_envelope_polynomial": poly95,
        "envelope_definition": "0.5 M_lens >= M_complete_95(z) <=> logM_lens - 0.30103 >= 9.04369 + 10.55395*z - 12.28914*z^2 (corrected de-reddening FLUX_R / MW_TRANSMISSION_R; empirical threshold, not 100% complete)",
        "qualification": "Empirical 95th percentile threshold near faint limit; directionally consistent sensitivity check, not 100% completeness or volume-limited tracer",
        "n_total_ready": n_ready,
        "n_envelope_complete_ready": n_env,
        "fraction_envelope_complete": float(n_env / n_ready),
        "fixed_tracer_cut_logm10": {
            "threshold_comp": 10.0,
            "threshold_lens": 10.301,
            "n_ready": n_fixed,
            "fraction_ready": float(n_fixed / n_ready),
        },
        "groups_envelope": {},
    }

    pooled_w = np.ones(len(data))
    summary["pooled_target"] = {
        "n": n_env,
        "logmstar": wstats(logm[env_complete_mask], pooled_w[env_complete_mask]),
        "z": wstats(z[env_complete_mask], pooled_w[env_complete_mask]),
        "g_minus_r": wstats(data["G_MINUS_R"][env_complete_mask], pooled_w[env_complete_mask]),
    }

    for code, name in enumerate(group_labels):
        sel = env_complete_mask & (group == code)
        w = raked_weights[sel]
        n_sel = int(sel.sum())
        eff_n = float(w.sum() ** 2 / np.sum(w**2))
        morph_frac = {
            str(q): float(np.sum(w[data["MORPH_CODE"][sel] == q]) / w.sum()) for q in range(6)
        }
        summary["groups_envelope"][name] = {
            "n": n_sel,
            "sum_weight": float(w.sum()),
            "effective_n": eff_n,
            "fraction_effective": eff_n / n_sel,
            "unweighted": {
                "logmstar": wstats(logm[sel], np.ones(n_sel)),
                "z": wstats(z[sel], np.ones(n_sel)),
                "g_minus_r": wstats(data["G_MINUS_R"][sel], np.ones(n_sel)),
            },
            "weighted": {
                "logmstar": wstats(logm[sel], w),
                "z": wstats(z[sel], w),
                "g_minus_r": wstats(data["G_MINUS_R"][sel], w),
            },
            "weighted_morph_fractions": morph_frac,
            "strict_clean_1mpc_count": int(np.count_nonzero(data["strict_clean_1mpc"][sel])),
            "strict_clean_2mpc_count": int(np.count_nonzero(data["strict_clean_2mpc"][sel])),
        }
        print(f"Group {name}: N = {n_sel:,}, N_eff = {eff_n:,.1f} ({eff_n/n_sel*100:.1f}%)")
        print(
            f"  M* weighted mean: {summary['groups_envelope'][name]['weighted']['logmstar']['mean']:.4f}"
        )
        print(
            f"  z weighted mean:  {summary['groups_envelope'][name]['weighted']['z']['mean']:.4f}"
        )
        print(
            f"  g-r weighted mean:{summary['groups_envelope'][name]['weighted']['g_minus_r']['mean']:.4f}"
        )

    # Clean lenses survival on envelope domain
    for c in ["strict_clean_1mpc", "strict_clean_2mpc"]:
        n_c_base = int(np.count_nonzero(data[c]))
        n_c_env = int(np.count_nonzero(data[c] & env_complete_mask))
        summary[f"{c}_survival"] = {
            "baseline_count": n_c_base,
            "envelope_count": n_c_env,
            "fraction_retained": float(n_c_env / n_c_base),
        }
        print(f"{c}: baseline = {n_c_base:,}, envelope = {n_c_env:,} ({n_c_env/n_c_base*100:.1f}%)")

    # Add columns and save
    print(f"Writing catalog to {OUT_FILE}...", flush=True)
    extra = [("LENS_WEIGHT_MASS_ENVELOPE", "f4"), ("SUBSET_MASS_ENVELOPE", "?")]
    out_table = np.empty(len(data), dtype=data.dtype.descr + extra)
    for name in data.dtype.names:
        out_table[name] = data[name]
    out_table["LENS_WEIGHT_MASS_ENVELOPE"] = raked_weights
    out_table["SUBSET_MASS_ENVELOPE"] = env_complete_mask
    fitsio.write(str(OUT_FILE), out_table, extname="LENS_ENV", clobber=True)

    SUMMARY_FILE.write_text(json.dumps(summary, indent=2))
    print(f"Saved Step 2 summary to {SUMMARY_FILE}", flush=True)


if __name__ == "__main__":
    main()
