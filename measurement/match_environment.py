"""Freeze E, attach color/morphology, rake samples, and validate environment trends."""
import hashlib, json
from pathlib import Path
from survey_paths import INPUTS, WORK
import fitsio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = WORK
MASTER = ROOT / "lens_isolation_master.fits"
BGS = str(INPUTS / "lss/BGS_BRIGHT_full.dat.fits")


def rake_weights(groups, variables, nbins, iterations=30, cap=10.0):
    w = np.ones(len(groups))
    valid = groups >= 0
    for _ in range(iterations):
        for x, n in zip(variables, nbins):
            edges = np.unique(np.quantile(x[valid], [i / n for i in range(n + 1)]))
            b = np.clip(np.digitize(x, edges[1:-1]), 0, len(edges) - 2)
            target = np.bincount(b[valid], minlength=len(edges) - 1).astype(float)
            target /= target.sum()
            for g in range(3):
                sel = groups == g
                cur = np.bincount(b[sel], weights=w[sel], minlength=len(target))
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
    order = np.argsort(x)
    x = x[order]
    w = w[order]
    c = np.cumsum(w) / w.sum()
    return {
        "mean": float(np.average(x, weights=w)),
        "median": float(np.interp(0.5, c, x)),
        "p16": float(np.interp(0.16, c, x)),
        "p84": float(np.interp(0.84, c, x)),
    }


def main():
    m = fitsio.read(str(MASTER))
    ready = m["environment_sample"] != "INCOMPLETE"
    # Join official BGS imaging properties by TARGETID.
    b = fitsio.read(
        BGS, columns=["TARGETID", "MORPHTYPE", "FLUX_G", "FLUX_R", "FLUX_Z", "EBV", "SHAPE_R"]
    )
    order = np.argsort(b["TARGETID"])
    ids = b["TARGETID"][order]
    j = np.searchsorted(ids, m["TARGETID"])
    ok = j < len(ids)
    ok[ok] &= ids[j[ok]] == m["TARGETID"][ok]
    if not np.all(ok):
        raise RuntimeError(f"BGS join missed {(~ok).sum()} lenses")
    b = b[order[j]]
    fg = np.asarray(b["FLUX_G"], float)
    fr = np.asarray(b["FLUX_R"], float)
    color = np.full(len(m), np.nan)
    good = (fg > 0) & (fr > 0)
    color[good] = -2.5 * np.log10(fg[good] / fr[good])
    morph = np.char.strip(b["MORPHTYPE"].astype("U8"))
    morph_code = np.zeros(len(m), "i2")
    for k, name in enumerate(["PSF", "REX", "EXP", "DEV", "SER"], 1):
        morph_code[morph == name] = k
    label = np.full(len(m), -1, "i1")
    label[m["environment_class_30"] == "LOW30"] = 0
    label[m["environment_class_30"] == "MIDDLE40"] = 1
    label[m["environment_class_30"] == "HIGH30"] = 2
    variables = [
        m["LOGMSTAR"].astype(float),
        m["Z"].astype(float),
        np.nan_to_num(color, nan=-9),
        morph_code.astype(float),
    ]
    weights = np.zeros(len(m))
    weights[ready] = rake_weights(label[ready], [x[ready] for x in variables], [14, 14, 12, 6])

    extra = [("G_MINUS_R", "f4"), ("MORPH_CODE", "i2"), ("LENS_WEIGHT_MATCH", "f4")]
    out = np.empty(len(m), dtype=m.dtype.descr + extra)
    for n in m.dtype.names:
        out[n] = m[n]
    out["G_MINUS_R"] = color
    out["MORPH_CODE"] = morph_code
    out["LENS_WEIGHT_MATCH"] = weights
    path = ROOT / "lens_environment_analysis.fits"
    fitsio.write(str(path), out, extname="LENS_ENV", clobber=True)

    names = ["LOW30", "MIDDLE40", "HIGH30"]
    summary = {
        "frozen": True,
        "blind_to_lensing": True,
        "E_column": "environment_percentile_mstarz",
        "E_definition": "conditional percentile of reliable-spec environment score in 0.2 dex logMstar x 0.025 z cells",
        "display_cuts": {"LOW30": "E<0.30", "MIDDLE40": "0.30<=E<0.70", "HIGH30": "E>=0.70"},
        "weight_column": "LENS_WEIGHT_MATCH",
        "weight_method": "iterative marginal raking to pooled distribution in logMstar,z,g-r,morphology; cap=10",
        "analysis_catalog": str(path),
        "groups": {},
    }
    for k, name in enumerate(names):
        sel = ready & (label == k)
        w = weights[sel]
        morph_frac = {str(q): float(np.sum(w[morph_code[sel] == q]) / w.sum()) for q in range(6)}
        summary["groups"][name] = {
            "n": int(sel.sum()),
            "sum_weight": float(w.sum()),
            "unweighted": {
                "logmstar": wstats(m["LOGMSTAR"][sel], np.ones(sel.sum())),
                "z": wstats(m["Z"][sel], np.ones(sel.sum())),
                "g-r": wstats(color[sel], np.ones(sel.sum())),
            },
            "weighted": {
                "logmstar": wstats(m["LOGMSTAR"][sel], w),
                "z": wstats(m["Z"][sel], w),
                "g-r": wstats(color[sel], w),
            },
            "weighted_morph_fraction": morph_frac,
            "grp_logm": wstats(m["GRP_LOGM"][sel], w),
            "grp_rich": wstats(m["RICH"][sel].astype(float), w),
            "nearest_massive_group_Rp": wstats(m["nearest_massive_group_Rp"][sel], w),
            "hq_group_veto_fraction": float(
                np.average(m["high_quality_group_veto_2mpc"][sel], weights=w)
            ),
            "strict_clean_1mpc_fraction": float(np.average(m["strict_clean_1mpc"][sel], weights=w)),
            "strict_clean_2mpc_fraction": float(np.average(m["strict_clean_2mpc"][sel], weights=w)),
        }
    text = json.dumps(summary, indent=2)
    (ROOT / "environment_validation_summary.json").write_text(text)
    freeze = {
        "status": "FROZEN",
        "created_before_lensing_measurement": True,
        "definition": summary["E_definition"],
        "display_cuts": summary["display_cuts"],
        "master_catalog": str(MASTER),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (ROOT / "environment_definition_frozen.json").write_text(json.dumps(freeze, indent=2))
    print(text, flush=True)

    fig, ax = plt.subplots(2, 3, figsize=(13, 7))
    vars_plot = [("LOGMSTAR", m["LOGMSTAR"]), ("Z", m["Z"]), ("g-r", color)]
    for a, (title, x) in zip(ax[0], vars_plot):
        for k, name in enumerate(names):
            sel = ready & (label == k) & np.isfinite(x)
            a.hist(x[sel], bins=50, weights=weights[sel], density=True, histtype="step", label=name)
        a.set_title(title)
        a.legend(fontsize=8)
    metrics = [
        ("GRP_LOGM", m["GRP_LOGM"]),
        ("nearest group Rp", m["nearest_massive_group_Rp"]),
        ("strict clean 2 Mpc", m["strict_clean_2mpc"].astype(float)),
    ]
    for a, (title, x) in zip(ax[1], metrics):
        vals = []
        for k in range(3):
            sel = ready & (label == k) & np.isfinite(x)
            vals.append(np.average(x[sel], weights=weights[sel]))
        a.plot(names, vals, "o-")
        a.set_title(title)
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(ROOT / "environment_matching_validation.png", dpi=180)


if __name__ == "__main__":
    main()
