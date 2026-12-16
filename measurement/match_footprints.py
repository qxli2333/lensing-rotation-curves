"""Match footprints."""
import json
import time

from survey_paths import WORK
import numpy as np
import fitsio
import healpy as hp
from astropy.coordinates import SkyCoord
import astropy.units as u

ROOT = WORK
OUT = ROOT / "pairwise_redo"
LOGMSTAR_BINS = 16
Z_BINS = 16
GR_BINS = 12
SERN_BINS = 6
CAP = 12.0
ITER = 60
EFFN_FLOOR = 0.6
KS_ALLSKY_THRESH = 0.02
KS_FP_THRESH = 0.05
DLOGM_ALLSKY_THRESH = 0.005
DLOGM_FP_THRESH = 0.02
DGR_ALLSKY_THRESH = 0.005

ENV_NAMES = ["LOW30", "MIDDLE40", "HIGH30"]
FPS = ["NGC", "SGC", "DESY3"]
PAIRS = [("LOW30", "HIGH30"), ("LOW30", "MIDDLE40"), ("MIDDLE40", "HIGH30")]


def weighted_mean_std(x, w):
    q = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if not np.any(q):
        return float("nan"), float("nan"), 0
    m = np.average(x[q], weights=w[q])
    v = np.average((x[q] - m) ** 2, weights=w[q])
    return float(m), float(np.sqrt(v)), int(q.sum())


def weighted_ks(x1, w1, x2, w2):
    q1 = np.isfinite(x1) & np.isfinite(w1) & (w1 > 0)
    q2 = np.isfinite(x2) & np.isfinite(w2) & (w2 > 0)
    x1, w1 = x1[q1], w1[q1]
    x2, w2 = x2[q2], w2[q2]
    if len(x1) == 0 or len(x2) == 0:
        return float("nan")
    xs = np.union1d(x1, x2)

    def ecdf(vals, wts, at):
        o = np.argsort(vals)
        v = vals[o]
        wc = np.cumsum(wts[o])
        wc = wc / wc[-1]
        idx = np.searchsorted(v, at, side="right") - 1
        out = np.zeros(len(at))
        good = idx >= 0
        out[good] = wc[idx[good]]
        return out

    F1 = ecdf(x1, w1, xs)
    F2 = ecdf(x2, w2, xs)
    return float(np.max(np.abs(F1 - F2)))


def categorical_fracs(codes, w, ncat):
    f = np.zeros(ncat)
    q = np.isfinite(w) & (w > 0) & (codes >= 0)
    for c in range(ncat):
        f[c] = w[q & (codes == c)].sum()
    tot = f.sum()
    return f / tot if tot > 0 else f


def eff_n(w):
    q = np.isfinite(w) & (w > 0)
    s = w[q].sum()
    s2 = (w[q] ** 2).sum()
    return float(s * s / s2) if s2 > 0 else 0.0


def rake_joint(group, variables, cap=CAP, iterations=ITER):
    n = len(group)
    w = np.zeros(n)
    valid = group >= 0
    w[valid] = 1.0
    ngroup = int(group[valid].max()) + 1 if np.any(valid) else 0
    prepared = []
    for v in variables:
        if v["kind"] == "continuous":
            x = np.asarray(v["values"], float)
            q = valid & np.isfinite(x)
            edges = np.unique(np.quantile(x[q], np.linspace(0, 1, v["nbins"] + 1)))
            b = np.clip(np.digitize(x, edges[1:-1]), 0, len(edges) - 2)
            ncat_eff = len(edges) - 1
            mask = q
        else:
            b = np.asarray(v["codes"], int)
            ncat_eff = v["ncat"]
            mask = valid & (b >= 0)
        target = np.bincount(b[mask], minlength=ncat_eff).astype(float)
        target = target / target.sum() if target.sum() > 0 else target
        prepared.append(
            {"name": v["name"], "b": b, "mask": mask, "target": target, "ncat": ncat_eff}
        )
    convergence = {p["name"]: [] for p in prepared}
    for it in range(iterations):
        for p in prepared:
            maxdev = 0.0
            for g in range(ngroup):
                sel = (group == g) & p["mask"]
                if not np.any(sel):
                    continue
                cur = np.bincount(p["b"][sel], weights=w[sel], minlength=p["ncat"])
                cur = cur / cur.sum() if cur.sum() > 0 else cur
                ratio = np.divide(p["target"], cur, out=np.ones_like(p["target"]), where=cur > 0)
                w[sel] *= ratio[p["b"][sel]]
                w[sel] /= np.mean(w[sel])
                w[sel] = np.minimum(w[sel], cap)
                maxdev = max(maxdev, float(np.max(np.abs(cur - p["target"]))))
            convergence[p["name"]].append(maxdev)
    frac_at_cap = float(np.mean(w[valid] >= cap * 0.999)) if np.any(valid) else 0.0
    return w, convergence, frac_at_cap


def build_morph_composite(morph_code, sersic_n, bin_mask, n_bins=SERN_BINS):
    composite = np.full(len(morph_code), -1, dtype=int)
    fixed = bin_mask & (morph_code >= 1) & (morph_code <= 4)
    composite[fixed] = morph_code[fixed]
    ser = bin_mask & (morph_code == 5)
    n = sersic_n
    q = ser & np.isfinite(n)
    nedges_used = 0
    if q.sum() > 0:
        edges = np.unique(np.quantile(n[q], np.linspace(0, 1, n_bins + 1)))
        nedges_used = len(edges) - 1
        b = np.clip(np.digitize(n[q], edges[1:-1]), 0, len(edges) - 2)
        composite[q] = 5 + b
    ncat = 5 + nedges_used
    return composite, ncat


def variables_for(logmstar, z, gr, composite, ncat):
    return [
        {"name": "LOGMSTAR", "kind": "continuous", "values": logmstar, "nbins": LOGMSTAR_BINS},
        {"name": "Z", "kind": "continuous", "values": z, "nbins": Z_BINS},
        {"name": "MORPH_TYPE", "kind": "categorical", "codes": composite, "ncat": ncat},
        {"name": "G_MINUS_R", "kind": "continuous", "values": gr, "nbins": GR_BINS},
    ]


# ---------------- per-bin, per-footprint rake with eff-N-floor fallback ----------------


def rake_bin_perfootprint(bin_mask, env, fp_idx, logmstar, z, gr, morph_code, sersic_n, w_current):
    n = len(bin_mask)
    valid = bin_mask & (env >= 0) & (fp_idx >= 0)

    # ---- Primary path: group = env*3+fp over the WHOLE bin -> edges/target = all-sky bin pool ----
    group9 = np.full(n, -1, int)
    group9[valid] = env[valid] * 3 + fp_idx[valid]
    composite, ncat = build_morph_composite(morph_code, sersic_n, bin_mask)
    variables = variables_for(logmstar, z, gr, composite, ncat)
    w_primary, conv, frac_cap = rake_joint(group9, variables)

    # ---- eff-N floor check per (environment, footprint) cell, vs CURRENT weight in that cell ----
    floor_fail = []
    effn_table = {}
    for e in range(3):
        for f in range(3):
            sel = valid & (env == e) & (fp_idx == f)
            key = f"{ENV_NAMES[e]}_{FPS[f]}"
            if not np.any(sel):
                effn_table[key] = None
                continue
            eff_new = eff_n(w_primary[sel])
            eff_cur = eff_n(w_current[sel])
            effn_table[key] = {
                "n": int(sel.sum()),
                "eff_cur": eff_cur,
                "eff_new_primary": eff_new,
                "ratio_primary": (eff_new / eff_cur) if eff_cur > 0 else None,
            }
            if eff_cur > 0 and eff_new < EFFN_FLOOR * eff_cur:
                floor_fail.append(
                    {
                        "env": ENV_NAMES[e],
                        "footprint": FPS[f],
                        "eff_new_primary": eff_new,
                        "eff_cur": eff_cur,
                        "ratio": eff_new / eff_cur,
                    }
                )

    fallback_used = len(floor_fail) > 0
    w_final = w_primary
    ncat_used = {"all_sky": ncat}
    fallback_frac_cap = {}
    fallback_conv = {}
    if fallback_used:
        w_final = np.zeros(n)
        for f in range(3):
            fp_mask = valid & (fp_idx == f)
            group3 = np.full(n, -1, int)
            group3[fp_mask] = env[fp_mask]
            composite_fp, ncat_fp = build_morph_composite(morph_code, sersic_n, fp_mask)
            ncat_used[FPS[f]] = ncat_fp
            variables_fp = variables_for(logmstar, z, gr, composite_fp, ncat_fp)
            w_fp, conv_fp, frac_cap_fp = rake_joint(group3, variables_fp)
            w_final[fp_mask] = w_fp[fp_mask]
            fallback_frac_cap[FPS[f]] = frac_cap_fp
            fallback_conv[FPS[f]] = {k: v[-5:] for k, v in conv_fp.items()}
        # recompute eff-N ratios for the fallback weights too (informational)
        for e in range(3):
            for f in range(3):
                sel = valid & (env == e) & (fp_idx == f)
                key = f"{ENV_NAMES[e]}_{FPS[f]}"
                if not np.any(sel) or effn_table[key] is None:
                    continue
                eff_new_fb = eff_n(w_final[sel])
                eff_cur = effn_table[key]["eff_cur"]
                effn_table[key]["eff_new_fallback"] = eff_new_fb
                effn_table[key]["ratio_fallback"] = (eff_new_fb / eff_cur) if eff_cur > 0 else None

    return {
        "w_final": w_final,
        "fallback_used": fallback_used,
        "floor_fail_primary": floor_fail,
        "convergence_last5_primary": {k: v[-5:] for k, v in conv.items()},
        "frac_at_cap_primary": frac_cap,
        "n_categories_morph_composite": ncat_used,
        "fallback_frac_at_cap": fallback_frac_cap,
        "fallback_convergence_last5": fallback_conv,
        "eff_n_table": effn_table,
        "valid": valid,
        "env": env,
        "fp_idx": fp_idx,
    }


# ---------------- checkpoints: all-sky and per-footprint, for the 3 pairings ----------------


def pairing_stats(s1, s2, logmstar, z, gr, morph_code, sersic_n, w):
    m1, sd1, n1 = weighted_mean_std(logmstar[s1], w[s1])
    m2, sd2, n2 = weighted_mean_std(logmstar[s2], w[s2])
    g1, _, _ = weighted_mean_std(gr[s1], w[s1])
    g2, _, _ = weighted_mean_std(gr[s2], w[s2])
    ks_lm = weighted_ks(logmstar[s1], w[s1], logmstar[s2], w[s2])
    ks_z = weighted_ks(z[s1], w[s1], z[s2], w[s2])
    ks_gr = weighted_ks(gr[s1], w[s1], gr[s2], w[s2])
    sersel1 = s1 & (morph_code == 5) & np.isfinite(sersic_n)
    sersel2 = s2 & (morph_code == 5) & np.isfinite(sersic_n)
    ks_n = weighted_ks(sersic_n[sersel1], w[sersel1], sersic_n[sersel2], w[sersel2])
    f1 = categorical_fracs(morph_code[s1], w[s1], 6)
    f2 = categorical_fracs(morph_code[s2], w[s2], 6)
    morph_maxdev = float(np.max(np.abs(f1 - f2)))
    return {
        "n1": n1,
        "n2": n2,
        "eff_n1": eff_n(w[s1]),
        "eff_n2": eff_n(w[s2]),
        "delta_logmstar": m1 - m2,
        "delta_g_minus_r": g1 - g2,
        "delta_z": None,
        "ks_logmstar": ks_lm,
        "ks_z": ks_z,
        "ks_g_minus_r": ks_gr,
        "ks_sersic_n": ks_n,
        "morph_frac_maxdelta": morph_maxdev,
    }


def checkpoint_allsky(stat):
    checks = {
        "delta_logmstar_lt_0p005": abs(stat["delta_logmstar"]) < DLOGM_ALLSKY_THRESH,
        "delta_g_minus_r_lt_0p005": abs(stat["delta_g_minus_r"]) < DGR_ALLSKY_THRESH,
        "ks_logmstar_lt_0p02": stat["ks_logmstar"] < KS_ALLSKY_THRESH,
        "ks_z_lt_0p02": stat["ks_z"] < KS_ALLSKY_THRESH,
        "ks_g_minus_r_lt_0p02": stat["ks_g_minus_r"] < KS_ALLSKY_THRESH,
        "ks_sersic_n_lt_0p02": (
            stat["ks_sersic_n"] < KS_ALLSKY_THRESH if np.isfinite(stat["ks_sersic_n"]) else True
        ),
    }
    checks["ALL_PASS"] = all(checks.values())
    return checks


def checkpoint_fp(stat):
    checks = {
        "ks_logmstar_lt_0p05": (
            stat["ks_logmstar"] < KS_FP_THRESH if np.isfinite(stat["ks_logmstar"]) else True
        ),
        "ks_z_lt_0p05": (stat["ks_z"] < KS_FP_THRESH if np.isfinite(stat["ks_z"]) else True),
        "ks_g_minus_r_lt_0p05": (
            stat["ks_g_minus_r"] < KS_FP_THRESH if np.isfinite(stat["ks_g_minus_r"]) else True
        ),
        "ks_sersic_n_lt_0p05": (
            stat["ks_sersic_n"] < KS_FP_THRESH if np.isfinite(stat["ks_sersic_n"]) else True
        ),
        "delta_logmstar_lt_0p02": abs(stat["delta_logmstar"]) < DLOGM_FP_THRESH,
    }
    checks["ALL_PASS"] = all(checks.values())
    return checks


def evaluate_bin(rake_result, logmstar, z, gr, morph_code, sersic_n, w_current):
    valid = rake_result["valid"]
    env = rake_result["env"]
    fp_idx = rake_result["fp_idx"]
    w = rake_result["w_final"]
    out = {"all_sky": {}, "per_footprint": {}, "eff_n_floor": {}}
    all_pass = True
    for e1, e2 in PAIRS:
        pkey = f"{e1}_vs_{e2}"
        s1 = valid & (env == {"LOW30": 0, "MIDDLE40": 1, "HIGH30": 2}[e1])
        s2 = valid & (env == {"LOW30": 0, "MIDDLE40": 1, "HIGH30": 2}[e2])
        stat = pairing_stats(s1, s2, logmstar, z, gr, morph_code, sersic_n, w)
        ck = checkpoint_allsky(stat)
        out["all_sky"][pkey] = {"stat": stat, "checkpoint": ck}
        all_pass &= ck["ALL_PASS"]
        out["per_footprint"][pkey] = {}
        for f in range(3):
            fs1 = s1 & (fp_idx == f)
            fs2 = s2 & (fp_idx == f)
            statf = pairing_stats(fs1, fs2, logmstar, z, gr, morph_code, sersic_n, w)
            ckf = checkpoint_fp(statf)
            out["per_footprint"][pkey][FPS[f]] = {"stat": statf, "checkpoint": ckf}
            all_pass &= ckf["ALL_PASS"]
    # eff-N floor: every (env,footprint) cell must be >=60% of current in that cell
    effn_ok = True
    for key, v in rake_result["eff_n_table"].items():
        if v is None:
            continue
        ratio = v.get("ratio_fallback", v.get("ratio_primary"))
        if ratio is not None and ratio < EFFN_FLOOR:
            effn_ok = False
        out["eff_n_floor"][key] = v
    all_pass &= effn_ok
    out["ALL_PASS"] = bool(all_pass)
    out["fallback_used"] = rake_result["fallback_used"]
    out["floor_fail_primary"] = rake_result["floor_fail_primary"]
    out["n_categories_morph_composite"] = rake_result["n_categories_morph_composite"]
    return out


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)

    comp = np.load(ROOT / "completeness_nside256.npz")
    geom = comp["decade_geom"]
    nside = int(comp["nside"])
    assert geom.sum() == 204731, f"decade_geom sum changed unexpectedly: {geom.sum()}"

    cols_s = [
        "TARGETID",
        "RA",
        "DEC",
        "Z",
        "LOGMSTAR",
        "G_MINUS_R",
        "MORPH_CODE",
        "environment_sample",
        "SERSIC_N",
        "SERSIC_CLASS",
        "W_SERSIC_ENV",
        "LENS_WEIGHT_MATCH",
    ]
    s = fitsio.read(str(ROOT / "lens_environment_sersic.fits"), columns=cols_s)
    cols_m = ["TARGETID", "STELLAR_MASS_BIN", "W_STELLAR_MASS_ENV", "environment_sample"]
    m = fitsio.read(str(ROOT / "lens_stellar_mass_analysis.fits"), columns=cols_m)
    assert np.array_equal(s["TARGETID"], m["TARGETID"]), "TARGETID order mismatch"
    n_all = len(s)

    pix = hp.ang2pix(nside, s["RA"], s["DEC"], lonlat=True)
    decade = geom[pix]
    coord = SkyCoord(ra=s["RA"] * u.deg, dec=s["DEC"] * u.deg, frame="icrs")
    b = coord.galactic.b.deg
    is_ngc = decade & (b > 0)
    is_sgc = decade & (b < 0)
    is_desy3 = ~decade
    env_s = np.char.strip(s["environment_sample"].astype("U16"))
    env_m = np.char.strip(m["environment_sample"].astype("U16"))
    assert np.array_equal(env_s, env_m), "environment_sample mismatch"
    ready = env_s != "INCOMPLETE"
    n_ngc = int((ready & is_ngc).sum())
    n_sgc = int((ready & is_sgc).sum())
    n_desy3 = int((ready & is_desy3).sum())
    print(
        f"footprint counts: NGC={n_ngc} SGC={n_sgc} DESY3={n_desy3} (expect 314914/31389/21152)",
        flush=True,
    )
    assert (
        n_ngc == 314914 and n_sgc == 31389 and n_desy3 == 21152
    ), "FOOTPRINT RECIPE MISMATCH -- STOP"
    print("FOOTPRINT RECIPE VALIDATED EXACTLY.", flush=True)

    fp_idx = np.full(n_all, -1, int)
    fp_idx[is_ngc] = 0
    fp_idx[is_sgc] = 1
    fp_idx[is_desy3] = 2

    env_code = np.full(n_all, -1, int)
    for name, code in {"LOW30": 0, "MIDDLE40": 1, "HIGH30": 2}.items():
        env_code[env_s == name] = code

    logmstar = s["LOGMSTAR"].astype(float)
    z = s["Z"].astype(float)
    gr = s["G_MINUS_R"].astype(float)
    morph_code = s["MORPH_CODE"].astype(int)
    sersic_n = s["SERSIC_N"].astype(float)
    sersic_class = s["SERSIC_CLASS"].astype(int)
    w_sersic_env = s["W_SERSIC_ENV"].astype(float)
    w_stellar_mass_env = m["W_STELLAR_MASS_ENV"].astype(float)
    lens_weight_match = s["LENS_WEIGHT_MATCH"].astype(float)
    stellar_mass_bin = m["STELLAR_MASS_BIN"].astype(int)

    diagnostics = {
        "footprint_validation": f"EXACT MATCH to 314914/{n_sgc}/{n_desy3}",
        "config": {
            "LOGMSTAR_BINS": LOGMSTAR_BINS,
            "Z_BINS": Z_BINS,
            "GR_BINS": GR_BINS,
            "SERN_BINS": SERN_BINS,
            "CAP": CAP,
            "ITER": ITER,
            "EFFN_FLOOR": EFFN_FLOOR,
            "KS_ALLSKY_THRESH": KS_ALLSKY_THRESH,
            "KS_FP_THRESH": KS_FP_THRESH,
            "DLOGM_ALLSKY_THRESH": DLOGM_ALLSKY_THRESH,
            "DLOGM_FP_THRESH": DLOGM_FP_THRESH,
        },
        "bins": {},
        "GO_NO_GO": {},
    }

    w_new_morph = np.zeros(n_all)
    bin_label_morph = np.full(n_all, -1, dtype="i1")
    env_label_morph = np.full(n_all, -1, dtype="i1")
    for cls_name, cls_code in [("late", 0), ("early", 1)]:
        bin_mask = ready & (sersic_class == cls_code)
        rr = rake_bin_perfootprint(
            bin_mask, env_code, fp_idx, logmstar, z, gr, morph_code, sersic_n, w_sersic_env
        )
        w_new_morph[bin_mask] = rr["w_final"][bin_mask]
        bin_label_morph[bin_mask] = cls_code
        env_label_morph[bin_mask] = env_code[bin_mask]
        ev = evaluate_bin(rr, logmstar, z, gr, morph_code, sersic_n, w_sersic_env)
        diagnostics["bins"][cls_name] = ev
        diagnostics["GO_NO_GO"][cls_name] = "GO" if ev["ALL_PASS"] else "NO-GO"
        print(
            f'{cls_name}: fallback={ev["fallback_used"]} GO_NO_GO={diagnostics["GO_NO_GO"][cls_name]} '
            f"({time.time()-t0:.1f}s)",
            flush=True,
        )

    w_new_mass = np.zeros(n_all)
    bin_label_mass = np.full(n_all, -1, dtype="i1")
    env_label_mass = np.full(n_all, -1, dtype="i1")
    for tname, tcode in [("mass_low", 0), ("mass_middle", 1), ("mass_high", 2)]:
        bin_mask = ready & (stellar_mass_bin == tcode)
        rr = rake_bin_perfootprint(
            bin_mask, env_code, fp_idx, logmstar, z, gr, morph_code, sersic_n, w_stellar_mass_env
        )
        w_new_mass[bin_mask] = rr["w_final"][bin_mask]
        bin_label_mass[bin_mask] = tcode
        env_label_mass[bin_mask] = env_code[bin_mask]
        ev = evaluate_bin(rr, logmstar, z, gr, morph_code, sersic_n, w_stellar_mass_env)
        diagnostics["bins"][tname] = ev
        diagnostics["GO_NO_GO"][tname] = "GO" if ev["ALL_PASS"] else "NO-GO"
        print(
            f'{tname}: fallback={ev["fallback_used"]} GO_NO_GO={diagnostics["GO_NO_GO"][tname]} '
            f"({time.time()-t0:.1f}s)",
            flush=True,
        )

    # ---- full-sample diagnostic: no bin restriction, current weight = LENS_WEIGHT_MATCH ----
    bin_mask = ready.copy()
    rr = rake_bin_perfootprint(
        bin_mask, env_code, fp_idx, logmstar, z, gr, morph_code, sersic_n, lens_weight_match
    )
    w_new_full = np.zeros(n_all)
    w_new_full[bin_mask] = rr["w_final"][bin_mask]
    env_label_full = np.full(n_all, -1, dtype="i1")
    env_label_full[bin_mask] = env_code[bin_mask]
    ev = evaluate_bin(rr, logmstar, z, gr, morph_code, sersic_n, lens_weight_match)
    diagnostics["bins"]["fullsample"] = ev
    diagnostics["GO_NO_GO"]["fullsample"] = "GO" if ev["ALL_PASS"] else "NO-GO"
    print(
        f'fullsample: fallback={ev["fallback_used"]} GO_NO_GO={diagnostics["GO_NO_GO"]["fullsample"]} '
        f"({time.time()-t0:.1f}s)",
        flush=True,
    )

    # ---- write output FITS (row-aligned; weight 0 / label -1 outside membership) ----
    out_s = np.empty(
        n_all,
        dtype=[
            ("TARGETID", s["TARGETID"].dtype),
            ("BIN", "i1"),
            ("ENV", "i1"),
            ("FP", "i1"),
            ("W_PAIRWISE_MORPH_FP", "f4"),
        ],
    )
    out_s["TARGETID"] = s["TARGETID"]
    out_s["BIN"] = bin_label_morph
    out_s["ENV"] = env_label_morph
    out_s["FP"] = fp_idx
    out_s["W_PAIRWISE_MORPH_FP"] = w_new_morph.astype("f4")
    fitsio.write(
        str(OUT / "pairwise_weights_morphology_fp.fits"),
        out_s,
        extname="PAIRWISE_MORPH_FP",
        clobber=True,
    )

    out_m = np.empty(
        n_all,
        dtype=[
            ("TARGETID", m["TARGETID"].dtype),
            ("BIN", "i1"),
            ("ENV", "i1"),
            ("FP", "i1"),
            ("W_PAIRWISE_MASS_FP", "f4"),
        ],
    )
    out_m["TARGETID"] = m["TARGETID"]
    out_m["BIN"] = bin_label_mass
    out_m["ENV"] = env_label_mass
    out_m["FP"] = fp_idx
    out_m["W_PAIRWISE_MASS_FP"] = w_new_mass.astype("f4")
    fitsio.write(
        str(OUT / "pairwise_weights_stellar_mass_fp.fits"),
        out_m,
        extname="PAIRWISE_MASS_FP",
        clobber=True,
    )

    out_f = np.empty(
        n_all,
        dtype=[
            ("TARGETID", s["TARGETID"].dtype),
            ("ENV", "i1"),
            ("FP", "i1"),
            ("W_PAIRWISE_FULL_FP", "f4"),
        ],
    )
    out_f["TARGETID"] = s["TARGETID"]
    out_f["ENV"] = env_label_full
    out_f["FP"] = fp_idx
    out_f["W_PAIRWISE_FULL_FP"] = w_new_full.astype("f4")
    fitsio.write(
        str(OUT / "pairwise_weights_fullsample_fp.fits"),
        out_f,
        extname="PAIRWISE_FULL_FP",
        clobber=True,
    )

    diagnostics["elapsed_seconds"] = time.time() - t0
    diagnostics["output_fits"] = {
        "morphology": str(OUT / "pairwise_weights_morphology_fp.fits"),
        "stellar_mass": str(OUT / "pairwise_weights_stellar_mass_fp.fits"),
        "fullsample": str(OUT / "pairwise_weights_fullsample_fp.fits"),
    }
    (OUT / "stage2_fp_rake_diagnostics.json").write_text(json.dumps(diagnostics, indent=2))
    print("GO_NO_GO summary:", json.dumps(diagnostics["GO_NO_GO"], indent=2), flush=True)
    print(f"TOTAL elapsed: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
