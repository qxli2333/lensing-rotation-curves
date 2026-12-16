"""DESI spec-z environment master table; Gfinder groups are diagnostics."""
import json

from survey_paths import INPUTS, WORK
import fitsio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.cosmology import FlatLambdaCDM
from scipy.spatial import cKDTree
from scipy.stats import rankdata

OUT = WORK
PARENT = OUT / "bgs_parent_gfinder_fastspecfit.fits"
AP = OUT / "lens_aperture_catalog.fits"
GROUP = str(INPUTS / "gfinder/DESIDR9.y1.v1_group.fits")
COSMO = FlatLambdaCDM(H0=70, Om0=0.3)
C = 299792.458
EDGES = np.geomspace(0.05, 5.0, 16)


def xyz(ra, dec):
    a, d = np.deg2rad(ra), np.deg2rad(dec)
    c = np.cos(d)
    return np.stack((c * np.cos(a), c * np.sin(a), np.sin(d)), axis=-1)


def rp(u, v, da):
    chord = np.linalg.norm(v - u, axis=1)
    return 2 * np.arcsin(np.minimum(chord / 2, 1)) * da


def conditional_percentile(x, m, z):
    key = np.floor((m - 8) / 0.2).astype("i4") * 100 + np.floor((z - 0.1) / 0.025).astype("i4")
    order = np.argsort(key, kind="stable")
    k = key[order]
    cuts = np.r_[0, 1 + np.flatnonzero(k[1:] != k[:-1]), len(k)]
    ans = np.empty(len(x), "f4")
    for a, b in zip(cuts[:-1], cuts[1:]):
        ii = order[a:b]
        ans[ii] = 0.5 if len(ii) == 1 else (rankdata(x[ii], method="average") - 1) / (len(ii) - 1)
    return ans


def main():
    p = fitsio.read(
        str(PARENT),
        columns=[
            "TARGETID",
            "RA",
            "DEC",
            "Z",
            "ZWARN",
            "DELTACHI2",
            "COADD_FIBERSTATUS",
            "LOGMSTAR",
            "LOGMSTAR_IVAR",
            "IGRP",
            "RANK",
        ],
    )
    l = fitsio.read(
        str(AP),
        columns=[
            "TARGETID",
            "RA",
            "DEC",
            "Z",
            "LOGMSTAR",
            "IGRP",
            "RANK",
            "GRP_LOGM",
            "RICH",
            "NTILE",
            "f_geom_ap",
            "C_spec_ap",
            "f_geom_5mpc",
            "C_spec_5mpc",
        ],
    )
    print(f"Parent {len(p)}; lens {len(l)}", flush=True)
    px = xyz(p["RA"], p["DEC"])
    tree = cKDTree(px)
    lx = xyz(l["RA"], l["DEC"])
    da = COSMO.angular_diameter_distance(l["Z"]).value
    spec = (p["ZWARN"] == 0) & (p["DELTACHI2"] > 40) & (p["COADD_FIBERSTATUS"] == 0) & (p["Z"] > 0)
    mass = np.isfinite(p["LOGMSTAR"]) & (p["LOGMSTAR"] > 0) & (p["LOGMSTAR_IVAR"] > 0)

    g = fitsio.read(GROUP, columns=["IGRP", "GRP_RA", "GRP_DEC", "GRP_Z", "GRP_LOGM", "RICH"])
    g = g[(g["GRP_LOGM"] >= 12.5) & (g["GRP_Z"] > 0.03) & (g["GRP_Z"] < 0.6)]
    gx = xyz(g["GRP_RA"], g["GRP_DEC"])
    gtree = cKDTree(gx)
    gz = g["GRP_Z"].astype("f8").copy()
    gspec = np.zeros(len(g), bool)
    pi = np.flatnonzero(spec & (p["RANK"] == 0) & (p["IGRP"] > 0))
    gi = np.searchsorted(g["IGRP"], p["IGRP"][pi])
    ok = gi < len(g)
    ok[ok] &= g["IGRP"][gi[ok]] == p["IGRP"][pi[ok]]
    gz[gi[ok]] = p["Z"][pi[ok]]
    gspec[gi[ok]] = True
    print(f"Massive groups {len(g)}; spec-central supported {gspec.sum()}", flush=True)

    extra = [
        ("MSTAR", "f8"),
        ("N_spec_comp_1mpc", "i4"),
        ("N_spec_comp_2mpc", "i4"),
        ("N_spec_comp_4mpc", "i4"),
        ("nearest_spec_comp_Rp", "f4"),
        ("spec_environment_score", "f4"),
        ("nearest_massive_group_Rp", "f4"),
        ("nearest_massive_group_logm", "f4"),
        ("nearest_massive_group_rich", "i4"),
        ("nearest_massive_group_spec_supported", "?"),
        ("high_quality_group_veto_2mpc", "?"),
        ("environment_percentile_mstarz", "f4"),
        ("environment_class_20", "S12"),
        ("environment_class_30", "S12"),
        ("strict_clean_1mpc", "?"),
        ("strict_clean_2mpc", "?"),
        ("environment_sample", "S16"),
        ("strict_control_status", "S16"),
    ]
    o = np.empty(len(l), dtype=l.dtype.descr + extra)
    for n in l.dtype.names:
        o[n] = l[n]
    o["MSTAR"] = 10 ** l["LOGMSTAR"]
    for n in ["N_spec_comp_1mpc", "N_spec_comp_2mpc", "N_spec_comp_4mpc"]:
        o[n] = 0
    for n in ["nearest_spec_comp_Rp", "nearest_massive_group_Rp", "nearest_massive_group_logm"]:
        o[n] = np.nan
    o["spec_environment_score"] = 0
    o["nearest_massive_group_rich"] = -1
    o["nearest_massive_group_spec_supported"] = False
    o["high_quality_group_veto_2mpc"] = False
    profile = np.zeros((len(l), len(EDGES) - 1), dtype="u2")

    for i in range(len(l)):
        zi, dai = l["Z"][i], da[i]
        ids = np.asarray(tree.query_ball_point(lx[i], 2 * np.sin(0.5 * 4 / dai)), dtype="i8")
        ids = ids[p["TARGETID"][ids] != l["TARGETID"][i]]
        if len(ids):
            rr = rp(lx[i], px[ids], dai)
            dv = C * np.abs(p["Z"][ids] - zi) / (1 + zi)
            comp = (
                spec[ids]
                & mass[ids]
                & (dv < 1000)
                & (p["LOGMSTAR"][ids] > l["LOGMSTAR"][i] + np.log10(0.5))
            )
            cr = rr[comp]
            o["N_spec_comp_1mpc"][i] = np.count_nonzero(cr < 1)
            o["N_spec_comp_2mpc"][i] = np.count_nonzero(cr < 2)
            o["N_spec_comp_4mpc"][i] = len(cr)
            if len(cr):
                o["nearest_spec_comp_Rp"][i] = cr.min()
                o["spec_environment_score"][i] = np.exp(-0.5 * (cr / 2) ** 2).sum()
            profile[i] = np.histogram(rr[spec[ids] & (dv < 1000)], bins=EDGES)[0]
        gids = np.asarray(gtree.query_ball_point(lx[i], 2 * np.sin(0.5 * 10 / dai)), dtype="i8")
        if len(gids):
            gids = gids[g["IGRP"][gids] != l["IGRP"][i]]
        if len(gids):
            gr = rp(lx[i], gx[gids], dai)
            gv = C * np.abs(gz[gids] - zi) / (1 + zi)
            assoc = np.where(gspec[gids], gv < 1000, np.abs(gz[gids] - zi) < 0.03 * (1 + zi))
            aa = np.flatnonzero(assoc)
            if len(aa):
                j = aa[np.argmin(gr[aa])]
                q = gids[j]
                o["nearest_massive_group_Rp"][i] = gr[j]
                o["nearest_massive_group_logm"][i] = g["GRP_LOGM"][q]
                o["nearest_massive_group_rich"][i] = g["RICH"][q]
                o["nearest_massive_group_spec_supported"][i] = gspec[q]
            o["high_quality_group_veto_2mpc"][i] = np.any(
                gspec[gids] & (g["RICH"][gids] >= 2) & (gv < 1000) & (gr < 2)
            )
        if i and i % 50000 == 0:
            print(f"Environment {i}/{len(l)}", flush=True)

    pct = conditional_percentile(o["spec_environment_score"], l["LOGMSTAR"], l["Z"])
    o["environment_percentile_mstarz"] = pct
    o["environment_class_20"] = np.where(
        pct < 0.2, b"LOW20", np.where(pct >= 0.8, b"HIGH20", b"MIDDLE60")
    )
    o["environment_class_30"] = np.where(
        pct < 0.3, b"LOW30", np.where(pct >= 0.7, b"HIGH30", b"MIDDLE40")
    )
    hc = (l["f_geom_ap"] > 0.98) & (l["C_spec_ap"] > 0.85)
    ready = (l["f_geom_ap"] > 0.95) & (l["C_spec_ap"] > 0.80)
    o["strict_clean_1mpc"] = hc & (o["N_spec_comp_1mpc"] == 0)
    o["strict_clean_2mpc"] = hc & (o["N_spec_comp_2mpc"] == 0)
    o["environment_sample"] = np.where(ready, o["environment_class_30"], b"INCOMPLETE")
    o["strict_control_status"] = np.where(
        ~hc, b"INCOMPLETE", np.where(o["strict_clean_2mpc"], b"STRICT_CLEAN", b"CONTROL_FAIL")
    )
    path = OUT / "lens_isolation_master.fits"
    fitsio.write(str(path), o, extname="LENS_MASTER", clobber=True)

    s = {
        "n_lens": len(l),
        "output": str(path),
        "primary_definition": "reliable DESI spec-z environment; unknown neighbors do not veto",
        "spec_cylinder": {"dv_kms": 1000, "mass_ratio_min": 0.5, "radii_mpc_h70": [1, 2, 4]},
        "gfinder_role": "continuous environment diagnostic",
        "group_hard_veto": {
            "radius_mpc_h70": 2,
            "dv_kms": 1000,
            "GRP_LOGM_min": 12.5,
            "RICH_min": 2,
            "requires_spec_central": True,
        },
        "environment_matching_bins": {"logmstar_dex": 0.2, "z": 0.025},
        "analysis_completeness": {"f_geom_min": 0.95, "C_spec_min": 0.80},
        "strict_completeness": {"f_geom_min": 0.98, "C_spec_min": 0.85},
    }
    for r in [1, 2, 4]:
        n = o[f"N_spec_comp_{r}mpc"]
        s[f"spec_companion_Rp_lt_{r}mpc"] = {
            "zero": int((n == 0).sum()),
            "nonzero": int((n > 0).sum()),
            "median": float(np.median(n)),
        }
    for name in ["LOW20", "MIDDLE60", "HIGH20"]:
        s["env20_" + name] = int(
            np.count_nonzero(ready & (o["environment_class_20"] == name.encode()))
        )
    for name in ["LOW30", "MIDDLE40", "HIGH30"]:
        s["env30_" + name] = int(
            np.count_nonzero(ready & (o["environment_class_30"] == name.encode()))
        )
    s["high_quality_group_veto_2mpc"] = int(o["high_quality_group_veto_2mpc"].sum())
    s["strict_clean_1mpc"] = int(o["strict_clean_1mpc"].sum())
    s["strict_clean_2mpc"] = int(o["strict_clean_2mpc"].sum())
    (OUT / "isolation_summary.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2), flush=True)

    area = np.pi * (EDGES[1:] ** 2 - EDGES[:-1] ** 2)
    centers = np.sqrt(EDGES[1:] * EDGES[:-1])
    plt.figure(figsize=(7, 5))
    for label, mask0 in [
        ("All analysis-ready", ready),
        ("Low 30%", ready & (pct < 0.3)),
        ("Middle 40%", ready & (pct >= 0.3) & (pct < 0.7)),
        ("High 30%", ready & (pct >= 0.7)),
    ]:
        den = profile[mask0].sum(0) / (mask0.sum() * area)
        plt.plot(centers, den, marker="o", label=f"{label} (N={mask0.sum()})")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Projected separation [Mpc / h70]")
    plt.ylabel("Reliable spec-z BGS neighbors / lens / Mpc²")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT / "projected_neighbor_density.png", dpi=180)


if __name__ == "__main__":
    main()
