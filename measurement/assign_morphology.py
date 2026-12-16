"""Attach Legacy Survey Sersic n and construct matched morphology samples."""
import json
from survey_paths import INPUTS, WORK

import fitsio
import healpy as hp
import numpy as np

ROOT = WORK
INPUT = ROOT / "lens_environment_analysis.fits"
OUTPUT = ROOT / "lens_environment_sersic.fits"
TARGET_DIR = INPUTS / "bright_targets"


def rake(groups, variables, nbins, iterations=40, cap=12.0):
    """Match every non-negative group to their pooled marginal distributions."""
    w = np.zeros(len(groups), dtype=float)
    valid = groups >= 0
    w[valid] = 1.0
    ngroup = int(groups[valid].max()) + 1
    for _ in range(iterations):
        for x, nbin in zip(variables, nbins):
            x = np.asarray(x, float)
            q = valid & np.isfinite(x)
            edges = np.unique(np.quantile(x[q], np.linspace(0, 1, nbin + 1)))
            b = np.clip(np.digitize(x, edges[1:-1]), 0, len(edges) - 2)
            target = np.bincount(b[q], minlength=len(edges) - 1).astype(float)
            target /= target.sum()
            for g in range(ngroup):
                sel = (groups == g) & np.isfinite(x)
                cur = np.bincount(b[sel], weights=w[sel], minlength=len(target))
                cur /= cur.sum()
                ratio = np.divide(target, cur, out=np.ones_like(target), where=cur > 0)
                w[sel] *= ratio[b[sel]]
                w[sel] /= np.mean(w[sel])
                w[sel] = np.minimum(w[sel], cap)
    return w


def stats(x, w):
    q = np.isfinite(x) & np.isfinite(w) & (w > 0)
    return {
        "mean": float(np.average(x[q], weights=w[q])),
        "std": float(
            np.sqrt(np.average((x[q] - np.average(x[q], weights=w[q])) ** 2, weights=w[q]))
        ),
    }


def main():
    lens = fitsio.read(str(INPUT))
    pixels = np.unique(hp.ang2pix(8, lens["RA"], lens["DEC"], lonlat=True, nest=True))
    chunks = []
    for pix in pixels:
        path = TARGET_DIR / f"targets-bright-hp-{pix}.fits"
        if path.exists():
            chunks.append(fitsio.read(str(path), columns=["TARGETID", "SERSIC", "SERSIC_IVAR"]))
    target = np.concatenate(chunks)
    order = np.argsort(target["TARGETID"])
    ids = target["TARGETID"][order]
    j = np.searchsorted(ids, lens["TARGETID"])
    found = j < len(ids)
    found[found] &= ids[j[found]] == lens["TARGETID"][found]
    sersic = np.full(len(lens), np.nan, dtype="f4")
    sersic_ivar = np.zeros(len(lens), dtype="f4")
    sersic[found] = target["SERSIC"][order[j[found]]]
    sersic_ivar[found] = target["SERSIC_IVAR"][order[j[found]]]

    ready = np.char.strip(lens["environment_sample"].astype("U16")) != "INCOMPLETE"
    valid = ready & found & np.isfinite(sersic) & (sersic >= 0.5) & (sersic <= 6.0)
    morph = np.full(len(lens), -1, dtype="i1")
    morph[valid & (sersic < 2.5)] = 0
    morph[valid & (sersic >= 2.5)] = 1

    # The primary samples are the 3 x 2 environment-by-morphology split. Within
    # each environment class, match late and early types in Mstar, z, and the
    # continuous E percentile. Colour remains deliberately unmatched.
    envname = np.char.strip(lens["environment_sample"].astype("U16"))
    env_levels = ["LOW30", "MIDDLE40", "HIGH30"]
    envgroup = np.full(len(lens), -1, dtype="i1")
    w_env = np.zeros(len(lens), dtype=float)
    for ienv, ename in enumerate(env_levels):
        envgroup[(morph == 0) & (envname == ename)] = 2 * ienv
        envgroup[(morph == 1) & (envname == ename)] = 2 * ienv + 1
        local = np.full(len(lens), -1, dtype="i1")
        local[envgroup == 2 * ienv] = 0
        local[envgroup == 2 * ienv + 1] = 1
        sub = local >= 0
        ww = rake(
            local,
            [lens["LOGMSTAR"], lens["Z"], lens["environment_percentile_mstarz"]],
            [16, 16, 12],
        )
        w_env[sub] = ww[sub]

    # Stellar-mass-binned morphology comparison. Use pooled terciles so the
    # statistical power is similar in every bin. Within a fixed mass bin only
    # z and E are matched; neither colour nor the residual mass distribution is
    # included in the weights.
    mass_edges = np.quantile(lens["LOGMSTAR"][valid], [0.0, 1 / 3, 2 / 3, 1.0])
    mass_edges[0] = np.nextafter(mass_edges[0], -np.inf)
    mass_edges[-1] = np.nextafter(mass_edges[-1], np.inf)
    mass_bin = np.full(len(lens), -1, dtype="i1")
    mass_bin[valid] = np.clip(np.digitize(lens["LOGMSTAR"][valid], mass_edges[1:-1]), 0, 2)
    w_massbin = np.zeros(len(lens), dtype=float)
    for ibin in range(3):
        for ename in env_levels:
            local = np.full(len(lens), -1, dtype="i1")
            local[(mass_bin == ibin) & (morph == 0) & (envname == ename)] = 0
            local[(mass_bin == ibin) & (morph == 1) & (envname == ename)] = 1
            sub = local >= 0
            ww = rake(local, [lens["Z"], lens["environment_percentile_mstarz"]], [16, 12])
            w_massbin[sub] = ww[sub]

    extra = [
        ("SERSIC_N", "f4"),
        ("SERSIC_N_IVAR", "f4"),
        ("SERSIC_CLASS", "i1"),
        ("W_SERSIC_ENV", "f4"),
        ("SERSIC_MASS_BIN", "i1"),
        ("W_SERSIC_MASSBIN", "f4"),
    ]
    out = np.empty(len(lens), dtype=lens.dtype.descr + extra)
    for name in lens.dtype.names:
        out[name] = lens[name]
    out["SERSIC_N"] = sersic
    out["SERSIC_N_IVAR"] = sersic_ivar
    out["SERSIC_CLASS"] = morph
    out["W_SERSIC_ENV"] = w_env
    out["SERSIC_MASS_BIN"] = mass_bin
    out["W_SERSIC_MASSBIN"] = w_massbin
    fitsio.write(str(OUTPUT), out, extname="LENS_ENV_SERSIC", clobber=True)

    labels = [
        "LATE_LOW30",
        "EARLY_LOW30",
        "LATE_MID40",
        "EARLY_MID40",
        "LATE_HIGH30",
        "EARLY_HIGH30",
    ]
    masks = [envgroup == i for i in range(6)]
    weights = [w_env] * 6
    summary = {
        "catalog": str(OUTPUT),
        "sersic_source": str(TARGET_DIR),
        "definition": {
            "late_type": "0.5 <= SERSIC_N < 2.5",
            "early_type": "2.5 <= SERSIC_N <= 6.0",
        },
        "matching": {
            "late_vs_early_within_each_environment": [
                "LOGMSTAR",
                "Z",
                "environment_percentile_mstarz",
            ],
            "late_vs_early_within_each_environment_and_mass_bin": [
                "Z",
                "environment_percentile_mstarz",
            ],
            "explicitly_not_matched": ["G_MINUS_R"],
        },
        "stellar_mass_bins_log10_msun": mass_edges.tolist(),
        "n_input": len(lens),
        "n_targetid_matched": int(found.sum()),
        "n_valid_analysis": int(valid.sum()),
        "samples": {},
    }
    for label, mask, weight in zip(labels, masks, weights):
        summary["samples"][label] = {
            "n": int(mask.sum()),
            "effective_n": float(weight[mask].sum() ** 2 / np.sum(weight[mask] ** 2)),
            "logmstar": stats(lens["LOGMSTAR"][mask], weight[mask]),
            "z": stats(lens["Z"][mask], weight[mask]),
            "g_minus_r": stats(lens["G_MINUS_R"][mask], weight[mask]),
            "environment_percentile": stats(
                lens["environment_percentile_mstarz"][mask], weight[mask]
            ),
            "sersic_n": stats(sersic[mask], weight[mask]),
        }
    for ibin in range(3):
        for ename, eshort in zip(env_levels, ["LOW30", "MID40", "HIGH30"]):
            for imorph, mlabel in enumerate(["LATE", "EARLY"]):
                label = f"{mlabel}_{eshort}_MASS{ibin+1}"
                mask = (mass_bin == ibin) & (morph == imorph) & (envname == ename)
                weight = w_massbin
                summary["samples"][label] = {
                    "n": int(mask.sum()),
                    "effective_n": float(weight[mask].sum() ** 2 / np.sum(weight[mask] ** 2)),
                    "logmstar": stats(lens["LOGMSTAR"][mask], weight[mask]),
                    "z": stats(lens["Z"][mask], weight[mask]),
                    "g_minus_r_unmatched": stats(lens["G_MINUS_R"][mask], weight[mask]),
                    "environment_percentile": stats(
                        lens["environment_percentile_mstarz"][mask], weight[mask]
                    ),
                    "sersic_n": stats(sersic[mask], weight[mask]),
                }
    (ROOT / "sersic_sample_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
