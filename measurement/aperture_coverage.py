"""Evaluate 4/5 Mpc aperture geometry and spectroscopic completeness."""

import json

from survey_paths import WORK

from astropy.cosmology import FlatLambdaCDM
import fitsio
import healpy as hp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT = WORK
PARENT = OUT / "bgs_parent_gfinder_fastspecfit.fits"
MAP = OUT / "completeness_nside256.npz"
COSMO = FlatLambdaCDM(H0=70, Om0=0.3)


def main():
    maps = np.load(MAP)
    nside = int(maps["nside"])
    target_count = maps["bgs_target_count"]
    good_count = maps["bgs_good_z_count"]
    overlap = maps["geom"] & (target_count > 0)
    parent = fitsio.read(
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
            "ZSRC",
            "GRP_LOGM",
            "RICH",
            "NTILE",
        ],
    )
    good = (
        (parent["ZWARN"] == 0)
        & (parent["DELTACHI2"] > 40)
        & (parent["COADD_FIBERSTATUS"] == 0)
        & (parent["Z"] > 0.1)
        & (parent["Z"] < 0.4)
        & (parent["RANK"] == 0)
        & (parent["ZSRC"] > 0)
        & np.isfinite(parent["LOGMSTAR"])
        & (parent["LOGMSTAR"] > 0)
        & (parent["LOGMSTAR_IVAR"] > 0)
    )
    local_pixel = hp.ang2pix(nside, parent["RA"], parent["DEC"], lonlat=True)
    good &= overlap[local_pixel]
    lens = parent[good]
    del parent, local_pixel
    print(f"Candidate centrals in DECADE/BGS overlap: {len(lens)}", flush=True)
    da = COSMO.angular_diameter_distance(lens["Z"]).value
    vec = hp.ang2vec(lens["RA"], lens["DEC"], lonlat=True)
    fgeom4 = np.empty(len(lens), dtype="f4")
    cspec4 = np.empty(len(lens), dtype="f4")
    fgeom5 = np.empty(len(lens), dtype="f4")
    cspec5 = np.empty(len(lens), dtype="f4")
    for i in range(len(lens)):
        for radius, fg, cs in [(4, fgeom4, cspec4), (5, fgeom5, cspec5)]:
            pix = hp.query_disc(nside, vec[i], radius / da[i], inclusive=False)
            fg[i] = overlap[pix].mean() if len(pix) else 0
            den = target_count[pix].sum()
            cs[i] = good_count[pix].sum() / den if den > 0 else np.nan
        if i % 50000 == 0 and i:
            print(f"Apertures: {i}/{len(lens)}", flush=True)
    dtype = lens.dtype.descr + [
        ("f_geom_ap", "f4"),
        ("C_spec_ap", "f4"),
        ("f_geom_5mpc", "f4"),
        ("C_spec_5mpc", "f4"),
    ]
    output = np.empty(len(lens), dtype=dtype)
    for name in lens.dtype.names:
        output[name] = lens[name]
    output["f_geom_ap"] = fgeom4
    output["C_spec_ap"] = cspec4
    output["f_geom_5mpc"] = fgeom5
    output["C_spec_5mpc"] = cspec5
    path = OUT / "lens_aperture_catalog.fits"
    fitsio.write(str(path), output, extname="LENS_APERTURE", clobber=True)

    thresholds = np.linspace(0.5, 0.99, 50)
    cuts = [(0.90, "loose"), (0.95, "fiducial"), (0.98, "strict")]
    cspec_planned = dict(loose=0.70, fiducial=0.80, strict=0.85)
    results = {}
    plt.figure(figsize=(7, 4.5))
    for f_min, label in cuts:
        geom_ok = fgeom4 > f_min if label != "strict" else fgeom5 > f_min
        c = cspec4 if label != "strict" else cspec5
        counts = np.array([np.count_nonzero(geom_ok & (c > t)) for t in thresholds])
        results[label] = {
            "f_geom_min": f_min,
            "C_spec_min": cspec_planned[label],
            "n_at_planned_cspec": int(np.count_nonzero(geom_ok & (c > cspec_planned[label]))),
        }
        plt.plot(thresholds, counts, label=f"f_geom > {f_min:.2f}")
    plt.yscale("log")
    plt.xlabel("Minimum aperture spectroscopic completeness")
    plt.ylabel("Number of BGS–Gfinder centrals")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "lens_count_vs_completeness.png", dpi=180)
    plt.close()
    summary = {
        "n_candidate_centrals_overlap": len(lens),
        "n_lens_f_geom_gt_0p95": int(np.count_nonzero(fgeom4 > 0.95)),
        "median_cspec4": float(np.nanmedian(cspec4)),
        "planned_cuts": results,
        "output": str(path),
    }
    (OUT / "aperture_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
