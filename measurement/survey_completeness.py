"""Build DESI BGS DR1 completeness and DECADE geometry maps, before shear use."""

import json

from survey_paths import INPUTS, WORK

import fitsio
import healpy as hp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT = WORK
LSS = str(INPUTS / "lss/BGS_BRIGHT_full.dat.fits")
DECADE = str(INPUTS / "sources/decade/decade_cat.fits")
DESY3 = str(INPUTS / "sources/desy3/desy3_cat_no_dec_cut.fits")
NSIDE = 256
SIGMA_DEG = 0.15


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bgs = fitsio.read(LSS, columns=["RA", "DEC", "ZWARN", "DELTACHI2", "COADD_FIBERSTATUS"])
    p = hp.ang2pix(NSIDE, bgs["RA"], bgs["DEC"], lonlat=True)
    n_pix = hp.nside2npix(NSIDE)
    denom = np.bincount(p, minlength=n_pix).astype(np.float32)
    good = (bgs["ZWARN"] == 0) & (bgs["DELTACHI2"] > 40) & (bgs["COADD_FIBERSTATUS"] == 0)
    numer = np.bincount(p[good], minlength=n_pix).astype(np.float32)
    del bgs, p
    print("BGS counts done", flush=True)

    # Only the positions are read; no shear or source redshifts enter selection.
    src = fitsio.read(DECADE, columns=["RA", "Dec"])
    p_src = hp.ang2pix(NSIDE, src["RA"], src["Dec"], lonlat=True)
    decade_count = np.bincount(p_src, minlength=n_pix).astype(np.float32)
    del src, p_src
    print("DECADE position counts done", flush=True)
    src = fitsio.read(DESY3, columns=["RA", "Dec"])
    p_src = hp.ang2pix(NSIDE, src["RA"], src["Dec"], lonlat=True)
    desy3_count = np.bincount(p_src, minlength=n_pix).astype(np.float32)
    del src, p_src
    print("DES Y3 position counts done", flush=True)

    # A source-density floor rejects near-empty edge pixels and accidental
    # isolated sources. Exact aperture coverage is evaluated in the next stage.
    decade_positive = decade_count[decade_count > 0]
    desy3_positive = desy3_count[desy3_count > 0]
    decade_floor = max(100.0, float(np.median(decade_positive)) * 0.05)
    desy3_floor = max(100.0, float(np.median(desy3_positive)) * 0.05)
    decade_geom = decade_count >= decade_floor
    desy3_geom = desy3_count >= desy3_floor
    geom = decade_geom | desy3_geom
    sigma = np.deg2rad(SIGMA_DEG)
    sm_num = hp.smoothing(numer, sigma=sigma, verbose=False)
    sm_den = hp.smoothing(denom, sigma=sigma, verbose=False)
    cspec = np.divide(sm_num, sm_den, out=np.full(n_pix, np.nan), where=sm_den > 0.2)
    cspec = np.clip(cspec, 0, 1)
    np.savez_compressed(
        OUT / "completeness_nside256.npz",
        nside=NSIDE,
        bgs_target_count=denom,
        bgs_good_z_count=numer,
        decade_source_count=decade_count,
        desy3_source_count=desy3_count,
        decade_geom=decade_geom,
        desy3_geom=desy3_geom,
        geom=geom,
        cspec=cspec,
    )
    summary = dict(
        nside=NSIDE,
        smoothing_deg=SIGMA_DEG,
        footprint_operation="DECADE union DES Y3; catalogs remain separate",
        decade_catalog_scope="full catalog; DES region retained",
        desy3_catalog="desy3_cat_no_dec_cut.fits",
        exclude_des_region=False,
        decade_source_floor_per_pixel=decade_floor,
        desy3_source_floor_per_pixel=desy3_floor,
        n_decade_pixels=int(decade_geom.sum()),
        n_desy3_pixels=int(desy3_geom.sum()),
        n_overlap_pixels=int((decade_geom & desy3_geom).sum()),
        n_source_pixels=int(geom.sum()),
        n_bgs_parent=int(denom.sum()),
        n_bgs_good_z=int(numer.sum()),
        median_cspec_overlap=float(np.nanmedian(cspec[geom])),
    )
    (OUT / "completeness_summary.json").write_text(json.dumps(summary, indent=2))
    masked = cspec.copy()
    masked[~geom] = hp.UNSEEN
    hp.mollview(
        masked,
        title="BGS DR1 completeness in DECADE union DES Y3 footprint",
        min=0.5,
        max=1.0,
        unit="N good z / N reachable targets",
        cmap="viridis",
    )
    plt.savefig(OUT / "cspec_decade_sky.png", dpi=180, bbox_inches="tight")
    plt.close("all")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
