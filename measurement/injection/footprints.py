"""Footprints."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import fitsio
import healpy as hp
import numpy as np

from .select import LSS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog-dir", type=Path, required=True)
    args = parser.parse_args()
    destination = args.catalog_dir / "bgs_any_availability.npz"
    if destination.exists():
        raise FileExistsError(destination)
    columns = ["RA", "DEC", "ZWARN", "DELTACHI2", "COADD_FIBERSTATUS", "SPECTYPE", "Z_not4clus"]
    raw = fitsio.read(str(LSS), columns=columns)
    position_ok = (
        np.isfinite(raw["RA"]) & np.isfinite(raw["DEC"]) & (raw["DEC"] >= -90) & (raw["DEC"] <= 90)
    )
    good = (
        (raw["ZWARN"] == 0)
        & (raw["DELTACHI2"] > 40)
        & (raw["COADD_FIBERSTATUS"] == 0)
        & (np.char.strip(raw["SPECTYPE"].astype(str)) == "GALAXY")
        & np.isfinite(raw["Z_not4clus"])
        & (raw["Z_not4clus"] > 0)
        & position_ok
    )
    summary = json.loads((args.catalog_dir / "catalog_summary.json").read_text())
    assert len(raw) == summary["audit"]["n_lss_reachable"]
    assert int(good.sum()) == summary["audit"]["n_reliable_galaxy_spec"]
    pix = hp.ang2pix(256, raw["RA"][position_ok], raw["DEC"][position_ok], lonlat=True)
    reachable = np.bincount(pix, minlength=hp.nside2npix(256))
    observed = np.bincount(pix[good[position_ok]], minlength=len(reachable))
    availability = np.divide(
        observed, reachable, out=np.zeros(len(reachable), float), where=reachable > 0
    )
    assert np.all(np.isfinite(availability) & (availability >= 0) & (availability <= 1))
    np.savez_compressed(destination, nside=256, cspec=availability)
    print(
        json.dumps(
            {
                "status": "complete",
                "path": str(destination),
                "n_lss": len(raw),
                "n_good_spec": int(good.sum()),
                "n_positive_pixels": int((availability > 0).sum()),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
