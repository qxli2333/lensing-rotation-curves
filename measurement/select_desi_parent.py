"""Join reachable DR1 BGS targets to Gfinder and FastSpecFit on a compute node."""

import gc
import json
from survey_paths import INPUTS, WORK

import fitsio
import numpy as np
from desitarget.targets import encode_targetid


OUT = WORK
LSS = str(INPUTS / "lss/BGS_BRIGHT_full.dat.fits")
GFBASE = INPUTS / "gfinder"
FSBASE = INPUTS / "fastspecfit"


def progress(message):
    print(message, flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source_cols = [
        "TARGETID",
        "RA",
        "DEC",
        "Z_not4clus",
        "ZWARN",
        "DELTACHI2",
        "COADD_FIBERSTATUS",
        "NTILE",
        "COMP_TILE",
        "FLUX_G",
        "FLUX_R",
        "FLUX_Z",
        "MW_TRANSMISSION_G",
        "MW_TRANSMISSION_R",
        "MW_TRANSMISSION_Z",
    ]
    bgs = fitsio.read(LSS, columns=source_cols)
    n = len(bgs)
    progress(f"Read {n} BGS reachable targets")
    gal = fitsio.read(
        str(GFBASE / "DESIDR9.y1.v1_galaxy.fits"),
        columns=["IGAL", "RELEASE", "BRICKID", "OBJID", "Z", "ZERR", "ZSRC", "MAG_Z", "KCORR_Z_05"],
    )
    progress(f"Read {len(gal)} Gfinder galaxies")
    gf_tid = encode_targetid(objid=gal["OBJID"], brickid=gal["BRICKID"], release=gal["RELEASE"])
    order = np.argsort(gf_tid)
    sorted_tid = gf_tid[order]
    del gf_tid
    ix = np.searchsorted(sorted_tid, bgs["TARGETID"])
    matched = ix < len(sorted_tid)
    matched[matched] &= sorted_tid[ix[matched]] == bgs["TARGETID"][matched]
    gf_rows = order[ix[matched]]
    del order, sorted_tid, ix
    gc.collect()
    progress(f"Gfinder exact TARGETID matches: {matched.sum()} / {n}")

    # Gfinder GALAXY and GAL2GRP have the same row count but not the same
    # ordering throughout the files. Join on IGAL, never on row number.
    rel = fitsio.read(str(GFBASE / "iDESIDR9.y1.v1_1.fits"), columns=["IGAL", "IGRP", "RANK"])
    if np.all(rel["IGAL"][1:] >= rel["IGAL"][:-1]):
        rel_order = None
        sorted_igal = rel["IGAL"]
    else:
        rel_order = np.argsort(rel["IGAL"])
        sorted_igal = rel["IGAL"][rel_order]
    lens_igal = gal["IGAL"][gf_rows]
    rel_idx = np.searchsorted(sorted_igal, lens_igal)
    rel_match = rel_idx < len(rel)
    rel_match[rel_match] &= sorted_igal[rel_idx[rel_match]] == lens_igal[rel_match]
    if rel_order is not None:
        rel_idx[rel_match] = rel_order[rel_idx[rel_match]]
    bgs_match_rows = np.flatnonzero(matched)
    bgs_rel_rows = bgs_match_rows[rel_match]
    progress(f"Gfinder IGAL relation matches: {rel_match.sum()} / {len(gf_rows)}")

    output_dtype = [
        ("TARGETID", "i8"),
        ("RA", "f8"),
        ("DEC", "f8"),
        ("Z", "f8"),
        ("ZWARN", "i8"),
        ("DELTACHI2", "f4"),
        ("COADD_FIBERSTATUS", "i4"),
        ("NTILE", "i2"),
        ("COMP_TILE", "f4"),
        ("FLUX_G", "f4"),
        ("FLUX_R", "f4"),
        ("FLUX_Z", "f4"),
        ("MW_TRANSMISSION_G", "f4"),
        ("MW_TRANSMISSION_R", "f4"),
        ("MW_TRANSMISSION_Z", "f4"),
        ("IGAL", "i8"),
        ("IGRP", "i8"),
        ("RANK", "i2"),
        ("GF_Z", "f4"),
        ("GF_ZERR", "f4"),
        ("ZSRC", "i2"),
        ("MAG_Z", "f4"),
        ("KCORR_Z_05", "f4"),
        ("GRP_LOGM", "f4"),
        ("RICH", "i4"),
        ("LOGMSTAR", "f4"),
        ("LOGMSTAR_IVAR", "f4"),
    ]
    out = np.empty(n, dtype=output_dtype)
    out["TARGETID"] = bgs["TARGETID"]
    for col in [
        "RA",
        "DEC",
        "ZWARN",
        "DELTACHI2",
        "COADD_FIBERSTATUS",
        "NTILE",
        "COMP_TILE",
        "FLUX_G",
        "FLUX_R",
        "FLUX_Z",
        "MW_TRANSMISSION_G",
        "MW_TRANSMISSION_R",
        "MW_TRANSMISSION_Z",
    ]:
        out[col] = bgs[col]
    out["Z"] = bgs["Z_not4clus"]
    del bgs
    for col in ["IGAL", "IGRP"]:
        out[col] = -1
    out["RANK"] = -1
    out["ZSRC"] = -1
    out["RICH"] = -1
    for col in ["GF_Z", "GF_ZERR", "MAG_Z", "KCORR_Z_05", "GRP_LOGM", "LOGMSTAR", "LOGMSTAR_IVAR"]:
        out[col] = np.nan

    for dest, source in [
        ("IGAL", gal["IGAL"]),
        ("GF_Z", gal["Z"]),
        ("GF_ZERR", gal["ZERR"]),
        ("ZSRC", gal["ZSRC"]),
        ("MAG_Z", gal["MAG_Z"]),
        ("KCORR_Z_05", gal["KCORR_Z_05"]),
    ]:
        out[dest][matched] = source[gf_rows]
    out["IGRP"][bgs_rel_rows] = rel["IGRP"][rel_idx[rel_match]]
    out["RANK"][bgs_rel_rows] = rel["RANK"][rel_idx[rel_match]]
    del gal, rel, gf_rows, rel_idx, rel_order, sorted_igal, lens_igal
    gc.collect()

    grp = fitsio.read(str(GFBASE / "DESIDR9.y1.v1_group.fits"), columns=["IGRP", "GRP_LOGM", "RICH"])
    group_idx = out["IGRP"][bgs_rel_rows] - 1
    if not np.array_equal(grp["IGRP"][group_idx], out["IGRP"][bgs_rel_rows]):
        raise RuntimeError("Gfinder IGRP is not one-based group row number")
    out["GRP_LOGM"][bgs_rel_rows] = grp["GRP_LOGM"][group_idx]
    out["RICH"][bgs_rel_rows] = grp["RICH"][group_idx]
    del grp, group_idx
    gc.collect()
    progress("Group properties joined")

    # Fastspecfit has masses only for observed galaxies; missing values stay NaN.
    bgs_order = np.argsort(out["TARGETID"])
    sorted_bgs_id = out["TARGETID"][bgs_order]
    for file in sorted(FSBASE.glob("fastspec-iron-main-bright-nside1-hp*.fits")):
        m = fitsio.read(
            str(file), ext="SPECPHOT", columns=["TARGETID", "LOGMSTAR", "LOGMSTAR_IVAR"]
        )
        i = np.searchsorted(sorted_bgs_id, m["TARGETID"])
        good = i < n
        good[good] &= sorted_bgs_id[i[good]] == m["TARGETID"][good]
        good &= (
            np.isfinite(m["LOGMSTAR"])
            & (m["LOGMSTAR"] > 0)
            & np.isfinite(m["LOGMSTAR_IVAR"])
            & (m["LOGMSTAR_IVAR"] > 0)
        )
        target_rows = bgs_order[i[good]]
        # If multiple solutions exist, retain the one with higher mass IVAR.
        better = m["LOGMSTAR_IVAR"][good] > out["LOGMSTAR_IVAR"][target_rows]
        better |= ~np.isfinite(out["LOGMSTAR_IVAR"][target_rows])
        out["LOGMSTAR"][target_rows[better]] = m["LOGMSTAR"][good][better]
        out["LOGMSTAR_IVAR"][target_rows[better]] = m["LOGMSTAR_IVAR"][good][better]
        progress(f"{file.name}: {good.sum()} BGS matches")
        del m
    del bgs_order, sorted_bgs_id
    gc.collect()

    path = OUT / "bgs_parent_gfinder_fastspecfit.fits"
    fitsio.write(str(path), out, extname="BGS_PARENT", clobber=True)
    summary = {
        "n_bgs_parent": n,
        "n_gfinder_match": int(matched.sum()),
        "n_gfinder_relation_match": int(rel_match.sum()),
        "n_gfinder_central": int((out["RANK"] == 0).sum()),
        "n_good_z_0p1_0p4": int(
            (
                (out["ZWARN"] == 0)
                & (out["DELTACHI2"] > 40)
                & (out["COADD_FIBERSTATUS"] == 0)
                & (out["Z"] > 0.1)
                & (out["Z"] < 0.4)
            ).sum()
        ),
        "n_valid_fastspec_mass": int(
            (
                np.isfinite(out["LOGMSTAR"]) & (out["LOGMSTAR"] > 0) & (out["LOGMSTAR_IVAR"] > 0)
            ).sum()
        ),
        "output": str(path),
    }
    (OUT / "parent_join_summary.json").write_text(json.dumps(summary, indent=2))
    progress(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
