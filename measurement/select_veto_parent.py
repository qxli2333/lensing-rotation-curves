"""Production catalog builder for the redesigned clean (isolated-lens) v2 sample."""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from survey_paths import INPUTS, WORK

import fitsio
import healpy as hp
import numpy as np
from astropy.cosmology import FlatLambdaCDM
from desitarget.targets import encode_targetid
from scipy.spatial import cKDTree
from scipy.special import ndtr

ROOT = WORK
OUT = ROOT / "clean_v2_feasibility"
GF = INPUTS / "gfinder"
BGS_ANY = str(INPUTS / "lss/BGS_ANY_full.dat.fits")
FOOTPRINT = ROOT / "completeness_nside256.npz"
RANDOM_DIR = INPUTS / "legacy_randoms"
RANDOM_FILES = [RANDOM_DIR / f"randoms-1-{i}.fits" for i in range(10)]
RANDOM_DENSITY_PER_FILE = 2500.0
TOTAL_RANDOM_DENSITY = len(RANDOM_FILES) * RANDOM_DENSITY_PER_FILE  # 25,000 / deg2

COSMO = FlatLambdaCDM(H0=70.0, Om0=0.3)
C_KMS = 299792.458
DMAG = 2.5 * np.log10(2.0)  # 0.75257... mag: luminosity ratio 0.5
RISO = (1.0, 2.0)  # physical Mpc/h70
ZMIN, ZMAX = 0.02, 0.50
SEP_EXCLUDE_ARCSEC = 3.0  # self-duplicates / deblending fragments
SIGMA_FLOOR = 0.01  # floor on photo-z errors
RELIABLE_ZERR = 0.03  # "reliable" photo-z subset
MAG_SLICES = np.array([-np.inf, 15, 16, 17, 18, 19, 20, 21.5])
PHOTOZ_BINS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0])
T0 = time.time()


def _read_random_file(rpath_str: str):
    rf = fitsio.read(rpath_str, columns=["RA", "DEC", "NOBS_G", "NOBS_R", "NOBS_Z", "MASKBITS"])
    in_surv = (rf["NOBS_G"] >= 1) & (rf["NOBS_R"] >= 1) & (rf["NOBS_Z"] >= 1)
    unm = (rf["MASKBITS"] & (1 | 32 | 128)) == 0
    return (
        rf["RA"][in_surv].astype(np.float32),
        rf["DEC"][in_surv].astype(np.float32),
        unm[in_surv],
    )


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def xyz(ra, dec):
    ra, dec = np.deg2rad(ra), np.deg2rad(dec)
    return np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log("Starting clean v2 full-footprint catalog production (updated f_img and photo-z bins)")

    # ---- 1. Gfinder galaxies ----------------------------------------------------
    log("Loading Gfinder galaxies...")
    gcols = ["IGAL", "RA", "DEC", "Z", "ZERR", "ZSRC", "MAG_Z", "RELEASE", "BRICKID", "OBJID"]
    gal = fitsio.read(str(GF / "DESIDR9.y1.v1_galaxy.fits"), columns=gcols)
    log(f"Gfinder galaxies loaded: {len(gal):,}")

    gtid = encode_targetid(objid=gal["OBJID"], brickid=gal["BRICKID"], release=gal["RELEASE"])
    gorder = np.argsort(gtid)
    gtid_sorted = gtid[gorder]
    del gtid
    log("Encoded and sorted Gfinder TARGETID")

    # ---- 2. BGS_ANY reachable targets --------------------------------------------
    log("Loading BGS_ANY reachable targets...")
    bcols = [
        "TARGETID",
        "RA",
        "DEC",
        "Z_not4clus",
        "ZWARN",
        "DELTACHI2",
        "COADD_FIBERSTATUS",
        "BGS_TARGET",
        "NTILE",
        "SHAPE_R",
    ]
    bgs = fitsio.read(BGS_ANY, columns=bcols)
    log(f"BGS_ANY targets loaded: {len(bgs):,}")

    ix = np.searchsorted(gtid_sorted, bgs["TARGETID"])
    ix = np.minimum(ix, len(gtid_sorted) - 1)
    matched = gtid_sorted[ix] == bgs["TARGETID"]
    grow = np.full(len(bgs), -1, np.int64)
    grow[matched] = gorder[ix[matched]]
    del gorder, gtid_sorted, ix
    log(f"BGS_ANY matched to Gfinder: {matched.sum():,}")

    # ---- 3. Gfinder central designation (RANK) -----------------------------------
    log("Loading Gfinder RANK...")
    rel = fitsio.read(str(GF / "iDESIDR9.y1.v1_1.fits"), columns=["IGAL", "RANK"])
    rorder = np.argsort(rel["IGAL"])
    rigal = rel["IGAL"][rorder]
    rank = np.full(len(bgs), -1, np.int32)
    gi = gal["IGAL"][grow[matched]]
    j = np.minimum(np.searchsorted(rigal, gi), len(rigal) - 1)
    ok = rigal[j] == gi
    tmp = np.full(matched.sum(), -1, np.int32)
    tmp[ok] = rel["RANK"][rorder[j[ok]]]
    rank[matched] = tmp
    del rel, rorder, rigal
    log("Joined RANK")

    # ---- 4. Candidate definitions and neighbour setup -----------------------------
    desi_good = (
        (bgs["ZWARN"] == 0)
        & (bgs["DELTACHI2"] > 40)
        & (bgs["COADD_FIBERSTATUS"] == 0)
        & (bgs["Z_not4clus"] > 0)
    )
    g_zsrc = np.full(len(bgs), -1, np.int32)
    g_z = np.full(len(bgs), np.nan)
    g_mag = np.full(len(bgs), np.nan)
    g_zsrc[matched] = gal["ZSRC"][grow[matched]]
    g_z[matched] = gal["Z"][grow[matched]]
    g_mag[matched] = gal["MAG_Z"][grow[matched]]

    zl = np.where(desi_good, bgs["Z_not4clus"], np.where(g_zsrc > 0, g_z, np.nan))
    spec_source_is_desi = desi_good
    spec_source_is_gf_other = (~desi_good) & (g_zsrc > 0)
    bright = (bgs["BGS_TARGET"] & 2) != 0

    fp = np.load(FOOTPRINT)
    in_fp = fp["geom"][hp.ang2pix(int(fp["nside"]), bgs["RA"], bgs["DEC"], lonlat=True)]
    cand = (
        matched
        & np.isfinite(zl)
        & (zl >= ZMIN)
        & (zl <= ZMAX)
        & (rank == 0)
        & np.isfinite(g_mag)
        & in_fp
        & bright
    )
    log(f"Bright lens candidates in footprint (0.02<=z<=0.50): {cand.sum():,}")
    log(f"  Bright candidates z>=0.05: {(cand & bright & (zl >= 0.05)).sum():,}")
    log(
        f'  Bright candidates z>=0.05, NTILE>=3: {(cand & bright & (zl >= 0.05) & (bgs["NTILE"] >= 3)).sum():,}'
    )

    # Neighbour redshifts and flags
    nb_z = gal["Z"].astype(np.float64)
    nb_spec = gal["ZSRC"] > 0
    over = matched & desi_good
    nb_z[grow[over]] = bgs["Z_not4clus"][over]
    nb_spec[grow[over]] = True

    # Identify neighbor class for diagnostics: Bright vs Faint vs ZSRC=1
    gal_bright = np.zeros(len(gal), bool)
    gal_bright[grow[matched]] = bright[matched]
    gal_faint = np.zeros(len(gal), bool)
    gal_faint[grow[matched]] = ~bright[matched]
    gal_zsrc1 = gal["ZSRC"] == 1

    # ---- 5. Load LS DR9 randoms in parallel -------------------------------------
    log(
        f"Loading {len(RANDOM_FILES)} LS DR9 random files in parallel (density={TOTAL_RANDOM_DENSITY}/deg2)..."
    )
    with ProcessPoolExecutor(max_workers=min(10, len(RANDOM_FILES))) as executor:
        results = list(executor.map(_read_random_file, [str(p) for p in RANDOM_FILES]))
    r_ra = np.concatenate([res[0] for res in results])
    r_dec = np.concatenate([res[1] for res in results])
    r_unm = np.concatenate([res[2] for res in results])
    del results
    log(
        f"Total in-survey randoms loaded: {len(r_ra):,}, unmasked: {r_unm.sum():,} ({r_unm.mean():.4f})"
    )
    r_pix8 = hp.ang2pix(8, r_ra.astype(float), r_dec.astype(float), lonlat=True)
    r_xyz = xyz(r_ra.astype(float), r_dec.astype(float)).astype(np.float32)
    del r_ra, r_dec

    # BGS targets xyz for 4 Mpc aperture completeness
    bgs_pix8 = hp.ang2pix(8, bgs["RA"], bgs["DEC"], lonlat=True)
    bgs_xyz = xyz(bgs["RA"], bgs["DEC"]).astype(np.float32)
    bgs_good_mask = desi_good

    # ---- 6. Pixel-by-pixel processing --------------------------------------------
    p8 = hp.ang2pix(8, bgs["RA"], bgs["DEC"], lonlat=True)
    cand_indices = np.flatnonzero(cand)
    unique_cells = np.unique(p8[cand_indices])
    log(f"Processing {len(cand_indices):,} candidates across {len(unique_cells)} nside=8 cells...")

    gpix8 = hp.ang2pix(8, gal["RA"], gal["DEC"], lonlat=True)
    gmag = gal["MAG_Z"]
    g_igal = gal["IGAL"]
    g_zerr = gal["ZERR"]

    # Pre-allocate output arrays (one entry per candidate)
    n_cands = len(cand_indices)
    out_targetid = bgs["TARGETID"][cand_indices]
    out_ra = bgs["RA"][cand_indices].astype(np.float64)
    out_dec = bgs["DEC"][cand_indices].astype(np.float64)
    out_z = zl[cand_indices].astype(np.float64)
    out_mag_z = g_mag[cand_indices].astype(np.float32)
    out_ntile = bgs["NTILE"][cand_indices].astype(np.int16)
    out_bright = bright[cand_indices].astype(bool)
    out_spec_desi = spec_source_is_desi[cand_indices].astype(bool)
    out_spec_gf_other = spec_source_is_gf_other[cand_indices].astype(bool)
    out_shape_r = bgs["SHAPE_R"][cand_indices].astype(np.float32)

    # Metrics for 1 Mpc and 2 Mpc
    metrics = {}
    for R in RISO:
        tag = f"{int(R)}mpc"
        metrics[f"f_img_{tag}"] = np.zeros(n_cands, dtype=np.float32)
        metrics[f"f_bound_{tag}"] = np.zeros(n_cands, dtype=np.float32)
        metrics[f"n_pot_{tag}"] = np.zeros(n_cands, dtype=np.int32)
        metrics[f"n_spec_{tag}"] = np.zeros(n_cands, dtype=np.int32)
        metrics[f"n_spec_veto_{tag}"] = np.zeros(n_cands, dtype=np.int32)
        metrics[f"n_spec_veto_bright_{tag}"] = np.zeros(n_cands, dtype=np.int32)
        metrics[f"n_spec_veto_faint_{tag}"] = np.zeros(n_cands, dtype=np.int32)
        metrics[f"n_spec_veto_zsrc1_{tag}"] = np.zeros(n_cands, dtype=np.int32)
        metrics[f"min_sep_spec_veto_{tag}"] = np.full(n_cands, np.nan, dtype=np.float32)
        metrics[f"dv_nearest_spec_veto_{tag}"] = np.full(n_cands, np.nan, dtype=np.float32)
        metrics[f"dmag_nearest_spec_veto_{tag}"] = np.full(n_cands, np.nan, dtype=np.float32)
        metrics[f"n_phot_{tag}"] = np.zeros(n_cands, dtype=np.int32)
        for b_idx in range(len(PHOTOZ_BINS) - 1):
            metrics[f"n_phot_bin{b_idx}_{tag}"] = np.zeros(n_cands, dtype=np.int16)
        metrics[f"n_phot_veto2_{tag}"] = np.zeros(n_cands, dtype=np.int32)
        metrics[f"n_phot_veto3_{tag}"] = np.zeros(n_cands, dtype=np.int32)
        metrics[f"n_phot_rel_veto2_{tag}"] = np.zeros(n_cands, dtype=np.int32)
        metrics[f"sum_p_{tag}"] = np.zeros(n_cands, dtype=np.float32)
        metrics[f"log_pclean_{tag}"] = np.zeros(n_cands, dtype=np.float32)
        metrics[f"min_sep_phot_veto2_{tag}"] = np.full(n_cands, np.nan, dtype=np.float32)
        metrics[f"n_excluded_lt3arcsec_{tag}"] = np.zeros(n_cands, dtype=np.int32)
        metrics[f"n_within_2shape_r_{tag}"] = np.zeros(n_cands, dtype=np.int32)

    out_cspec_bf_4mpc = np.zeros(n_cands, dtype=np.float32)

    # Process each cell
    cand_p8 = p8[cand_indices]
    for cell_idx, c in enumerate(unique_cells):
        c_mask = cand_p8 == c
        c_cand_local_idx = np.flatnonzero(c_mask)
        c_cand_global_idx = cand_indices[c_cand_local_idx]
        n_cell_lenses = len(c_cand_local_idx)
        if n_cell_lenses == 0:
            continue

        region = np.r_[c, hp.get_all_neighbours(8, c)]
        region = region[region >= 0]

        # 1. Galaxies in region
        gsel = np.flatnonzero(np.isin(gpix8, region) & np.isfinite(gmag))
        gxyz = xyz(gal["RA"][gsel], gal["DEC"][gsel])
        g_trees = []
        for lo, hi in zip(MAG_SLICES[:-1], MAG_SLICES[1:]):
            k = np.flatnonzero((gmag[gsel] >= lo) & (gmag[gsel] < hi))
            g_trees.append((lo, gsel[k], cKDTree(gxyz[k]) if len(k) else None))

        # 2. Randoms in region for f_img and f_bound
        rsel = np.flatnonzero(np.isin(r_pix8, region))
        rtree_tot = cKDTree(r_xyz[rsel]) if len(rsel) else None
        unm_sel = rsel[r_unm[rsel]]
        rtree_unm = cKDTree(r_xyz[unm_sel]) if len(unm_sel) else None

        # 3. BGS targets in region for 4 Mpc completeness
        bsel = np.flatnonzero(np.isin(bgs_pix8, region))
        btree_all = cKDTree(bgs_xyz[bsel]) if len(bsel) else None
        b_good_sel = bsel[bgs_good_mask[bsel]]
        btree_good = cKDTree(bgs_xyz[b_good_sel]) if len(b_good_sel) else None

        # Lenses in cell
        l_zl = zl[c_cand_global_idx]
        l_da = COSMO.angular_diameter_distance(l_zl).value
        l_xyz = xyz(bgs["RA"][c_cand_global_idx], bgs["DEC"][c_cand_global_idx])
        l_mthr = g_mag[c_cand_global_idx] + DMAG
        l_own = g_igal[grow[c_cand_global_idx]]
        l_shaper = bgs["SHAPE_R"][c_cand_global_idx]

        # 4 Mpc B+F completeness
        theta_4mpc = 4.0 / l_da
        chord_4mpc = 2 * np.sin(theta_4mpc / 2)
        if btree_all is not None:
            n_bf_tot = btree_all.query_ball_point(l_xyz, chord_4mpc, return_length=True, workers=-1)
            n_bf_good = (
                btree_good.query_ball_point(l_xyz, chord_4mpc, return_length=True, workers=-1)
                if btree_good is not None
                else np.zeros(n_cell_lenses, int)
            )
            out_cspec_bf_4mpc[c_cand_local_idx] = np.divide(
                n_bf_good,
                n_bf_tot,
                out=np.zeros(n_cell_lenses, dtype=np.float32),
                where=n_bf_tot > 0,
            )

        # Loop over radii (1 and 2 Mpc)
        for R in RISO:
            tag = f"{int(R)}mpc"
            theta = R / l_da
            chord = 2 * np.sin(theta / 2)

            # Imaging completeness f_img = N_unm / N_tot and boundary check f_bound = N_tot / N_exp
            area_deg2 = 2 * np.pi * (1 - np.cos(theta)) * (180.0 / np.pi) ** 2
            expected_randoms = TOTAL_RANDOM_DENSITY * area_deg2
            if rtree_tot is not None and rtree_unm is not None:
                n_tot_r = rtree_tot.query_ball_point(l_xyz, chord, return_length=True, workers=-1)
                n_unm_r = rtree_unm.query_ball_point(l_xyz, chord, return_length=True, workers=-1)
                metrics[f"f_img_{tag}"][c_cand_local_idx] = np.where(
                    n_tot_r > 0, n_unm_r / n_tot_r, 0.0
                ).astype(np.float32)
                metrics[f"f_bound_{tag}"][c_cand_local_idx] = np.minimum(
                    n_tot_r / expected_randoms, 1.0
                ).astype(np.float32)

            # Query galaxy trees
            nb = [[] for _ in range(n_cell_lenses)]
            for lo, idx, tree in g_trees:
                if tree is None:
                    continue
                q = np.flatnonzero(l_mthr > lo)
                if not len(q):
                    continue
                res = tree.query_ball_point(l_xyz[q], chord[q], workers=-1, return_sorted=False)
                for a_pos, hits in zip(q, res):
                    if hits:
                        nb[a_pos].append(idx[np.asarray(hits)])

            # Evaluate each lens
            for a in range(n_cell_lenses):
                loc_idx = c_cand_local_idx[a]
                if nb[a]:
                    n = np.concatenate(nb[a])
                    n = n[(gmag[n] < l_mthr[a]) & (g_igal[n] != l_own[a])]
                else:
                    n = np.empty(0, np.int64)

                if len(n) == 0:
                    continue

                sep_deg = 2 * np.arcsin(
                    np.clip(
                        np.linalg.norm(xyz(gal["RA"][n], gal["DEC"][n]) - l_xyz[a], axis=1) / 2,
                        0,
                        1,
                    )
                )
                sep_arcsec = np.rad2deg(sep_deg) * 3600.0
                frag = sep_arcsec < SEP_EXCLUDE_ARCSEC
                metrics[f"n_excluded_lt3arcsec_{tag}"][loc_idx] = int(frag.sum())

                # Potential companion within 2 * SHAPE_R
                rkpc = sep_deg * l_da[a] * 1000.0
                r_2shape = (
                    2 * max(float(l_shaper[a]), 0.0) * (np.pi / 180.0 / 3600.0) * l_da[a] * 1000.0
                )
                metrics[f"n_within_2shape_r_{tag}"][loc_idx] = int((rkpc < r_2shape).sum())

                # Keep companions outside fragmentation radius
                n, sep_arcsec = n[~frag], sep_arcsec[~frag]
                metrics[f"n_pot_{tag}"][loc_idx] = len(n)
                if len(n) == 0:
                    continue

                z0 = l_zl[a]
                zn = nb_z[n]
                ze = g_zerr[n]
                spec = nb_spec[n]
                dv = C_KMS * np.abs(zn - z0) / (1.0 + z0)
                spec_veto = spec & (dv < 1000.0)

                metrics[f"n_spec_{tag}"][loc_idx] = int(spec.sum())
                metrics[f"n_spec_veto_{tag}"][loc_idx] = int(spec_veto.sum())

                if spec_veto.any():
                    metrics[f"n_spec_veto_bright_{tag}"][loc_idx] = int(
                        (spec_veto & gal_bright[n]).sum()
                    )
                    metrics[f"n_spec_veto_faint_{tag}"][loc_idx] = int(
                        (spec_veto & gal_faint[n]).sum()
                    )
                    metrics[f"n_spec_veto_zsrc1_{tag}"][loc_idx] = int(
                        (spec_veto & gal_zsrc1[n]).sum()
                    )

                    nearest_idx = np.argmin(np.where(spec_veto, sep_arcsec, np.inf))
                    metrics[f"min_sep_spec_veto_{tag}"][loc_idx] = float(sep_arcsec[nearest_idx])
                    metrics[f"dv_nearest_spec_veto_{tag}"][loc_idx] = float(dv[nearest_idx])
                    metrics[f"dmag_nearest_spec_veto_{tag}"][loc_idx] = float(
                        gmag[n[nearest_idx]] - out_mag_z[loc_idx]
                    )

                ph = ~spec
                sig = np.maximum(np.nan_to_num(ze, nan=1.0), SIGMA_FLOOR)
                dz = np.abs(zn - z0)
                dsig = dz / sig
                v2 = ph & (dz < 2.0 * sig)
                v3 = ph & (dz < 3.0 * sig)
                rel2 = v2 & (ze <= RELIABLE_ZERR)

                metrics[f"n_phot_{tag}"][loc_idx] = int(ph.sum())
                metrics[f"n_phot_veto2_{tag}"][loc_idx] = int(v2.sum())
                metrics[f"n_phot_veto3_{tag}"][loc_idx] = int(v3.sum())
                metrics[f"n_phot_rel_veto2_{tag}"][loc_idx] = int(rel2.sum())

                # Photo-z neighbor counts in 8 delta_z / sigma bins
                for b_idx in range(len(PHOTOZ_BINS) - 1):
                    b_lo = PHOTOZ_BINS[b_idx]
                    b_hi = PHOTOZ_BINS[b_idx + 1]
                    in_b = ph & (dsig >= b_lo) & (dsig < b_hi)
                    metrics[f"n_phot_bin{b_idx}_{tag}"][loc_idx] = int(in_b.sum())

                if v2.any():
                    metrics[f"min_sep_phot_veto2_{tag}"][loc_idx] = float(sep_arcsec[v2].min())

                half = 1000.0 / C_KMS * (1.0 + z0)
                p = np.where(ph, ndtr((z0 + half - zn) / sig) - ndtr((z0 - half - zn) / sig), 0.0)
                metrics[f"sum_p_{tag}"][loc_idx] = float(p.sum())
                metrics[f"log_pclean_{tag}"][loc_idx] = float(
                    np.sum(np.log1p(-np.minimum(p, 1.0 - 1e-12)))
                )

        if (cell_idx + 1) % 15 == 0 or cell_idx == len(unique_cells) - 1:
            log(
                f"  Cell {cell_idx + 1}/{len(unique_cells)} (cell {c}): completed ({n_cell_lenses} lenses)"
            )

    # ---- 7. Compile and save Master Catalog ---------------------------------------
    log("Assembling final Master Catalog...")
    dtype = [
        ("TARGETID", "i8"),
        ("RA", "f8"),
        ("DEC", "f8"),
        ("Z", "f8"),
        ("MAG_Z", "f4"),
        ("NTILE", "i2"),
        ("BRIGHT", "?"),
        ("SPEC_DESI", "?"),
        ("SPEC_GF_OTHER", "?"),
        ("SHAPE_R", "f4"),
        ("cspec_bf_4mpc", "f4"),
    ]
    for R in RISO:
        tag = f"{int(R)}mpc"
        dtype.extend(
            [
                (f"f_img_{tag}", "f4"),
                (f"f_bound_{tag}", "f4"),
                (f"n_pot_{tag}", "i4"),
                (f"n_spec_{tag}", "i4"),
                (f"n_spec_veto_{tag}", "i4"),
                (f"n_spec_veto_bright_{tag}", "i4"),
                (f"n_spec_veto_faint_{tag}", "i4"),
                (f"n_spec_veto_zsrc1_{tag}", "i4"),
                (f"min_sep_spec_veto_{tag}", "f4"),
                (f"dv_nearest_spec_veto_{tag}", "f4"),
                (f"dmag_nearest_spec_veto_{tag}", "f4"),
                (f"n_phot_{tag}", "i4"),
            ]
        )
        for b_idx in range(len(PHOTOZ_BINS) - 1):
            dtype.append((f"n_phot_bin{b_idx}_{tag}", "i2"))
        dtype.extend(
            [
                (f"n_phot_veto2_{tag}", "i4"),
                (f"n_phot_veto3_{tag}", "i4"),
                (f"n_phot_rel_veto2_{tag}", "i4"),
                (f"sum_p_{tag}", "f4"),
                (f"log_pclean_{tag}", "f4"),
                (f"min_sep_phot_veto2_{tag}", "f4"),
                (f"n_excluded_lt3arcsec_{tag}", "i4"),
                (f"n_within_2shape_r_{tag}", "i4"),
                (f"clean_v2_a_{tag}", "?"),
                (f"clean_v2_b_{tag}", "?"),
                (f"clean_v2_c_{tag}", "?"),
                (f"clean_v2_a_nozsrc1_{tag}", "?"),
            ]
        )

    master_tab = np.zeros(n_cands, dtype=dtype)
    master_tab["TARGETID"] = out_targetid
    master_tab["RA"] = out_ra
    master_tab["DEC"] = out_dec
    master_tab["Z"] = out_z
    master_tab["MAG_Z"] = out_mag_z
    master_tab["NTILE"] = out_ntile
    master_tab["BRIGHT"] = out_bright
    master_tab["SPEC_DESI"] = out_spec_desi
    master_tab["SPEC_GF_OTHER"] = out_spec_gf_other
    master_tab["SHAPE_R"] = out_shape_r
    master_tab["cspec_bf_4mpc"] = out_cspec_bf_4mpc

    for R in RISO:
        tag = f"{int(R)}mpc"
        for k in [
            "f_img",
            "f_bound",
            "n_pot",
            "n_spec",
            "n_spec_veto",
            "n_spec_veto_bright",
            "n_spec_veto_faint",
            "n_spec_veto_zsrc1",
            "min_sep_spec_veto",
            "dv_nearest_spec_veto",
            "dmag_nearest_spec_veto",
            "n_phot",
            "n_phot_veto2",
            "n_phot_veto3",
            "n_phot_rel_veto2",
            "sum_p",
            "log_pclean",
            "min_sep_phot_veto2",
            "n_excluded_lt3arcsec",
            "n_within_2shape_r",
        ]:
            master_tab[f"{k}_{tag}"] = metrics[f"{k}_{tag}"]

        for b_idx in range(len(PHOTOZ_BINS) - 1):
            master_tab[f"n_phot_bin{b_idx}_{tag}"] = metrics[f"n_phot_bin{b_idx}_{tag}"]

        # Baseline flags:
        # A: Bright, NTILE>=3, z>=0.05, f_img>=0.95, f_bound>=0.85, n_spec_veto == 0
        base_cut = (
            out_bright
            & (out_ntile >= 3)
            & (out_z >= 0.05)
            & (metrics[f"f_img_{tag}"] >= 0.95)
            & (metrics[f"f_bound_{tag}"] >= 0.85)
        )
        master_tab[f"clean_v2_a_{tag}"] = base_cut & (metrics[f"n_spec_veto_{tag}"] == 0)
        master_tab[f"clean_v2_b_{tag}"] = (
            base_cut
            & (metrics[f"n_spec_veto_{tag}"] == 0)
            & (metrics[f"log_pclean_{tag}"] > np.log(0.9))
        )
        master_tab[f"clean_v2_c_{tag}"] = (
            base_cut & (metrics[f"n_spec_veto_{tag}"] == 0) & (metrics[f"n_phot_veto2_{tag}"] == 0)
        )

        # Without ZSRC=1 veto:
        spec_veto_nozsrc1 = (
            metrics[f"n_spec_veto_{tag}"] - metrics[f"n_spec_veto_zsrc1_{tag}"]
        ) == 0
        master_tab[f"clean_v2_a_nozsrc1_{tag}"] = base_cut & spec_veto_nozsrc1

    master_path = OUT / "clean_v2_master_catalog.fits"
    fitsio.write(str(master_path), master_tab, clobber=True)
    log(f"Saved Master Catalog to {master_path} ({len(master_tab):,} rows)")

    # ---- 8. Summary statistics ----------------------------------------------------
    summary = {
        "total_candidates_0p02_to_0p50": n_cands,
        "bright_candidates": int(out_bright.sum()),
        "bright_z_ge_0p05": int((out_bright & (out_z >= 0.05)).sum()),
        "bright_z_ge_0p05_ntile_ge_3": int((out_bright & (out_z >= 0.05) & (out_ntile >= 3)).sum()),
        "samples": {},
    }

    z_bins = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]
    for R in RISO:
        tag = f"{int(R)}mpc"
        c_a = master_tab[f"clean_v2_a_{tag}"]
        c_b = master_tab[f"clean_v2_b_{tag}"]
        c_c = master_tab[f"clean_v2_c_{tag}"]
        c_nozsrc1 = master_tab[f"clean_v2_a_nozsrc1_{tag}"]
        pclean = np.exp(master_tab[f"log_pclean_{tag}"])

        by_z = {}
        for lo, hi in zip(z_bins[:-1], z_bins[1:]):
            s_bin = (out_z >= lo) & (out_z < hi)
            q_a = c_a & s_bin
            by_z[f"{lo:.2f}-{hi:.2f}"] = {
                "N_clean_A": int(q_a.sum()),
                "mean_c_exp_A": float(np.mean(1.0 - pclean[q_a])) if q_a.sum() > 0 else None,
                "N_clean_B": int((c_b & s_bin).sum()),
                "N_clean_C": int((c_c & s_bin).sum()),
            }

        f_img_pass = metrics[f"f_img_{tag}"] >= 0.95
        f_bound_pass = metrics[f"f_bound_{tag}"] >= 0.85
        base_cand = out_bright & (out_ntile >= 3) & (out_z >= 0.05)

        summary["samples"][tag] = {
            "total_clean_A": int(c_a.sum()),
            "mean_c_exp_A": float(np.mean(1.0 - pclean[c_a])),
            "total_clean_B": int(c_b.sum()),
            "mean_c_exp_B": float(np.mean(1.0 - pclean[c_b])),
            "total_clean_C": int(c_c.sum()),
            "mean_c_exp_C": float(np.mean(1.0 - pclean[c_c])),
            "total_clean_A_nozsrc1": int(c_nozsrc1.sum()),
            "mean_c_exp_A_nozsrc1": float(np.mean(1.0 - pclean[c_nozsrc1])),
            "f_img_ge_0p95_pass_fraction": float(f_img_pass.mean()),
            "f_bound_ge_0p85_pass_fraction": float(f_bound_pass.mean()),
            "baseline_cand_pass_fraction": float((f_img_pass & f_bound_pass)[base_cand].mean())
            if base_cand.any()
            else 0.0,
            "by_z": by_z,
        }
        log(
            f"R={tag}: Clean A = {summary['samples'][tag]['total_clean_A']:,} (c_exp = {summary['samples'][tag]['mean_c_exp_A']:.4f})"
        )
        log(f"R={tag}: Clean B = {summary['samples'][tag]['total_clean_B']:,}")
        log(f"R={tag}: Clean C = {summary['samples'][tag]['total_clean_C']:,}")

    summary_path = OUT / "clean_v2_master_catalog_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    log(f"Summary saved to {summary_path}")
    log("Clean v2 master catalog production finished successfully!")


if __name__ == "__main__":
    main()
