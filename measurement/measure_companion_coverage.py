"""Model-free veto-completeness diagnostics for the Clean-v2 A sample."""
import json
import time

from survey_paths import INPUTS, WORK

import fitsio
import healpy as hp
import numpy as np
from astropy.cosmology import FlatLambdaCDM
from desitarget.targets import encode_targetid

ROOT = WORK
OUT = ROOT / "clean_cut_check"
OUT.mkdir(exist_ok=True)
MASTER = ROOT / "clean_v2_feasibility" / "clean_v2_master_catalog.fits"
GF = str(INPUTS / "gfinder/DESIDR9.y1.v1_galaxy.fits")
BGS_ANY = str(INPUTS / "lss/BGS_ANY_full.dat.fits")
COMP = ROOT / "completeness_nside256.npz"
COSMO = FlatLambdaCDM(H0=70.0, Om0=0.3)
DMAG = 2.5 * np.log10(2.0)
NSIDE_NT = 512
MBINS = np.arange(12.0, 21.0001, 0.05)
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def gal_b(ra, dec):
    """Galactic latitude (deg) by a direct rotation (fast for 1e8 points)."""
    ra_ngp, dec_ngp = np.deg2rad(192.85948), np.deg2rad(27.12825)
    ra, dec = np.deg2rad(ra), np.deg2rad(dec)
    sb = np.sin(dec) * np.sin(dec_ngp) + np.cos(dec) * np.cos(dec_ngp) * np.cos(ra - ra_ngp)
    return np.rad2deg(np.arcsin(np.clip(sb, -1, 1)))


def footprint_code(ra, dec, geom, nside):
    """0=NGC, 1=SGC, 2=DESY3 (validated recipe: DECADE geom x Galactic b)."""
    dec_in = geom[hp.ang2pix(nside, ra, dec, lonlat=True)]
    b = gal_b(ra, dec)
    code = np.full(len(ra), 2, np.int8)
    code[dec_in & (b > 0)] = 0
    code[dec_in & (b < 0)] = 1
    return code


def main():
    comp = np.load(COMP)
    geom, nside = comp["decade_geom"], int(comp["nside"])

    # ---------------- BGS_ANY: DESI good-z, target class, NTILE, colours ------------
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
        "FLUX_G",
        "FLUX_R",
        "FLUX_Z",
        "MW_TRANSMISSION_G",
        "MW_TRANSMISSION_R",
        "MW_TRANSMISSION_Z",
    ]
    bgs = fitsio.read(BGS_ANY, columns=bcols)
    log(f"BGS_ANY {len(bgs):,}")
    desi_good = (
        (bgs["ZWARN"] == 0)
        & (bgs["DELTACHI2"] > 40)
        & (bgs["COADD_FIBERSTATUS"] == 0)
        & (bgs["Z_not4clus"] > 0)
    )
    bright = (bgs["BGS_TARGET"] & 2) != 0

    # local NTILE class map from BGS targets: majority class per NSIDE_NT pixel
    npix = hp.nside2npix(NSIDE_NT)
    bpix = hp.ang2pix(NSIDE_NT, bgs["RA"], bgs["DEC"], lonlat=True)
    n_tot = np.bincount(bpix, minlength=npix).astype(float)
    n_ge3 = np.bincount(bpix, weights=(bgs["NTILE"] >= 3), minlength=npix)
    n_ge4 = np.bincount(bpix, weights=(bgs["NTILE"] >= 4), minlength=npix)
    ntile_map = np.full(npix, -1.0)  # -1: no targets / NTILE<3 majority
    has = n_tot > 0
    ntile_map[has & (n_ge3 >= 0.5 * n_tot)] = 3.0
    ntile_map[has & (n_ge4 >= 0.5 * n_tot)] = 4.0
    log(
        f"NTILE map built: {int((ntile_map == 3).sum())} px NTILE=3, {int((ntile_map == 4).sum())} px >=4"
    )

    # ---------------- Gfinder galaxies (potential companions) ------------------------
    gcols = ["RA", "DEC", "ZSRC", "MAG_Z", "KCORR_Z_05", "RELEASE", "BRICKID", "OBJID"]
    gal = fitsio.read(GF, columns=gcols)
    log(f"Gfinder galaxies {len(gal):,}")
    gtid = encode_targetid(objid=gal["OBJID"], brickid=gal["BRICKID"], release=gal["RELEASE"])
    border = np.argsort(bgs["TARGETID"])
    btid = bgs["TARGETID"][border]
    ix = np.minimum(np.searchsorted(btid, gtid), len(btid) - 1)
    gm = btid[ix] == gtid
    gb = np.full(len(gal), -1, np.int64)
    gb[gm] = border[ix[gm]]
    spec_desi = np.zeros(len(gal), bool)
    spec_desi[gm] = desi_good[gb[gm]]
    spec_all = (gal["ZSRC"] > 0) | spec_desi
    tclass = np.zeros(len(gal), np.int8)  # 0 non-target, 1 BGS Bright, 2 BGS other
    tclass[gm] = np.where(bright[gb[gm]], 1, 2)
    gfp = footprint_code(gal["RA"], gal["DEC"], geom, nside)
    gnt = ntile_map[hp.ang2pix(NSIDE_NT, gal["RA"], gal["DEC"], lonlat=True)]
    gntc = np.where(gnt >= 4, 1, np.where(gnt >= 3, 0, -1)).astype(np.int8)  # 0: NTILE=3, 1: >=4
    gmag = gal["MAG_Z"].astype(float)
    log("Gfinder matched and classified")

    # D1: differential coverage per (footprint, NTILE class)
    nb = len(MBINS) - 1
    mi = np.clip(np.digitize(gmag, MBINS) - 1, -1, nb)
    okm = (mi >= 0) & (mi < nb) & (gntc >= 0)
    cov = {}
    for fp in range(3):
        for ntc in range(2):
            sel = okm & (gfp == fp) & (gntc == ntc)
            n_all = np.bincount(mi[sel], minlength=nb).astype(float)
            n_sa = np.bincount(mi[sel & spec_all], minlength=nb).astype(float)
            n_sd = np.bincount(mi[sel & spec_desi], minlength=nb).astype(float)
            n_tb = np.bincount(mi[sel & (tclass == 1)], minlength=nb).astype(float)
            n_to = np.bincount(mi[sel & (tclass == 2)], minlength=nb).astype(float)
            cov[(fp, ntc)] = dict(
                n_all=n_all,
                n_spec_all=n_sa,
                n_spec_desi=n_sd,
                n_target_bright=n_tb,
                n_target_other=n_to,
            )
    log("D1 coverage curves done")

    # ---------------- lenses (pre-veto parent) ----------------------------------------
    cols = ["TARGETID", "RA", "DEC", "Z", "MAG_Z", "NTILE", "BRIGHT"]
    for ap in ("1mpc", "2mpc"):
        cols += [
            f"f_img_{ap}",
            f"f_bound_{ap}",
            f"n_pot_{ap}",
            f"n_spec_{ap}",
            f"n_spec_veto_{ap}",
            f"n_spec_veto_zsrc1_{ap}",
            f"dmag_nearest_spec_veto_{ap}",
            f"clean_v2_a_{ap}",
        ]
    L = fitsio.read(str(MASTER), columns=cols)
    log(f"master {len(L):,}")
    lz = L["Z"].astype(float)
    lmag = L["MAG_Z"].astype(float)
    lfp = footprint_code(L["RA"], L["DEC"], geom, nside)
    lnt = L["NTILE"].astype(int)
    lntc = np.where(lnt >= 4, 1, 0)
    # colours and r magnitude from BGS_ANY
    j = np.minimum(np.searchsorted(btid, L["TARGETID"]), len(btid) - 1)
    lm = btid[j] == L["TARGETID"]
    bi = border[j]

    def dered(flux, trans):
        with np.errstate(divide="ignore", invalid="ignore"):
            return 22.5 - 2.5 * np.log10(flux / trans)

    g = np.where(lm, dered(bgs["FLUX_G"][bi], bgs["MW_TRANSMISSION_G"][bi]), np.nan)
    r = np.where(lm, dered(bgs["FLUX_R"][bi], bgs["MW_TRANSMISSION_R"][bi]), np.nan)
    gr = g - r
    # absolute M_z with Gfinder K-correction (match by TARGETID)
    gtid_order = np.argsort(gtid)
    gts = gtid[gtid_order]
    k = np.minimum(np.searchsorted(gts, L["TARGETID"]), len(gts) - 1)
    km = gts[k] == L["TARGETID"]
    kcorr = np.where(km, gal["KCORR_Z_05"][gtid_order[k]], np.nan).astype(float)
    Mz = lmag - COSMO.distmod(lz).value - kcorr
    log(f"lens colours matched {lm.mean():.4f}, kcorr matched {km.mean():.4f}")

    # companion magnitude-offset distribution p(dm) from high-coverage lenses (per aperture)
    edges_dm = np.arange(-4.0, DMAG + 1e-9, 0.05)
    results = {
        "meta": {"mbins": MBINS.tolist(), "nside_ntile": NSIDE_NT},
        "D1": {},
        "apertures": {},
    }
    fpn = ["NGC", "SGC", "DESY3"]
    for (fp, ntc), d in cov.items():
        key = f'{fpn[fp]}_NTILE{"3" if ntc == 0 else ">=4"}'
        results["D1"][key] = {kk: vv.tolist() for kk, vv in d.items()}

    # lensing-information proxy per lens: sum over allowed source bins of <Sigma_crit^-1>^2 / D_A^2
    zs_mean = np.array([0.332, 0.498, 0.704, 0.902])
    zgrid = np.linspace(0.01, 2.0, 400)

    def sc_inv(zl, zs):
        dl = COSMO.angular_diameter_distance(zl).value
        ds = COSMO.angular_diameter_distance(zs).value
        dls = COSMO.angular_diameter_distance_z1z2(zl, zs).value
        return np.where(zs > zl, dl * dls / ds, 0.0)  # proportional to 1/Sigma_crit

    zlg = np.linspace(0.04, 0.52, 97)
    winfo = []
    for zl in zlg:
        tot = 0.0
        for m in zs_mean:
            if m <= zl + 0.2:
                continue
            p = np.exp(-0.5 * ((zgrid - m) / 0.12) ** 2)
            p /= p.sum()
            tot += (np.sum(p * sc_inv(zl, zgrid))) ** 2
        winfo.append(tot / COSMO.angular_diameter_distance(zl).value ** 2)
    winfo = np.array(winfo)

    for ap in ("1mpc", "2mpc"):
        P = (
            L["BRIGHT"]
            & (lz >= 0.05)
            & (lz <= 0.50)
            & (lnt >= 3)
            & (L[f"f_img_{ap}"] >= 0.95)
            & (L[f"f_bound_{ap}"] >= 0.85)
        )
        vet_all = L[f"n_spec_veto_{ap}"] >= 1
        vet_desi = (L[f"n_spec_veto_{ap}"] - L[f"n_spec_veto_zsrc1_{ap}"]) >= 1
        clean_flag = L[f"clean_v2_a_{ap}"]
        R = {
            "validation": {
                "N_parent": int(P.sum()),
                "N_clean_recomputed": int((P & ~vet_all).sum()),
                "N_clean_flag": int(clean_flag.sum()),
                "N_clean_flag_and_recomputed": int((clean_flag & P & ~vet_all).sum()),
                "clean_by_footprint": {
                    fpn[f]: int((P & ~vet_all & (lfp == f)).sum()) for f in range(3)
                },
            }
        }
        log(f'{ap}: {R["validation"]}')

        # p(dm): nearest vetoing companion offsets for lenses whose threshold is bright (coverage ~1)
        dmv = L[f"dmag_nearest_spec_veto_{ap}"].astype(float)
        hi = P & vet_all & (lmag + DMAG < 17.5) & np.isfinite(dmv)
        pdm, _ = np.histogram(dmv[hi], bins=edges_dm)
        pdm = pdm / max(pdm.sum(), 1)
        R["p_dm"] = {"edges": edges_dm.tolist(), "p": pdm.tolist(), "n_lenses": int(hi.sum())}

        # per-lens companion-weighted coverage (all spectra and DESI-only), by footprint/NTILE class
        idx = np.flatnonzero(P)
        fL = {
            "all": np.full(len(L), np.nan),
            "desi": np.full(len(L), np.nan),
            "thr_all": np.full(len(L), np.nan),
        }
        dmc = 0.5 * (edges_dm[1:] + edges_dm[:-1])
        for (fp, ntc), d in cov.items():
            s = idx[(lfp[idx] == fp) & (lntc[idx] == ntc)]
            if len(s) == 0:
                continue
            with np.errstate(invalid="ignore", divide="ignore"):
                fa = np.where(d["n_all"] > 0, d["n_spec_all"] / d["n_all"], np.nan)
                fd = np.where(d["n_all"] > 0, d["n_spec_desi"] / d["n_all"], np.nan)
            mc = 0.5 * (MBINS[1:] + MBINS[:-1])
            fa = np.interp(mc, mc[np.isfinite(fa)], fa[np.isfinite(fa)])
            fd = np.interp(mc, mc[np.isfinite(fd)], fd[np.isfinite(fd)])
            m_of = lmag[s][:, None] + dmc[None, :]  # companion magnitudes
            fa_c = np.interp(m_of, mc, fa)
            fd_c = np.interp(m_of, mc, fd)
            fL["all"][s] = (fa_c * pdm[None, :]).sum(1)
            fL["desi"][s] = (fd_c * pdm[None, :]).sum(1)
            fL["thr_all"][s] = np.interp(lmag[s] + DMAG, mc, fa)
        log(f"{ap}: per-lens coverage done")

        # D2 in bins of z x M_z x colour tertile (per z bin), all spectra
        zb = np.arange(0.05, 0.5001, 0.05)
        Mb = np.arange(-24.5, -18.99, 0.5)
        colt = np.full(len(L), -1)
        for a, b in zip(zb[:-1], zb[1:]):
            s = P & (lz >= a) & (lz < b) & np.isfinite(gr)
            if s.sum() > 30:
                q = np.quantile(gr[s], [1 / 3, 2 / 3])
                colt[s] = np.digitize(gr[s], q)
        d2 = []
        for spec_kind, vet, fcol in (("all", vet_all, fL["all"]), ("desi", vet_desi, fL["desi"])):
            for a, b in zip(zb[:-1], zb[1:]):
                for Ma, Mbb in zip(Mb[:-1], Mb[1:]):
                    for ct in range(3):
                        s = P & (lz >= a) & (lz < b) & (Mz >= Ma) & (Mz < Mbb) & (colt == ct)
                        n = int(s.sum())
                        if n < 200:
                            continue
                        V = float(vet[s].mean())
                        f = float(np.nanmean(fcol[s]))
                        lam = -np.log(1 - V) / f if 0 < f else np.nan
                        c = 1 - (1 - V) ** ((1 - f) / f) if 0 < f else np.nan
                        d2.append(
                            dict(
                                spec=spec_kind,
                                z=[float(a), float(b)],
                                Mz=[float(Ma), float(Mbb)],
                                colour_tertile=ct,
                                n=n,
                                V=V,
                                f=f,
                                lam=float(lam),
                                c=float(c),
                            )
                        )
        R["D2"] = d2
        log(f"{ap}: D2 bins {len(d2)}")

        # per-lens contamination: lambda from its (z, Mz, colour) bin (all spectra), c_L = 1-exp(-lam(1-f_L))
        lam_L = np.full(len(L), np.nan)
        for row in d2:
            if row["spec"] != "all":
                continue
            s = (
                P
                & (lz >= row["z"][0])
                & (lz < row["z"][1])
                & (Mz >= row["Mz"][0])
                & (Mz < row["Mz"][1])
                & (colt == row["colour_tertile"])
            )
            lam_L[s] = row["lam"]
        cL = 1 - np.exp(-lam_L * (1 - fL["all"]))
        w_info = np.interp(lz, zlg, winfo)
        clean = P & ~vet_all
        base_info = np.nansum(w_info[clean])

        # D3 candidate cuts
        Mz_t = np.nanquantile(Mz[clean], [1 / 3, 2 / 3])
        cuts = []

        def evaluate(name, sel):
            s = clean & sel
            ok = s & np.isfinite(cL)
            row = dict(
                cut=name,
                N=int(s.sum()),
                N_frac=float(s.sum() / clean.sum()),
                info_frac=float(np.nansum(w_info[s]) / base_info),
                c_mean=float(np.nanmean(cL[ok])) if ok.any() else np.nan,
                c_cov=float(ok.sum() / max(s.sum(), 1)),
                by_footprint={
                    fpn[f]: float(np.nanmean(cL[ok & (lfp == f)]))
                    if (ok & (lfp == f)).any()
                    else None
                    for f in range(3)
                },
                by_colour={
                    str(t): float(np.nanmean(cL[ok & (colt == t)]))
                    if (ok & (colt == t)).any()
                    else None
                    for t in range(3)
                },
                by_Mz_tertile={
                    str(t): float(np.nanmean(cL[ok & (np.digitize(Mz, Mz_t) == t)]))
                    for t in range(3)
                },
            )
            cuts.append(row)

        for zmax in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
            evaluate(f"z<={zmax:.2f}", lz <= zmax + 1e-9)
        for fmin in (0.80, 0.85, 0.90, 0.95):
            evaluate(f"f_L>={fmin:.2f}", fL["all"] >= fmin)
            for zmax in (0.30, 0.40):
                evaluate(
                    f"f_L>={fmin:.2f} & z<={zmax:.2f}", (fL["all"] >= fmin) & (lz <= zmax + 1e-9)
                )
        evaluate("NTILE>=4", lnt >= 4)
        evaluate("NTILE>=4 & z<=0.40", (lnt >= 4) & (lz <= 0.40 + 1e-9))
        R["D3"] = cuts
        R["info_proxy"] = {"z": zlg.tolist(), "w": (winfo / winfo.max()).tolist()}
        # summaries vs z (clean sample)
        zsum = []
        for a, b in zip(zb[:-1], zb[1:]):
            s = clean & (lz >= a) & (lz < b)
            zsum.append(
                dict(
                    z=[float(a), float(b)],
                    N=int(s.sum()),
                    f_all_mean=float(np.nanmean(fL["all"][s])),
                    f_desi_mean=float(np.nanmean(fL["desi"][s])),
                    f_thr_mean=float(np.nanmean(fL["thr_all"][s])),
                    c_mean=float(np.nanmean(cL[s])),
                    V_parent=float(vet_all[P & (lz >= a) & (lz < b)].mean()),
                    r_mag_median=float(np.nanmedian(r[s])),
                    frac_thr_fainter_than_19p5_r=float(np.nanmean((r[s] + DMAG) > 19.5)),
                    frac_thr_fainter_than_20p175_r=float(np.nanmean((r[s] + DMAG) > 20.175)),
                )
            )
        R["clean_by_z"] = zsum
        results["apertures"][ap] = R
        np.save(
            OUT / f"per_lens_{ap}.npy",
            np.rec.fromarrays(
                [
                    L["TARGETID"][P],
                    lz[P],
                    lmag[P],
                    Mz[P],
                    gr[P],
                    lfp[P],
                    lnt[P],
                    fL["all"][P],
                    fL["desi"][P],
                    L[f"n_spec_veto_{ap}"][P],
                    L[f"n_spec_{ap}"][P],
                    L[f"n_pot_{ap}"][P],
                    vet_all[P],
                    cL[P],
                ],
                names="TARGETID,Z,MAG_Z,Mz,g_r,footprint,NTILE,f_all,f_desi,n_spec_veto,n_spec,n_pot,vetoed,c_pred",
            ),
        )
        log(f"{ap}: done")

    (OUT / "clean_cut_check.json").write_text(json.dumps(results, indent=1))
    log("wrote clean_cut_check.json")


if __name__ == "__main__":
    main()
