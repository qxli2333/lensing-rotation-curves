"""Contamination of the veto-depth clean samples by companions without a spectrum."""
import json

import numpy as np

from survey_paths import WORK

HERE = WORK

CHECK = WORK / "clean_cut_check"
N_BOOT = 200
RNG = np.random.default_rng(20260923)


def cells(a):
    z, Mz, gr = a["Z"], a["Mz"], a["g_r"]
    fpn = np.array(["NGC", "SGC", "DESY3"])[a["footprint"]]
    cellk = np.char.add(np.char.add(fpn, "_NTILE"), np.where(a["NTILE"] >= 4, ">=4", "3"))
    zb = np.floor((z - 0.05) / 0.05).astype(int)
    Mb = np.floor((Mz + 24.5) / 0.5).astype(int)
    col = np.full(len(a), -1)
    for k in np.unique(zb):
        s = (zb == k) & np.isfinite(gr)
        if s.sum() > 30:
            col[s] = np.digitize(gr[s], np.quantile(gr[s], [1 / 3, 2 / 3]))
    key = np.array([f"{i}|{j}|{c}|{e}" for i, j, c, e in zip(zb, Mb, col, cellk)])
    return key, col, cellk


def contamination(O, sel, fcol, key, ok_mz, model="nb"):
    """Per-lens c for lenses in cells with >= 100 parent lenses (as nb_analysis.py).

    model='poisson' ignores companion clustering (upper bracket)."""
    c = np.full(len(O), np.nan)
    ok = (
        sel
        & ok_mz
        & np.isfinite(fcol)
        & ~np.char.startswith(np.char.partition(np.char.partition(key, "|")[:, 2], "|")[:, 2], "-1")
    )
    idx = np.flatnonzero(ok)
    if idx.size == 0:
        return c
    _, code = np.unique(key[idx], return_inverse=True)
    n = np.bincount(code).astype(float)
    o = O[idx].astype(float)
    m = np.bincount(code, o) / n
    v = (np.bincount(code, o * o) - n * m * m) / np.maximum(n - 1, 1)
    f = np.clip(np.bincount(code, fcol[idx]) / n, 1e-3, 0.999)
    lam = m / f
    with np.errstate(divide="ignore", invalid="ignore"):
        kk = m * m / (v - m)
        th = lam / kk
        nb = 1 - ((1 + th * f) / (1 + th)) ** kk
    pois = 1 - np.exp(-lam * (1 - f))
    cc = pois if model == "poisson" else np.where(v <= m, pois, nb)
    cc[n < 100] = np.nan
    c[idx] = cc[code]
    return c


def aperture_coverage(cellk, sel, nspec, npot):
    f = np.full(len(cellk), np.nan)
    for k in np.unique(cellk):
        s = (cellk == k) & sel
        f[cellk == k] = nspec[s].sum() / max(npot[s].sum(), 1)
    return f


def summarize(a, O, nspec, npot, sel, key, col, cellk, Mt, clean, ok_mz):
    f = aperture_coverage(cellk, sel, nspec, npot)
    c = contamination(O, sel, f, key, ok_mz)
    cp = contamination(O, sel, f, key, ok_mz, model="poisson")
    s = clean & sel
    out = dict(
        N_clean=int(s.sum()),
        c=float(np.nanmean(c[s])),
        c_poisson=float(np.nanmean(cp[s])),
        c_by_colour=[float(np.nanmean(c[s & (col == t)])) for t in range(3)],
        c_by_Mz=[float(np.nanmean(c[s & (Mt == t)])) for t in range(3)],
        c_by_z=[
            dict(z_lo=float(z0), c=float(np.nanmean(c[s & (a["Z"] >= z0) & (a["Z"] < z0 + 0.05)])))
            for z0 in np.arange(0.05, 0.5, 0.05)
            if np.any(s & (a["Z"] >= z0) & (a["Z"] < z0 + 0.05))
        ],
        coverage_by_cell={k: float(f[cellk == k][0]) for k in np.unique(cellk)},
        fraction_with_c=float(np.mean(np.isfinite(c[s]))),
    )
    return out, c


def main():
    result = {"method": __doc__.strip(), "n_bootstrap": N_BOOT}
    for ap in ("1mpc", "2mpc"):
        a = np.load(CHECK / f"per_lens_{ap}.npy")
        O = a["n_spec_veto"]
        npot = a["n_pot"]
        nspec = a["n_spec"]
        assert np.array_equal(O >= 1, a["vetoed"])
        key, col, cellk = cells(a)
        clean = ~a["vetoed"]
        ok_mz = np.isfinite(a["Mz"])
        vd = a["MAG_Z"] + 0.753 <= 18.5
        Mt = np.digitize(a["Mz"], np.nanquantile(a["Mz"][clean], [1 / 3, 2 / 3]))
        result[ap] = {}
        for label, sel in (("veto_depth", vd), ("veto_depth_ntile4", vd & (a["NTILE"] >= 4))):
            out, _ = summarize(a, O, nspec, npot, sel, key, col, cellk, Mt, clean, ok_mz)
            idx = np.flatnonzero(sel)
            boot = []
            for _ in range(N_BOOT):
                sub = np.sort(RNG.choice(idx, len(idx), replace=True))
                ob, npb, nsb = O[sub], npot[sub], nspec[sub]
                kb, ckb = key[sub], cellk[sub]
                f = aperture_coverage(ckb, np.ones(len(sub), bool), nsb, npb)
                c = contamination(ob, np.ones(len(sub), bool), f, kb, ok_mz[sub])
                s = clean[sub]
                boot.append(float(np.nanmean(c[s])))
            out["c_bootstrap_std"] = float(np.std(boot, ddof=1))
            out["c_bootstrap_16_84"] = [float(x) for x in np.percentile(boot, [16, 84])]
            result[ap][label] = out
            print(
                f"{ap} {label:18s} N_clean={out['N_clean']:6d}  c={out['c']:.4f} +/- {out['c_bootstrap_std']:.4f}  "
                f"Poisson {out['c_poisson']:.4f}  "
                f"colour {[round(x, 3) for x in out['c_by_colour']]}  Mz {[round(x, 3) for x in out['c_by_Mz']]}  "
                f"with c: {out['fraction_with_c']:.3f}",
                flush=True,
            )
    (HERE / "vd_contamination.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
