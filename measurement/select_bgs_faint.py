"""Select bgs faint."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.cosmology import FlatLambdaCDM
from scipy.spatial import cKDTree
from scipy.stats import rankdata, spearmanr


C_KMS = 299792.458
COSMO = FlatLambdaCDM(H0=70, Om0=0.3)
RADII = (1, 2, 4)
REQUIRED_LENS = ("TARGETID", "RA", "DEC", "Z", "LOGMSTAR")
REQUIRED_SPEC = (
    "TARGETID",
    "RA",
    "DEC",
    "Z",
    "ZWARN",
    "DELTACHI2",
    "COADD_FIBERSTATUS",
    "LOGMSTAR",
    "LOGMSTAR_IVAR",
)


def _names(a):
    return set(a.dtype.names or ())


def require_columns(a, columns, label):
    missing = sorted(set(columns) - _names(a))
    if missing:
        raise ValueError(f"{label} missing required columns: {', '.join(missing)}")


def unit_xyz(ra, dec):
    ra, dec = np.deg2rad(ra), np.deg2rad(dec)
    cd = np.cos(dec)
    return np.column_stack((cd * np.cos(ra), cd * np.sin(ra), np.sin(dec)))


def projected_radius(lens_xyz, object_xyz, da):
    chord = np.linalg.norm(object_xyz - lens_xyz, axis=1)
    return 2 * np.arcsin(np.minimum(chord / 2, 1)) * da


def reliable_spec(a):
    require_columns(a, REQUIRED_SPEC, "spectroscopic catalogue")
    return (
        (a["ZWARN"] == 0)
        & (a["DELTACHI2"] > 40)
        & (a["COADD_FIBERSTATUS"] == 0)
        & np.isfinite(a["Z"])
        & (a["Z"] > 0)
    )


def valid_mass(a):
    return (
        np.isfinite(a["LOGMSTAR"])
        & (a["LOGMSTAR"] > 0)
        & np.isfinite(a["LOGMSTAR_IVAR"])
        & (a["LOGMSTAR_IVAR"] > 0)
    )


def resolve_bgs_faint_bit(bit_override=None):
    """Resolve a DESI target-mask bit; an explicit value makes tests portable."""
    if bit_override is not None:
        return int(bit_override), "explicit"
    try:
        from desitarget.targetmask import desi_mask

        return int(desi_mask["BGS_FAINT"]), "desi_mask.BGS_FAINT"
    except Exception as exc:
        raise RuntimeError(
            "Could not resolve BGS_FAINT in desitarget.targetmask; "
            "pass --bgs-faint-bit only after recording its official value"
        ) from exc


def bgs_faint_selected(a, bit, bit_column="BGS_TARGET"):
    if bit_column not in _names(a):
        raise ValueError(f"Faint catalogue lacks actual targeting-bit column {bit_column}")
    return (np.asarray(a[bit_column], dtype=np.uint64) & np.uint64(bit)) != 0


def deduplicate_faint(a, baseline_ids):
    """Return one deterministic row/TARGETID plus audit flags.

    Rows already in B are never permitted as additions.  Repeated TARGETIDs
    with conflicting reliable redshifts are excluded from the primary branch,
    rather than silently selecting a convenient spectrum.
    """
    require_columns(a, REQUIRED_SPEC, "Faint catalogue")
    order = np.argsort(a["TARGETID"], kind="stable")
    sorted_a = a[order]
    ids = sorted_a["TARGETID"]
    cuts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
    keep, audit = [], []
    base = set(np.asarray(baseline_ids, dtype=np.int64).tolist())
    spec, mass = reliable_spec(sorted_a), valid_mass(sorted_a)
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        rows = np.arange(lo, hi)
        tid = int(ids[lo])
        in_base = tid in base
        goodz = rows[spec[rows]]
        conflict = False
        if len(goodz) > 1:
            z0 = sorted_a["Z"][goodz[0]]
            conflict = np.any(C_KMS * np.abs(sorted_a["Z"][goodz] - z0) / (1 + z0) > 1000)
        # Reliable spectrum, then valid mass, then mass precision wins.
        priority = np.lexsort(
            (
                -np.nan_to_num(sorted_a["LOGMSTAR_IVAR"][rows], nan=-1),
                -mass[rows].astype(int),
                -spec[rows].astype(int),
            )
        )
        selected = rows[priority[0]]
        reason = (
            "baseline_targetid"
            if in_base
            else ("redshift_conflict" if conflict else "representative")
        )
        audit.append(
            (tid, int(hi - lo), bool(in_base), bool(conflict), int(order[selected]), reason)
        )
        if not in_base and not conflict:
            keep.append(order[selected])
    dtype = [
        ("TARGETID", "i8"),
        ("N_INPUT_ROWS", "i4"),
        ("IN_BASELINE", "?"),
        ("Z_CONFLICT", "?"),
        ("SELECTED_INPUT_ROW", "i8"),
        ("DISPOSITION", "U32"),
    ]
    return a[np.asarray(keep, dtype=np.int64)], np.asarray(audit, dtype=dtype)


def companion_counts(lenses, candidates):
    """Counts and nearest properties for a candidate set, keeping lens values frozen."""
    require_columns(lenses, REQUIRED_LENS, "lens catalogue")
    require_columns(candidates, REQUIRED_SPEC, "candidate catalogue")
    n = len(lenses)
    out = {f"N_{r}": np.zeros(n, dtype=np.int32) for r in RADII}
    out.update(
        {
            "score": np.zeros(n, dtype=float),
            "nearest_rp": np.full(n, np.nan),
            "nearest_q": np.full(n, np.nan),
            "nearest_dv": np.full(n, np.nan),
            "nearest_logmstar": np.full(n, np.nan),
            "nearest_targetid": np.full(n, -1, dtype=np.int64),
        }
    )
    if not len(candidates):
        return out
    lxyz, cxyz = unit_xyz(lenses["RA"], lenses["DEC"]), unit_xyz(
        candidates["RA"], candidates["DEC"]
    )
    tree = cKDTree(cxyz)
    da = COSMO.angular_diameter_distance(lenses["Z"]).value
    radii = 2 * np.sin(0.5 * 4 / da)
    block_size = 5000
    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        ball_res = tree.query_ball_point(lxyz[start:stop], radii[start:stop], workers=32)
        for offset, ids_list in enumerate(ball_res):
            i = start + offset
            if not len(ids_list):
                continue
            ids = np.asarray(ids_list, dtype=np.int64)
            ids = ids[candidates["TARGETID"][ids] != lenses["TARGETID"][i]]
            if not len(ids):
                continue
            rp = projected_radius(lxyz[i], cxyz[ids], da[i])
            dv = C_KMS * np.abs(candidates["Z"][ids] - lenses["Z"][i]) / (1 + lenses["Z"][i])
            q = 10 ** (candidates["LOGMSTAR"][ids] - lenses["LOGMSTAR"][i])
            ok = (dv < 1000) & (q > 0.5) & (rp < 4)
            ids, rp, dv, q = ids[ok], rp[ok], dv[ok], q[ok]
            if not len(ids):
                continue
            for r in RADII:
                out[f"N_{r}"][i] = np.count_nonzero(rp < r)
            out["score"][i] = np.exp(-0.5 * (rp / 2) ** 2).sum()
            j = np.argmin(rp)
            for name, value in (
                ("nearest_rp", rp[j]),
                ("nearest_q", q[j]),
                ("nearest_dv", dv[j]),
                ("nearest_logmstar", candidates["LOGMSTAR"][ids[j]]),
                ("nearest_targetid", candidates["TARGETID"][ids[j]]),
            ):
                out[name][i] = value
        if start % (block_size * 20) == 0:
            print(f"Processed {stop:,} of {n:,} lenses", flush=True)
    return out


def conditional_percentile(x, mass, z):
    key = np.floor((mass - 8) / 0.2).astype("i4") * 100 + np.floor((z - 0.1) / 0.025).astype("i4")
    answer = np.full(len(x), np.nan)
    for k in np.unique(key):
        ii = np.flatnonzero(key == k)
        answer[ii] = (
            0.5 if len(ii) == 1 else (rankdata(x[ii], method="average") - 1) / (len(ii) - 1)
        )
    return answer


def build_bf(lenses, bright, faint, faint_bit, bit_column="BGS_TARGET"):
    """Core pure-addition calculation, intentionally independent of FITS I/O."""
    require_columns(lenses, REQUIRED_LENS, "lens catalogue")
    require_columns(bright, REQUIRED_SPEC, "Bright parent")
    require_columns(faint, REQUIRED_SPEC, "FastSpecFit faint input")
    base = bright[reliable_spec(bright) & valid_mass(bright)]
    selected_faint = faint[bgs_faint_selected(faint, faint_bit, bit_column)]
    unique_faint, audit = deduplicate_faint(selected_faint, bright["TARGETID"])
    primary = unique_faint[reliable_spec(unique_faint) & valid_mass(unique_faint)]
    ambiguous_mass = unique_faint[reliable_spec(unique_faint) & ~valid_mass(unique_faint)]
    b = companion_counts(lenses, base)
    f = companion_counts(lenses, primary)
    bf = {
        name: b[name] + f[name] if name.startswith("N_") or name == "score" else f[name]
        for name in f
    }
    # F companion values describe only new objects, while B is frozen reference.
    return {
        "b": b,
        "f": f,
        "bf": bf,
        "unique_faint": unique_faint,
        "primary_faint": primary,
        "ambiguous_mass": ambiguous_mass,
        "audit": audit,
        "n_faint_targeted_rows": int(len(selected_faint)),
    }


def _baseline_count(lenses, radius):
    name = f"N_spec_comp_{radius}mpc"
    return np.asarray(lenses[name], dtype=np.int32) if name in _names(lenses) else None


def make_lens_output(lenses, result):
    n = len(lenses)
    fields = [("TARGETID", "i8"), ("Z", "f4"), ("LOGMSTAR", "f4")]
    for branch in ("B", "BF"):
        fields += [(f"N{r}_{branch}", "i4") for r in RADII] + [(f"SCORE_{branch}", "f4")]
    fields += [
        ("CLEAN1_B", "?"),
        ("CLEAN2_B", "?"),
        ("CLEAN1_BF", "?"),
        ("CLEAN2_BF", "?"),
        ("BF_RANK", "f4"),
        ("NEAREST_NEW_RP", "f4"),
        ("NEAREST_NEW_Q", "f4"),
        ("NEAREST_NEW_DV", "f4"),
        ("NEAREST_NEW_LOGMSTAR", "f4"),
        ("NEAREST_NEW_TARGETID", "i8"),
    ]
    for c in ("C_spec_ap", "NTILE", "RA", "DEC", "FLUX_R", "G_MINUS_R"):
        if c in _names(lenses):
            fields.append((c, lenses.dtype[c]))
    o = np.empty(n, dtype=fields)
    for c in ("TARGETID", "Z", "LOGMSTAR"):
        o[c] = lenses[c]
    for r in RADII:
        o[f"N{r}_B"] = result["b"][f"N_{r}"]
        o[f"N{r}_BF"] = result["bf"][f"N_{r}"]
    o["SCORE_B"], o["SCORE_BF"] = result["b"]["score"], result["bf"]["score"]
    o["CLEAN1_B"], o["CLEAN2_B"] = o["N1_B"] == 0, o["N2_B"] == 0
    o["CLEAN1_BF"], o["CLEAN2_BF"] = o["N1_BF"] == 0, o["N2_BF"] == 0
    o["BF_RANK"] = conditional_percentile(o["SCORE_BF"], o["LOGMSTAR"], o["Z"])
    for out_name, in_name in (
        ("NEAREST_NEW_RP", "nearest_rp"),
        ("NEAREST_NEW_Q", "nearest_q"),
        ("NEAREST_NEW_DV", "nearest_dv"),
        ("NEAREST_NEW_LOGMSTAR", "nearest_logmstar"),
        ("NEAREST_NEW_TARGETID", "nearest_targetid"),
    ):
        o[out_name] = result["f"][in_name]
    for c in _names(o) & _names(lenses):
        if c not in ("TARGETID", "Z", "LOGMSTAR"):
            o[c] = lenses[c]
    return o


def validate_pure_addition(lenses, output):
    checks = {
        "count_monotonic": bool(
            all(np.all(output[f"N{r}_BF"] >= output[f"N{r}_B"]) for r in RADII)
        ),
        "score_monotonic": bool(np.all(output["SCORE_BF"] >= output["SCORE_B"])),
        "clean1_subset": bool(np.all(~output["CLEAN1_BF"] | output["CLEAN1_B"])),
        "clean2_subset": bool(np.all(~output["CLEAN2_BF"] | output["CLEAN2_B"])),
    }
    checks["baseline_reproduction"] = {}
    for r in RADII:
        frozen = _baseline_count(lenses, r)
        checks["baseline_reproduction"][str(r)] = (
            None if frozen is None else bool(np.array_equal(frozen, output[f"N{r}_B"]))
        )
    return checks


def _write_csv(path, data):
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(data.dtype.names)
        for row in data:
            w.writerow(
                [row[n].item() if hasattr(row[n], "item") else row[n] for n in data.dtype.names]
            )


def save_diagnostics(outdir, lenses, output, result, checks, manifest):
    outdir.mkdir(parents=True, exist_ok=True)
    _write_csv(outdir / "bf_lens_diagnosis.csv", output)
    _write_csv(outdir / "bf_targetid_audit.csv", result["audit"])
    # All support denominators for Faint targeting are intentionally unknown.
    summary = {
        "scope": "BF only; catalogue diagnosis; no shear or lens changes",
        "coverage": "unknown",
        "coverage_interpretation": "No independent BGS_FAINT eligible-target denominator was supplied; zero new neighbours are not completeness evidence.",
        "n_lens": int(len(lenses)),
        "n_primary_new_faint": int(len(result["primary_faint"])),
        "n_reliable_mass_ambiguous_faint": int(len(result["ambiguous_mass"])),
        "checks": checks,
        "rejection_lower_bound": {},
        "rank_spearman": float(spearmanr(output["SCORE_B"], output["SCORE_BF"]).statistic),
    }
    for r in RADII:
        clean = output[f"N{r}_B"] == 0
        rejected = clean & (output[f"N{r}_BF"] > 0)
        n_clean = int(clean.sum())
        n_rejected = int(rejected.sum())
        summary["rejection_lower_bound"][str(r)] = {
            "baseline_clean": n_clean,
            "confirmed_rejected": n_rejected,
            "fraction": float(n_rejected / n_clean) if n_clean > 0 else None,
            "fraction_all_lenses": float(rejected.mean()) if len(clean) > 0 else None,
            "interpretation": "confirmed-rejection lower bound; not a remaining-clean purity estimate",
        }
    (outdir / "bf_stage1_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    (outdir / "bf_source_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))

    # Required compact diagnostic figures.  Their denominators remain all lenses / B-clean lenses.
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    zedges = np.array([0.1, 0.2, 0.3, 0.4])
    for r, color in zip((1, 2, 4), ("C0", "C1", "C2")):
        clean = output[f"N{r}_B"] == 0
        reject = clean & (output[f"N{r}_BF"] > 0)
        xs, ys = [], []
        for lo, hi in zip(zedges[:-1], zedges[1:]):
            m = clean & (output["Z"] >= lo) & (output["Z"] < hi)
            xs.append((lo + hi) / 2)
            ys.append(reject[m].sum() / m.sum() if m.any() else np.nan)
        ax[0].plot(xs, ys, "o-", color=color, label=f"R<{r} Mpc")
    ax[0].set(xlabel="lens z", ylabel="confirmed f_reject (lower bound)", ylim=(0, None))
    ax[0].legend()
    ax[0].grid(alpha=0.25)
    im = ax[1].hist2d(
        output["Z"],
        output["LOGMSTAR"],
        bins=(3, 5),
        weights=((output["N2_B"] == 0) & (output["N2_BF"] > 0)).astype(float),
        cmap="magma",
    )
    fig.colorbar(im[3], ax=ax[1], label="confirmed BF rejections")
    ax[1].set(xlabel="lens z", ylabel="lens log Mstar")
    fig.tight_layout()
    fig.savefig(outdir / "bf_rejection_z_mstar.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].scatter(output["SCORE_B"], output["SCORE_BF"], s=3, alpha=0.35)
    ax[0].set(xlabel="B score", ylabel="BF score")
    ax[0].axline((0, 0), slope=1, color="k", lw=0.7)
    matrix = np.array(
        [
            [np.sum((output["N2_B"] == i) & (output["N2_BF"] == j)) for j in range(4)]
            for i in range(4)
        ]
    )
    ax[1].imshow(matrix, cmap="Blues")
    ax[1].set(xlabel="BF N2 (3 means ≥3)", ylabel="B N2 (3 means ≥3)")
    for i in range(4):
        for j in range(4):
            ax[1].text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "bf_migration_rank_stability.png", dpi=180)
    plt.close(fig)


def _read_fastspecfit(paths):
    import fitsio

    pieces = []
    meta_cols = [
        "TARGETID",
        "RA",
        "DEC",
        "Z",
        "ZWARN",
        "DELTACHI2",
        "COADD_FIBERSTATUS",
        "BGS_TARGET",
    ]
    for path in paths:
        meta = fitsio.read(str(path), ext="METADATA", columns=meta_cols)
        mass = fitsio.read(
            str(path), ext="SPECPHOT", columns=["TARGETID", "LOGMSTAR", "LOGMSTAR_IVAR"]
        )
        order = np.argsort(mass["TARGETID"])
        j = np.searchsorted(mass["TARGETID"][order], meta["TARGETID"])
        found = j < len(mass)
        found[found] &= mass["TARGETID"][order[j[found]]] == meta["TARGETID"][found]
        out = np.empty(
            len(meta), dtype=meta.dtype.descr + [("LOGMSTAR", "f4"), ("LOGMSTAR_IVAR", "f4")]
        )
        for c in meta.dtype.names:
            out[c] = meta[c]
        out["LOGMSTAR"] = np.nan
        out["LOGMSTAR_IVAR"] = np.nan
        out["LOGMSTAR"][found] = mass["LOGMSTAR"][order[j[found]]]
        out["LOGMSTAR_IVAR"][found] = mass["LOGMSTAR_IVAR"][order[j[found]]]
        pieces.append(out)
    return np.concatenate(pieces) if pieces else np.empty(0, dtype=[])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lens", required=True)
    p.add_argument("--bright-parent", required=True)
    p.add_argument(
        "--fastspecfit",
        required=True,
        nargs="+",
        help="Explicit FastSpecFit files; never a broad filesystem search",
    )
    p.add_argument("--outdir", required=True)
    p.add_argument("--bgs-faint-bit", type=int)
    p.add_argument("--bit-column", default="BGS_TARGET")
    args = p.parse_args()
    import fitsio

    lens = fitsio.read(args.lens)
    bright = fitsio.read(args.bright_parent)
    faint = _read_fastspecfit([Path(x) for x in args.fastspecfit])
    bit, bit_source = resolve_bgs_faint_bit(args.bgs_faint_bit)
    result = build_bf(lens, bright, faint, bit, args.bit_column)
    output = make_lens_output(lens, result)
    checks = validate_pure_addition(lens, output)
    if not all(
        v is True or isinstance(v, dict) for k, v in checks.items() if k != "baseline_reproduction"
    ):
        raise RuntimeError(f"Pure-addition invariant failed: {checks}")
    outdir = Path(args.outdir)
    manifest = {
        "lens": {
            "path": args.lens,
            "sha256": hashlib.sha256(Path(args.lens).read_bytes()).hexdigest(),
        },
        "bright_parent": args.bright_parent,
        "fastspecfit": args.fastspecfit,
        "bgs_faint_bit": bit,
        "bit_source": bit_source,
        "targeting_rule": f"({args.bit_column} & BGS_FAINT) != 0",
        "mass_rule": "same FastSpecFit version; LOGMSTAR>0 and LOGMSTAR_IVAR>0",
        "spec_rule": "ZWARN=0, DELTACHI2>40, COADD_FIBERSTATUS=0, Z>0",
        "coverage": "unknown",
    }
    save_diagnostics(outdir, lens, output, result, checks, manifest)
    fitsio.write(str(outdir / "bf_lens_diagnosis.fits"), output, extname="BF_DIAG", clobber=True)
    print(json.dumps({"outdir": str(outdir), "checks": checks}, indent=2), flush=True)


if __name__ == "__main__":
    main()
