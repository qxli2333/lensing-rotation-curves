"""Assign mass bins."""
import json

from survey_paths import WORK
import fitsio, numpy as np
from assign_morphology import rake, stats

ROOT = WORK
IN = ROOT / "lens_environment_analysis.fits"
OUT = ROOT / "lens_stellar_mass_analysis.fits"


def main():
    a = fitsio.read(str(IN))
    env = np.char.strip(a["environment_sample"].astype("U16"))
    ready = env != "INCOMPLETE"
    edges = np.quantile(a["LOGMSTAR"][ready], [0, 1 / 3, 2 / 3, 1])
    edges[0] = np.nextafter(edges[0], -np.inf)
    edges[-1] = np.nextafter(edges[-1], np.inf)
    mb = np.full(len(a), -1, "i1")
    mb[ready] = np.clip(np.digitize(a["LOGMSTAR"][ready], edges[1:-1]), 0, 2)
    w = np.zeros(len(a), float)
    levels = ["LOW30", "MIDDLE40", "HIGH30"]
    for ename in levels:
        local = np.full(len(a), -1, "i1")
        for b in range(3):
            local[(env == ename) & (mb == b)] = b
        q = local >= 0
        ww = rake(local, [a["Z"], a["environment_percentile_mstarz"]], [16, 14])
        w[q] = ww[q]
    out = np.empty(
        len(a), dtype=a.dtype.descr + [("STELLAR_MASS_BIN", "i1"), ("W_STELLAR_MASS_ENV", "f4")]
    )
    for n in a.dtype.names:
        out[n] = a[n]
    out["STELLAR_MASS_BIN"] = mb
    out["W_STELLAR_MASS_ENV"] = w
    fitsio.write(str(OUT), out, extname="LENS_MASS_ENV", clobber=True)
    s = {
        "catalog": str(OUT),
        "mass_edges_log10_msun": edges.tolist(),
        "matching": ["Z", "environment_percentile_mstarz"],
        "not_matched": ["G_MINUS_R", "MORPH_CODE"],
        "samples": {},
    }
    for ename, short in zip(levels, ["LOW30", "MID40", "HIGH30"]):
        for b in range(3):
            q = (env == ename) & (mb == b)
            ww = w[q]
            s["samples"][f"MASS{b+1}_{short}"] = {
                "n": int(q.sum()),
                "effective_n": float(ww.sum() ** 2 / np.sum(ww**2)),
                "logmstar": stats(a["LOGMSTAR"][q], ww),
                "z": stats(a["Z"][q], ww),
                "environment_percentile": stats(a["environment_percentile_mstarz"][q], ww),
                "g_minus_r_unmatched": stats(a["G_MINUS_R"][q], ww),
            }
    (ROOT / "stellar_mass_sample_summary.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
