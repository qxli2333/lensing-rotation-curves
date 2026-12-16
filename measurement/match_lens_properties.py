"""Match lens properties."""
import json

from survey_paths import WORK
import fitsio, numpy as np

ROOT = WORK
IN = ROOT / "lens_environment_analysis.fits"
OUT = ROOT / "lens_environment_composition.fits"
VARS = ["LOGMSTAR", "Z", "G_MINUS_R", "MORPH_CODE"]


def bins(x, n, sel):
    return np.unique(np.quantile(x[sel], [i / n for i in range(n + 1)]))


def rake(mask, base, target_w, edges, iterations=50, cap=12):
    w = np.zeros(len(mask))
    w[mask] = base[mask]
    for _ in range(iterations):
        for name, e in zip(VARS, edges):
            x = data[name].astype(float)
            b = np.clip(np.digitize(x, e[1:-1]), 0, len(e) - 2)
            tar = np.bincount(b[ready], weights=target_w[ready], minlength=len(e) - 1)
            tar /= tar.sum()
            cur = np.bincount(b[mask], weights=w[mask], minlength=len(e) - 1)
            cur /= cur.sum()
            ratio = np.divide(tar, cur, out=np.ones_like(tar), where=cur > 0)
            w[mask] *= ratio[b[mask]]
            w[mask] /= np.mean(w[mask])
            w[mask] = np.minimum(w[mask], cap)
    return w


def stats(mask, w):
    out = {
        "n": int(mask.sum()),
        "sum_weight": float(w[mask].sum()),
        "effective_n": float(w[mask].sum() ** 2 / np.sum(w[mask] ** 2)),
    }
    for name in VARS:
        x = data[name][mask].astype(float)
        ww = w[mask]
        out[name] = {
            "mean": float(np.average(x, weights=ww)),
            "std": float(np.sqrt(np.average((x - np.average(x, weights=ww)) ** 2, weights=ww))),
        }
    return out


data = fitsio.read(str(IN))
ready = np.char.strip(data["environment_sample"].astype("U16")) != "INCOMPLETE"
base = np.asarray(data["LENS_WEIGHT_MATCH"], float)
edges = [bins(data[n].astype(float), q, ready) for n, q in zip(VARS, [18, 18, 14, 6])]
w1 = rake(np.asarray(data["strict_clean_1mpc"], bool) & ready, base, base, edges)
w2 = rake(np.asarray(data["strict_clean_2mpc"], bool) & ready, base, base, edges)
out = np.empty(
    len(data),
    dtype=data.dtype.descr + [("W_COMPOSITION_CLEAN1", "f4"), ("W_COMPOSITION_CLEAN2", "f4")],
)
for n in data.dtype.names:
    out[n] = data[n]
out["W_COMPOSITION_CLEAN1"] = w1
out["W_COMPOSITION_CLEAN2"] = w2
fitsio.write(str(OUT), out, extname="LENS_ENV", clobber=True)
summary = {
    "target": stats(ready, base),
    "clean1_before": stats(np.asarray(data["strict_clean_1mpc"], bool) & ready, base),
    "clean1_after": stats(w1 > 0, w1),
    "clean2_before": stats(np.asarray(data["strict_clean_2mpc"], bool) & ready, base),
    "clean2_after": stats(w2 > 0, w2),
    "catalog": str(OUT),
    "method": "iterative marginal raking; bins 18,18,14,6; cap 12",
}
(ROOT / "composition_reweight_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
