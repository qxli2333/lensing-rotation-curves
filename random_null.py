"""Random-point tangential shear and finite-jackknife null probabilities."""
import json
import numpy as np
from scipy.stats import chi2, f
from paths import DATA, output_dir
from deprojection import jkcov


def combine(values):
    precisions = [np.linalg.pinv(c, rcond=1e-10) for _, c in values]
    cov = np.linalg.pinv(sum(precisions), rcond=1e-10)
    signal = cov @ sum(p @ y for p, (y, _) in zip(precisions, values))
    return signal, cov


def statistic(y, cov, mask, njk=64):
    yy, cc = y[mask], cov[np.ix_(mask, mask)]
    p = len(yy)
    hartlap = (njk - p - 2) / (njk - 1)
    raw = float(yy @ np.linalg.pinv(cc, rcond=1e-10) @ yy)
    value = hartlap * raw
    return {
        "n_bins": p,
        "hartlap_factor": hartlap,
        "chi2": value,
        "p_value": float(chi2.sf(value, p)),
        "hotelling_p_value": float(f.sf(raw * (njk - p) / (p * (njk - 1)), p, njk - p)),
    }


def profile(sample):
    values = []
    stats = {}
    for name, region in [("DECADE NGC", "ngc"), ("DECADE SGC", "sgc"), ("DES Y3", "desy3")]:
        with np.load(DATA / "lensing/regions" / region / f"{sample}.npz") as z:
            r = z["radius"]
            y = z["lens_only"] - z["tangential"]
            c = jkcov(z["lens_only_jk"] - z["tangential_jk"])
        values.append((y, c))
        masks = {
            "full": np.ones(len(r), bool),
            "inside_1mpc": r < 1,
            "primary": (r > 0.3) & (r < 1),
        }
        stats[name] = {k: statistic(y, c, mask) for k, mask in masks.items()}
    y, c = combine(values)
    return (
        r,
        y,
        c,
        {"sources": stats, "combined": {k: statistic(y, c, mask) for k, mask in masks.items()}},
    )


if __name__ == "__main__":
    samples = {}
    for s in ("low30", "middle40", "high30", "clean1", "clean2"):
        r, y, c, samples[s] = profile(s)
        np.savez(output_dir() / f"{s}_random.npz", radius=r, signal=y, covariance=c)
    (output_dir() / "random_null.json").write_text(
        json.dumps(
            {"definition": "random = before_subtraction - after_subtraction", "samples": samples},
            indent=2,
        )
        + "\n"
    )
