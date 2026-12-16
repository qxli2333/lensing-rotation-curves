"""Deproject the tangential signal in each footprint, then combine using its covariance."""
import json
import numpy as np
from paths import DATA, output_dir

G_CONST = 4.30091e-6  # kpc (km/s)^2 / solar mass
HARTLAP_5BIN = (64 - 5 - 2) / (64 - 1)


def jkcov(reps):
    d = reps - reps.mean(0)
    return (len(reps) - 1) / len(reps) * (d.T @ d)


def pinv(c):
    return np.linalg.pinv(c, rcond=1e-10)


def combine(y1, c1, y2, c2):
    p1 = pinv(c1)
    p2 = pinv(c2)
    c = pinv(p1 + p2)
    return c @ (p1 @ y1 + p2 @ y2), c


def combine_many(vals):
    y, c = vals[0]
    for yy, cc in vals[1:]:
        y, c = combine(y, c, yy, cc)
    return y, c


def transform_matrix(r, tail="rminus1", nquad=1200):
    u, w = np.polynomial.legendre.leggauss(nquad)
    theta = (u + 1) * np.pi / 4
    w = w * np.pi / 4
    lr = np.log(r)
    A = np.zeros((len(r), len(r)))
    for a, R in enumerate(r):
        x = R / np.sin(theta)
        lx = np.log(x)
        for q, (xx, ll, ww) in enumerate(zip(x, lx, w)):
            if xx >= r[-1]:
                if tail == "rminus1":
                    A[a, -1] += ww * r[-1] / xx
                elif tail == "rminus2":
                    A[a, -1] += ww * (r[-1] / xx) ** 2
            else:
                j = np.searchsorted(lr, ll) - 1
                j = max(0, min(j, len(r) - 2))
                t = (ll - lr[j]) / (lr[j + 1] - lr[j])
                A[a, j] += ww * (1 - t)
                A[a, j + 1] += ww * t
        A[a] *= 4 * G_CONST * (R * 1000) * 1e6
    return A


def hartlap_fit(signal, covariance, radius, range_min=0.3, range_max=1.0):
    mask = (radius > range_min) & (radius < range_max)
    values = signal[mask]
    subcov = covariance[np.ix_(mask, mask)]
    precision = pinv(subcov) * HARTLAP_5BIN
    x = np.log(radius[mask] / 0.5)

    x0 = np.ones((len(x), 1))
    c0 = pinv(x0.T @ precision @ x0)
    b0 = c0 @ x0.T @ precision @ values
    res0 = values - x0 @ b0

    X = np.column_stack([np.ones(len(x)), x])
    cp = pinv(X.T @ precision @ X)
    bp = cp @ X.T @ precision @ values
    res = values - X @ bp

    b_val = float(bp[1])
    b_err = float(np.sqrt(cp[1, 1]))
    return {
        "range_mpc_h70": f"{range_min}<R<{range_max}",
        "n_bins": int(mask.sum()),
        "hartlap_factor": float(HARTLAP_5BIN),
        "constant": float(b0[0]),
        "constant_error": float(np.sqrt(c0[0, 0])),
        "constant_chi2": float(res0 @ precision @ res0),
        "constant_dof": int(len(x) - 1),
        "a_at_0p5mpc": float(bp[0]),
        "a_error": float(np.sqrt(cp[0, 0])),
        "b_dV2_dlnR": b_val,
        "b_error": b_err,
        "b_over_sigma": float(b_val / b_err) if b_err > 0 else 0.0,
        "linear_chi2": float(res @ precision @ res),
        "linear_dof": int(len(x) - 2),
    }


def main():
    samples = ["low30", "middle40", "high30", "clean1", "clean2", "low30_minus_high30"]
    regional = {sample: [] for sample in samples}
    matrix = None
    for region in ("ngc", "sgc", "desy3"):
        signals = {}
        resamples = {}
        for sample in samples[:-1]:
            with np.load(DATA / "lensing/regions" / region / f"{sample}.npz") as stack:
                radius = stack["radius"]
                if matrix is None:
                    matrix = transform_matrix(radius)
                signals[sample] = matrix @ stack["tangential"]
                resamples[sample] = stack["tangential_jk"] @ matrix.T
        # Difference first to retain the covariance of the two stacks in a common footprint.
        signals[samples[-1]] = signals["low30"] - signals["high30"]
        resamples[samples[-1]] = resamples["low30"] - resamples["high30"]
        for sample in samples:
            regional[sample].append((signals[sample], jkcov(resamples[sample])))
    fits = {}
    for sample, estimates in regional.items():
        signal, cov = combine_many(estimates)
        fits[sample] = hartlap_fit(signal, cov, radius)
        np.savez(output_dir() / f"{sample}_rotation.npz", radius=radius, v2=signal, covariance=cov)
    (output_dir() / "slopes.json").write_text(json.dumps(fits, indent=2) + "\n")


if __name__ == "__main__":
    main()
