"""Footprint statistics."""
import numpy as np

G = 4.30091e-6  # kpc (km/s)^2 / Msun


def read(path):
    return np.genfromtxt(path, delimiter=",", names=True)


def jkcov(x):
    d = x - x.mean(0)
    return (len(x) - 1) / len(x) * d.T @ d


def combine(y1, c1, y2, c2):
    p1 = np.linalg.pinv(c1, rcond=1e-10)
    p2 = np.linalg.pinv(c2, rcond=1e-10)
    c = np.linalg.pinv(p1 + p2, rcond=1e-10)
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
        A[a] *= 4 * G * (R * 1000) * 1e6
    return A


def fit_raw(y, c, x):
    P = np.linalg.pinv(c, rcond=1e-10)
    X0 = np.ones((len(x), 1))
    C0 = np.linalg.pinv(X0.T @ P @ X0)
    b0 = C0 @ X0.T @ P @ y
    res0 = y - X0 @ b0
    X = np.column_stack([np.ones(len(x)), x])
    Cp = np.linalg.pinv(X.T @ P @ X)
    bp = Cp @ X.T @ P @ y
    res = y - X @ bp
    return {
        "constant": float(b0[0]),
        "constant_error": float(np.sqrt(C0[0, 0])),
        "constant_chi2": float(res0 @ P @ res0),
        "constant_dof": int(len(x) - 1),
        "a_at_0p5mpc": float(bp[0]),
        "a_error": float(np.sqrt(Cp[0, 0])),
        "b_dV2_dlnR": float(bp[1]),
        "b_error": float(np.sqrt(Cp[1, 1])),
        "b_over_sigma": float(bp[1] / np.sqrt(Cp[1, 1])),
        "linear_chi2": float(res @ P @ res),
        "linear_dof": int(len(x) - 2),
    }


def fit(y, c, r):
    mask = (r > 0.3) & (r < 1.0)
    x = np.log(r[mask] / 0.5)
    return fit_raw(y[mask], c[np.ix_(mask, mask)], x)


def save(path, r, y, c):
    np.savetxt(
        path,
        np.column_stack([r, y, np.sqrt(np.clip(np.diag(c), 0, None))]),
        delimiter=",",
        header="R_mpc_h70,V2_km2_s2,V2_error",
        comments="",
    )
