"""Inner-radius predictions and full-radius NFW and SIS fits."""
import json
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import chi2
from paths import DATA, output_dir

G = 4.30091e-6  # kpc (km/s)^2 / Msun
H0 = 0.07  # km/s/kpc
OM = 0.3


def read(p):
    return np.genfromtxt(p, delimiter=",", names=True)


def nfw(r, theta, redshift):
    logm, logc = theta
    M = 10**logm
    c = 10**logc
    Hz = H0 * np.sqrt(OM * (1 + redshift) ** 3 + 1 - OM)
    rhoc = 3 * Hz**2 / (8 * np.pi * G)
    r200 = (3 * M / (4 * np.pi * 200 * rhoc)) ** (1 / 3)
    x = r * 1000 / r200
    f = lambda q: np.log1p(q) - q / (1 + q)
    return G * M * f(c * x) / f(c) / (r * 1000)


def jac(fun, x, p):
    J = np.empty((len(x), len(p)))
    for k in range(len(p)):
        h = 1e-4
        pp = p.copy()
        pm = p.copy()
        pp[k] += h
        pm[k] -= h
        J[:, k] = (fun(x, pp) - fun(x, pm)) / (2 * h)
    return J


def fit_predict(y, C, r, kind, redshift):
    ii = r < 0.3
    oo = (r > 0.3) & (r < 1)
    Cii = C[np.ix_(ii, ii)]
    Coo = C[np.ix_(oo, oo)]
    Coi = C[np.ix_(oo, ii)]
    P = np.linalg.pinv(Cii, rcond=1e-10)
    if kind == "NFW":
        L = np.linalg.cholesky(P + np.eye(ii.sum()) * 1e-14)
        res = least_squares(
            lambda p: L.T @ (y[ii] - nfw(r[ii], p, redshift)),
            [12.0, np.log10(7)],
            bounds=([9.0, np.log10(1.0)], [15.0, np.log10(30.0)]),
        )
        p = res.x
        fi = nfw(r[ii], p, redshift)
        fo = nfw(r[oo], p, redshift)
        Ji = jac(lambda radius, theta: nfw(radius, theta, redshift), r[ii], p)
        Jo = jac(lambda radius, theta: nfw(radius, theta, redshift), r[oo], p)
        names = {"log10_M200c_Msun": float(p[0]), "concentration": float(10 ** p[1])}
    else:
        one = np.ones(ii.sum())
        var = 1 / (one @ P @ one)
        a = var * (one @ P @ y[ii])
        p = np.array([a])
        fi = np.full(ii.sum(), a)
        fo = np.full(oo.sum(), a)
        Ji = one[:, None]
        Jo = np.ones((oo.sum(), 1))
        names = {"V2_constant": float(a)}
    F = np.linalg.pinv(Ji.T @ P @ Ji, rcond=1e-10)
    A = F @ Ji.T @ P
    Cp = Coo + Jo @ A @ Cii @ A.T @ Jo.T - Coi @ A.T @ Jo.T - Jo @ A @ Coi.T
    Cp = (Cp + Cp.T) / 2
    ri = y[ii] - fi
    ro = y[oo] - fo
    qi = float(ri @ P @ ri)
    qo = float(ro @ np.linalg.pinv(Cp, rcond=1e-10) @ ro)
    pe = np.sqrt(np.clip(np.diag(F), 0, None))
    pred = np.sqrt(np.clip(np.diag(Jo @ F @ Jo.T), 0, None))
    out = {
        "parameters": names,
        "parameter_errors_internal": pe.tolist(),
        "inner": {
            "chi2": qi,
            "dof": int(ii.sum() - len(p)),
            "p": float(chi2.sf(qi, ii.sum() - len(p))),
        },
        "outer_prediction": {
            "range": "0.3<R<1",
            "chi2": qo,
            "dof": int(oo.sum()),
            "p": float(chi2.sf(qo, oo.sum())),
        },
    }
    return out, fo, pred, Cp, oo


def fit_full(y, C, r, kind, redshift):
    q = r < 1
    yy = y[q]
    cc = C[np.ix_(q, q)]
    P = np.linalg.pinv(cc, rcond=1e-10)
    n = len(yy)
    if kind == "NFW":
        L = np.linalg.cholesky(P + np.eye(n) * 1e-14)
        res = least_squares(
            lambda p: L.T @ (yy - nfw(r[q], p, redshift)),
            [12.1, np.log10(6)],
            bounds=([9, 0], [15, np.log10(30)]),
        )
        p = res.x
        model = nfw(r[q], p, redshift)
        k = 2
        # Bounded uniform-prior grid posterior for DIC.
        gm = np.linspace(max(9, p[0] - 0.7), min(15, p[0] + 0.7), 241)
        gc = np.linspace(0, np.log10(30), 241)
        dev = np.empty((len(gm), len(gc)))
        for i, m in enumerate(gm):
            pred = np.array([nfw(r[q], [m, c], redshift) for c in gc])
            d = yy[None, :] - pred
            dev[i] = np.einsum("ij,jk,ik->i", d, P, d)
        w = np.exp(-0.5 * (dev - dev.min()))
        w /= w.sum()
        pm = np.array([(w * gm[:, None]).sum(), (w * gc[None, :]).sum()])
        meanD = float((w * dev).sum())
        Dmean = float((yy - nfw(r[q], pm, redshift)) @ P @ (yy - nfw(r[q], pm, redshift)))
        dic = 2 * meanD - Dmean
        pars = {
            "log10_M200c_Msun": float(p[0]),
            "concentration": float(10 ** p[1]),
            "posterior_mean_logM_logc": pm.tolist(),
        }
    else:
        one = np.ones(n)
        var = 1 / (one @ P @ one)
        a = float(var * (one @ P @ yy))
        p = np.array([a])
        model = np.full(n, a)
        k = 1
        best = float((yy - model) @ P @ (yy - model))
        meanD = best + 1
        Dmean = best
        dic = 2 * meanD - Dmean
        pars = {"V2_constant": a, "V2_error": float(np.sqrt(var))}
    best = float((yy - model) @ P @ (yy - model))
    return {
        "parameters": pars,
        "chi2": best,
        "dof": n - k,
        "p_value": float(chi2.sf(best, n - k)),
        "DIC": float(dic),
        "p_D": float(meanD - Dmean),
        "n_points": n,
    }


def main():
    profiles = DATA / "rotation"
    results = {}
    redshifts = json.loads((profiles / "effective_redshifts.json").read_text())
    out = output_dir()
    for sample, z in redshifts.items():
        t = read(profiles / f"{sample}_v2.csv")
        r, y = t["R_mpc_h70"], t["V2_km2_s2"]
        cov = np.load(profiles / f"{sample}_v2_covariance.npy")
        inner, full = {}, {}
        for kind in ("NFW", "SIS"):
            inner[kind], _, _, predictive, _ = fit_predict(y, cov, r, kind, z)
            np.save(out / f"{sample}_{kind.lower()}_outer_predictive_covariance.npy", predictive)
            full[kind] = fit_full(y, cov, r, kind, z)
        for key in ("chi2", "DIC"):
            full[f"delta_{key}_SIS_minus_NFW"] = full["SIS"][key] - full["NFW"][key]
        results[sample] = {"inner": inner, "full": full}
    (out / "halo_models.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
