"""Combine disjoint DES Y3 and DECADE GGL; compare with DECADE and NGC."""
import json

from survey_paths import WORK
import numpy as np

ROOT = WORK
Y = ROOT / "ggl_desy3" / "desy3"
D = ROOT / "ggl_full" / "combined"
N = ROOT / "ggl_full" / "ngc"
O = ROOT / "ggl_total_fiducial"
S = ["low30", "middle40", "high30", "clean1", "clean2"]
LAB = ["LOW30", "MID40", "HIGH30", "1 Mpc clean", "2 Mpc clean"]


def read(p):
    return np.genfromtxt(p, delimiter=",", names=True)


def pinv(c):
    return np.linalg.pinv(c, rcond=1e-10)


def combine(y1, c1, y2, c2):
    p1, p2 = pinv(c1), pinv(c2)
    c = pinv(p1 + p2)
    return c @ (p1 @ y1 + p2 @ y2), c


def chi(y, c):
    return float(y @ pinv(c) @ y)


def core(y, c, r):
    q = (r > 0.3) & (r < 1)
    P = pinv(c[np.ix_(q, q)])
    one = np.ones(q.sum())
    e = (one @ P @ one) ** -0.5
    m = e * e * (one @ P @ y[q])
    return {"mean": float(m), "error": float(e), "snr": float(m / e)}


def save(p, r, y, c):
    np.savetxt(
        p,
        np.c_[r, y, np.sqrt(np.diag(c))],
        delimiter=",",
        header="R_mpc_h70,signal,error",
        comments="",
    )


def main():
    O.mkdir(exist_ok=True)
    summary = {
        "fiducial": "DECADE plus DES Y3; inverse-covariance combination",
        "overlap_handling": "DECADE--DES Y3 overlap neglected",
        "samples": {},
    }
    for i, (s, label) in enumerate(zip(S, LAB)):
        sets = {}
        for tag, base in [("desy3", Y), ("decade", D), ("decade_ngc", N)]:
            tab = read(base / s / "delta_sigma.csv")
            sets[tag] = (np.asarray(tab["ds"]), np.load(base / s / "delta_sigma_covariance.npy"))
        r = np.asarray(read(Y / s / "delta_sigma.csv")["rp"])
        yt, ct = combine(*sets["decade"], *sets["desy3"])
        save(O / f"{s}_delta_sigma.csv", r, yt, ct)
        np.save(O / f"{s}_delta_sigma_covariance.npy", ct)
        rec = {
            "n_desy3": int(
                json.load(open(Y / "metadata.json"))["tangential"][
                    label.replace("MID40", "MIDDLE40")
                    .replace("1 Mpc clean", "CLEAN1")
                    .replace("2 Mpc clean", "CLEAN2")
                ]["n"]
            )
        }
        for tag, (v, c) in sets.items():
            rec[tag + "_core"] = core(v, c, r)
        rec["total_core"] = core(yt, ct, r)
        rec["desy3_vs_decade"] = {
            "chi2": chi(sets["desy3"][0] - sets["decade"][0], sets["desy3"][1] + sets["decade"][1]),
            "dof": len(r),
        }
        rec["desy3_vs_decade_ngc"] = {
            "chi2": chi(
                sets["desy3"][0] - sets["decade_ngc"][0], sets["desy3"][1] + sets["decade_ngc"][1]
            ),
            "dof": len(r),
        }
        summary["samples"][s] = rec
    # Cross-shear nulls for the new fiducial.
    for s in S:
        ty = read(Y / s / "cross_sigma.csv")
        td = read(D / s / "cross_sigma.csv")
        cy = np.load(Y / s / "cross_sigma_covariance.npy")
        cd = np.load(D / s / "cross_sigma_covariance.npy")
        v, c = combine(np.asarray(td["ds"]), cd, np.asarray(ty["ds"]), cy)
        save(O / f"{s}_cross_sigma.csv", np.asarray(ty["rp"]), v, c)
        np.save(O / f"{s}_cross_sigma_covariance.npy", c)
        summary["samples"][s]["total_cross_chi2"] = {"chi2": chi(v, c), "dof": len(v)}
        summary["samples"][s]["total_cross_core"] = core(v, c, np.asarray(ty["rp"]))
    (O / "total_comparison_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
