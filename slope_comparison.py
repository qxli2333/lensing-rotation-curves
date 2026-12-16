"""Primary-interval slopes for the environment, veto and KiDS samples."""
import json
import numpy as np
from paths import DATA, output_dir
from halo_models import fit_predict
from deprojection import hartlap_fit

E4 = 1e4


def read_fit(name):
    return json.loads((DATA / "fits" / f"{name}.json").read_text())


def profile_fit(folder, stem):
    tab = np.genfromtxt(folder / (stem + ".csv"), delimiter=",", names=True)
    r, y = [tab[k] for k in tab.dtype.names[:2]]
    cov = np.load(folder / (stem + "_covariance.npy"))
    return hartlap_fit(y, cov, r)


def nfw_slope(sample):
    folder = DATA / "rotation"
    tab = np.genfromtxt(folder / f"{sample}_v2.csv", delimiter=",", names=True)
    r, y = tab["R_mpc_h70"], tab["V2_km2_s2"].copy()
    cov = np.load(folder / f"{sample}_v2_covariance.npy")
    z = json.loads((folder / "effective_redshifts.json").read_text())[sample]
    _, prediction, _, _, mask = fit_predict(y, cov, r, "NFW", z)
    y[mask] = prediction
    return hartlap_fit(y, cov, r)["b_dV2_dlnR"] / E4


def bv(entry):
    return entry["b_dV2_dlnR"] / E4, entry["b_error"] / E4


def rows():
    sysm = read_fit("shear_systematics")
    bf, z20, menv = [read_fit(k) for k in ("bright_and_faint", "low_redshift", "mass_envelope")]
    vd = read_fit("veto_subsamples")
    mix = read_fit("veto_contamination")
    vdsys = sysm
    out = []

    def add(block, label, b, e, kind, fiducial=False, nfw=None):
        out.append(
            {
                "block": block,
                "label": label,
                "b": b,
                "b_error": e,
                "kind": kind,
                "fiducial": fiducial,
                "nfw_pred": nfw,
            }
        )

    for key, fpkey, name in (
        ("low30", "low30", "LOW"),
        ("middle40", "mid40", "MID"),
        ("high30", "high30", "HIGH"),
    ):
        rc = sysm["radial_cut_slopes"][key]
        add(name, name, *bv(rc["fiducial_5mpc_rminus1"]), "fiducial", True, nfw_slope(key))
        add(name, r"$\Delta\Sigma=0$ beyond 3 Mpc", *bv(rc["cut_3mpc"]), "analysis")
        add(name, r"$\Delta\Sigma=0$ beyond 2 Mpc", *bv(rc["cut_2mpc"]), "analysis")
        add(name, "BGS Faint neighbours added", *bv(bf["samples"][key]["v2_fit"]), "selection")
        add(
            name,
            "DECADE only",
            *bv(sysm["cross_slopes"]["samples"][key]["decade"]["tangential"]),
            "analysis",
        )
        add(
            name,
            "per-footprint matching",
            *bv(profile_fit(DATA / "footprint_matching", f"{fpkey}_delta_sigma_v2")),
            "analysis",
        )
        add(name, r"$z\leq0.20$ (DECADE)", *bv(z20["fits"][key]), "selection")
        add(name, "mass envelope (DECADE)", *bv(menv["fits"][key]), "selection")
    for key, name, ap in (("clean1", "1-Mpc veto", "1mpc"), ("clean2", "2-Mpc veto", "2mpc")):
        s = f"{key}_vd"
        rc = vdsys["radial_cut_slopes"][key]
        add(name, name, *bv(vd[s]["fit_total"]), "fiducial", True, nfw_slope(key))
        add(name, r"$\Delta\Sigma=0$ beyond 3 Mpc", *bv(rc["cut_3mpc"]), "analysis")
        add(name, r"$\Delta\Sigma=0$ beyond 2 Mpc", *bv(rc["cut_2mpc"]), "analysis")
        add(
            name,
            r"NTILE$\geq4$",
            *bv(profile_fit(DATA / "veto_tests" / f"{key}_nt4", "v2")),
            "selection",
        )
        add(name, "DECADE only", *bv(vd[s]["fit_decade"]), "analysis")
        add(
            name,
            "contamination-corrected",
            *bv(mix[f"{s}_veto1_vd_{ap}_negative_binomial"]["fit_total"]),
            "analysis",
        )
        add(
            name,
            "no magnitude limit",
            *bv(profile_fit(DATA / "veto_tests" / f"{key}_no_mag_limit", "v2")),
            "selection",
        )
    add(
        "KiDS photometric isolation",
        "Mistele isolation selection",
        *bv(profile_fit(DATA / "kids", "mistele_v2")),
        "fiducial",
        True,
    )
    add(
        "KiDS photometric isolation",
        "matched control, no isolation",
        *bv(profile_fit(DATA / "kids", "control_v2")),
        "selection",
    )
    return out


if __name__ == "__main__":
    (output_dir() / "slope_variations.json").write_text(json.dumps(rows(), indent=2) + "\n")
