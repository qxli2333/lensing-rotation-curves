"""Fit the paired spectroscopic and perturbed-redshift profiles over 0.1–1 Mpc."""
from __future__ import annotations

import json

import numpy as np

from measurement.injection.analyze import fit_profile
from paths import DATA, output_dir


def main():
    directory = DATA / "redshift_injection"
    profiles = {}
    for name in ("spec", "noisy", "noisy_minus_spec"):
        prefix = directory / f"v2_{name}"
        table = np.genfromtxt(prefix.with_suffix(".csv"), delimiter=",", names=True)
        covariance = np.load(str(prefix) + "_covariance.npy")
        profiles[name] = (table, covariance)
    r = profiles["spec"][0]["R_mpc_h70"]
    inner, outer = np.flatnonzero(r > 0.1)[0], np.flatnonzero(r < 1)[-1]
    contrast = np.zeros(len(r))
    contrast[inner], contrast[outer] = -1, 1
    output = {
        "status": "exploratory_post_inspection",
        "interpretation": "Post-inspection slope fit over 0.1 < R/Mpc < 1.",
        "anchor_radii_mpc_h70": [float(r[inner]), float(r[outer])],
        "cross_validation": "NGC cross is missing; available SGC+DES Y3 cross is nonzero. This is not a fully validated detection.",
        "profiles": {},
    }
    for name, (table, covariance) in profiles.items():
        np.testing.assert_allclose(table["R_mpc_h70"], r)
        y = table["profile"]
        change = float(contrast @ y)
        error = float(np.sqrt(contrast @ covariance @ contrast))
        entry = {
            "inner_v2": float(y[inner]),
            "outer_v2": float(y[outer]),
            "outer_minus_inner_v2": change,
            "outer_minus_inner_error": error,
            "change_over_error": change / error,
            "exploratory_broad_fit": fit_profile(r, y, covariance, 64, rmin=0.1, rmax=1.0),
        }
        if name != "noisy_minus_spec":
            entry.update(
                outer_to_inner_v2_ratio=float(y[outer] / y[inner]),
                inner_v_kms=float(np.sqrt(y[inner])),
                outer_v_kms=float(np.sqrt(y[outer])),
            )
        output["profiles"][name] = entry
    (output_dir() / "injection_slope.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
