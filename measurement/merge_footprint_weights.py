"""Merge footprint weights."""

from survey_paths import WORK
import fitsio
import numpy as np

ROOT = WORK
OUT = ROOT / "pairwise_redo"


def main():
    s = fitsio.read(
        str(ROOT / "lens_environment_sersic.fits"),
        columns=["TARGETID", "RA", "DEC", "Z", "environment_sample"],
    )
    wm = fitsio.read(str(OUT / "pairwise_weights_morphology_fp.fits"))
    wt = fitsio.read(str(OUT / "pairwise_weights_stellar_mass_fp.fits"))
    wf = fitsio.read(str(OUT / "pairwise_weights_fullsample_fp.fits"))
    assert np.array_equal(s["TARGETID"], wm["TARGETID"]), "TARGETID mismatch (morph)"
    assert np.array_equal(s["TARGETID"], wt["TARGETID"]), "TARGETID mismatch (mass)"
    assert np.array_equal(s["TARGETID"], wf["TARGETID"]), "TARGETID mismatch (full)"
    assert np.array_equal(wm["FP"], wt["FP"]), "FP mismatch (morph vs mass)"
    assert np.array_equal(wm["FP"], wf["FP"]), "FP mismatch (morph vs full)"
    ready = np.char.strip(s["environment_sample"].astype("U16")) != "INCOMPLETE"

    dtype = [
        ("TARGETID", s["TARGETID"].dtype),
        ("RA", "f8"),
        ("DEC", "f8"),
        ("Z", "f8"),
        ("READY", "?"),
        ("FP", "i1"),
        ("BIN_MORPH", "i1"),
        ("ENV_MORPH", "i1"),
        ("W_PAIRWISE_MORPH_FP", "f4"),
        ("BIN_MASS", "i1"),
        ("ENV_MASS", "i1"),
        ("W_PAIRWISE_MASS_FP", "f4"),
        ("ENV_FULL", "i1"),
        ("W_PAIRWISE_FULL_FP", "f4"),
    ]
    out = np.empty(len(s), dtype=dtype)
    out["TARGETID"] = s["TARGETID"]
    out["RA"] = s["RA"]
    out["DEC"] = s["DEC"]
    out["Z"] = s["Z"]
    out["READY"] = ready
    out["FP"] = wm["FP"]
    out["BIN_MORPH"] = wm["BIN"]
    out["ENV_MORPH"] = wm["ENV"]
    out["W_PAIRWISE_MORPH_FP"] = wm["W_PAIRWISE_MORPH_FP"]
    out["BIN_MASS"] = wt["BIN"]
    out["ENV_MASS"] = wt["ENV"]
    out["W_PAIRWISE_MASS_FP"] = wt["W_PAIRWISE_MASS_FP"]
    out["ENV_FULL"] = wf["ENV"]
    out["W_PAIRWISE_FULL_FP"] = wf["W_PAIRWISE_FULL_FP"]
    fitsio.write(
        str(OUT / "lens_pairwise_fp_combined.fits"), out, extname="LENS_PAIRWISE_FP", clobber=True
    )

    print("wrote", len(out), "rows to", OUT / "lens_pairwise_fp_combined.fits", flush=True)
    print("n_ready", int(ready.sum()), flush=True)
    for fp, name in enumerate(["NGC", "SGC", "DESY3"]):
        print(name, "ready&FP==fp:", int((ready & (out["FP"] == fp)).sum()), flush=True)
    for label, bincol, envcol in [
        ("morph", "BIN_MORPH", "ENV_MORPH"),
        ("mass", "BIN_MASS", "ENV_MASS"),
    ]:
        print(
            label,
            "n with BIN>=0 & ENV>=0:",
            int(((out[bincol] >= 0) & (out[envcol] >= 0)).sum()),
            flush=True,
        )
    print("full n with ENV_FULL>=0:", int((out["ENV_FULL"] >= 0).sum()), flush=True)


if __name__ == "__main__":
    main()
