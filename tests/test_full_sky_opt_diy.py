"""Run tge-opt-diy on the full Gaia table and compare it with the opt table.
"""

import importlib.util
from pathlib import Path
import subprocess
import sys

import healpy as hp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest


SCRIPT_PATH = Path(__file__).parent.parent / "tge-opt-diy.py"
spec = importlib.util.spec_from_file_location("tge_opt_diy", SCRIPT_PATH)
tge_opt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tge_opt)


DATA_DIR = Path(__file__).parent.parent / "data"
OPT_TABLE_PATH = DATA_DIR / "tge-opt-table.csv.gz"
FULL_TABLE_PATH = DATA_DIR / "tge-full-table.csv.gz"
MAX_LEVEL = 9
MIN_TRACERS = 4
NSIDE = hp.order2nside(MAX_LEVEL)
NPIX = hp.nside2npix(NSIDE)
OUTPUT_DIR = Path(__file__).parent.parent / "full_sky_opt_diy_plots"
GOOD_STATUS = 0  # "Exit status for TGE": 0 means a real measurement is present.


def load_optimal_map() -> np.ndarray:
    """Flatten the archive's pre-built optimal CSV.GZ table into a dense map.

    The opt table stores one row per individual level-9 pixel . Read it in chunks
    to avoid holding the complete table in memory.
    """
    full_map = np.full(NPIX, hp.UNSEEN, dtype=np.float64)
    with tge_opt.open_text_input(OPT_TABLE_PATH, encoding="utf-8") as stream:
        columns = tge_opt.read_table_header(stream)
        reader = pd.read_csv(
            stream,
            comment="#",
            header=None,
            names=columns,
            usecols=["status", "healpix_id", "a0_median"],
            chunksize=100_000,
            low_memory=False,
        )

        for table in reader:
            good = table["status"] == GOOD_STATUS
            ids = table.loc[good, "healpix_id"].to_numpy(dtype=np.int64)
            values = table.loc[good, "a0_median"].to_numpy(dtype=np.float64)
            full_map[ids] = values

    return full_map


def build_difference_map(map_a: np.ndarray, map_b: np.ndarray) -> np.ndarray:
    """Return differences only where both maps have finite, defined values."""
    difference = np.full(map_a.shape, hp.UNSEEN, dtype=np.float64)
    valid = (
        np.isfinite(map_a)
        & np.isfinite(map_b)
        & (map_a != hp.UNSEEN)
        & (map_b != hp.UNSEEN)
    )
    difference[valid] = map_b[valid] - map_a[valid]
    return difference


def save_mollview(
    values: np.ndarray,
    path: Path,
    title: str,
    *,
    cmap: str = "viridis",
    vmin: float | None = None,
    vmax: float | None = None,
) -> None:
    """Save a full-sky Mollweide projection, rotated from the archive's native
    equatorial frame into Galactic coordinates. vmin/vmax default to healpy's
    own auto-scaling."""
    plt.figure(figsize=(10, 6))
    hp.mollview(
        np.ma.masked_invalid(values),
        nest=True,
        coord=["C", "G"],
        cmap=cmap,
        title=title,
        unit="extinction",
        hold=True,
        min=vmin,
        max=vmax,
    )
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")


@pytest.mark.skipif(
    not OPT_TABLE_PATH.exists() or not FULL_TABLE_PATH.exists(),
    reason="Downloaded Gaia archive tables not found",
)
def test_full_sky_opt_diy(tmp_path: Path):
    """The CLI reconstruction from the full table should reproduce the opt table."""
    OUTPUT_DIR.mkdir(exist_ok=True)

    optimal_map = load_optimal_map()
    rebuilt_fits = tmp_path / "rebuilt_map.fits"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--input",
            str(FULL_TABLE_PATH),
            "--output",
            str(rebuilt_fits),
            "--max-level",
            str(MAX_LEVEL),
            "--min-tracers",
            str(MIN_TRACERS),
            "--value-column",
            "a0_median",
            "--status-column",
            "status",
            "--status-value",
            str(GOOD_STATUS),
            "--chunk-size",
            "100000",
        ],
        check=True,
    )
    rebuilt_map = hp.read_map(rebuilt_fits, nest=True, dtype=np.float64)

    assert rebuilt_fits.is_file()
    assert rebuilt_map.shape == optimal_map.shape == (NPIX,)

    optimal_valid = np.isfinite(optimal_map) & (optimal_map != hp.UNSEEN)
    rebuilt_valid = np.isfinite(rebuilt_map) & (rebuilt_map != hp.UNSEEN)
    optimal_coverage = np.mean(optimal_valid)
    rebuilt_coverage = np.mean(rebuilt_valid)
    print(f"\noptimal map coverage: {optimal_coverage:.4%} of the sky")
    print(f"rebuilt map coverage: {rebuilt_coverage:.4%} of the sky")
    np.testing.assert_array_equal(
        rebuilt_valid,
        optimal_valid,
        err_msg="Rebuilt and optimal maps have different coverage",
    )

    difference_map = build_difference_map(optimal_map, rebuilt_map)
    valid = np.isfinite(difference_map) & (difference_map != hp.UNSEEN)
    assert valid.sum() > 0, "No overlapping pixels between the two maps"

    abs_diff = np.abs(difference_map[valid])
    mean_abs_diff = float(np.mean(abs_diff))
    max_abs_diff = float(np.max(abs_diff))
    fraction_matching = float(np.mean(abs_diff == 0.0))

    print(f"\ncompared {valid.sum()} of {NPIX} pixels")
    print(f"mean |difference| = {mean_abs_diff:.6g}")
    print(f"max |difference| = {max_abs_diff:.6g}")
    print(f"fraction matching exactly = {fraction_matching:.4%}")

    save_mollview(optimal_map, OUTPUT_DIR / "opt_table_map.png", "Opt table (archive)")
    save_mollview(
        rebuilt_map,
        OUTPUT_DIR / "rebuilt_map.png",
        "Rebuilt from full table (tge-opt-diy)",
    )
    save_mollview(
        difference_map,
        OUTPUT_DIR / "difference_map.png",
        "Difference (rebuilt - opt table)",
        cmap="coolwarm",
        vmin=-0.5,
        vmax=0.5,
    )

    np.testing.assert_allclose(
        difference_map[valid],
        0.0,
        atol=0.0,
        rtol=0.0,
        err_msg=(
            f"Maps differ: exact fraction={fraction_matching:.2%}, "
            f"mean|diff|={mean_abs_diff:.4g}, max|diff|={max_abs_diff:.4g}"
        ),
    )


if __name__ == "__main__":
    test_full_sky_opt_diy()
