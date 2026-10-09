"""Compare a Gaia-archive optimal-resolution table with tge-opt-diy's own
reconstruction of the same result from the full hierarchical table.

Both downloaded tables use the same native HEALPix id/level convention as
tge-opt-diy itself, so no coordinate-frame conversion is needed: the two
maps are built and compared id-for-id.
"""

import importlib.util
from pathlib import Path
from typing import Iterator

import healpy as hp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest


SCRIPT_PATH = Path(__file__).parent.parent / "tge-opt-diy.py"
spec = importlib.util.spec_from_file_location("tge_opt_diy", SCRIPT_PATH)
tge_opt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tge_opt)


OPT_TABLE_PATH = Path("/Users/djmarshall/Data/Gaia/DR4/tge-opt-table.csv.gz")
FULL_TABLE_PATH = Path("/Users/djmarshall/Data/Gaia/DR4/tge-full-table.csv.gz")
MAX_LEVEL = 9
MIN_TRACERS = 4
NSIDE = hp.order2nside(MAX_LEVEL)
NPIX = hp.nside2npix(NSIDE)
OUTPUT_DIR = Path(__file__).parent.parent / "full_sky_opt_diy_plots"
GOOD_STATUS = 0  # "Exit status for TGE": 0 means a real measurement is present.


def load_optimal_map() -> np.ndarray:
    """Flatten the archive's pre-built optimal CSV.GZ table into a dense map.

    The opt table already stores one row per individual level-9 pixel (its
    optimum_hpx_level is metadata about which aggregation level produced that
    pixel's value, not a coarser id needing block expansion). Read it in chunks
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


def iter_full_table_chunks() -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Yield valid full-table rows in chunks without loading the whole file."""
    with tge_opt.open_text_input(FULL_TABLE_PATH, encoding="utf-8") as stream:
        columns = tge_opt.read_table_header(stream)
        reader = pd.read_csv(
            stream,
            comment="#",
            header=None,
            names=columns,
            usecols=["status", "healpix_level", "healpix_id", "a0_median", "num_tracers_used"],
            chunksize=100_000,
            low_memory=False,
        )

        for table in reader:
            good = table["status"] == GOOD_STATUS
            if not good.any():
                continue

            yield (
                table.loc[good, "healpix_level"].to_numpy(dtype=np.int64),
                table.loc[good, "healpix_id"].to_numpy(dtype=np.int64),
                table.loc[good, "a0_median"].to_numpy(dtype=np.float64),
                table.loc[good, "num_tracers_used"].to_numpy(dtype=np.float64),
            )


def build_difference_map(map_a: np.ndarray, map_b: np.ndarray) -> np.ndarray:
    """Per-HEALPix-id difference; UNSEEN unless both maps have a real value."""
    difference = np.full(NPIX, hp.UNSEEN, dtype=np.float64)
    valid = (map_a != hp.UNSEEN) & (map_b != hp.UNSEEN)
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
        values,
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
def test_full_sky_opt_diy():
    """Rebuilding the full table with tge-opt-diy should reproduce the opt table."""
    OUTPUT_DIR.mkdir(exist_ok=True)

    optimal_map = load_optimal_map()
    rebuilt_map, rows_seen, rows_used = tge_opt.build_map_from_rows(
        iter_full_table_chunks(),
        max_level=MAX_LEVEL,
        min_tracers=MIN_TRACERS,
    )

    assert rows_seen > 0
    assert rows_used > 0
    assert rebuilt_map.shape == optimal_map.shape == (NPIX,)

    optimal_coverage = np.mean(optimal_map != hp.UNSEEN)
    rebuilt_coverage = np.mean(rebuilt_map != hp.UNSEEN)
    print(f"\noptimal map coverage: {optimal_coverage:.4%} of the sky")
    print(f"rebuilt map coverage: {rebuilt_coverage:.4%} of the sky")
    np.testing.assert_array_equal(
        rebuilt_map != hp.UNSEEN,
        optimal_map != hp.UNSEEN,
        err_msg="Rebuilt and optimal maps have different coverage",
    )

    difference_map = build_difference_map(optimal_map, rebuilt_map)
    valid = difference_map != hp.UNSEEN
    assert valid.sum() > 0, "No overlapping pixels between the two maps"

    abs_diff = np.abs(difference_map[valid])
    mean_abs_diff = float(np.mean(abs_diff))
    max_abs_diff = float(np.max(abs_diff))
    fraction_matching = float(np.mean(abs_diff == 0.0))

    print(f"\ncompared {valid.sum()} of {NPIX} pixels")
    print(f"mean |difference| = {mean_abs_diff:.6g}")
    print(f"max |difference| = {max_abs_diff:.6g}")
    print(f"fraction matching within 0.01 mag = {fraction_matching:.4%}")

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
