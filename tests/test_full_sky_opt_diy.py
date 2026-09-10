"""Compare a Gaia-archive optimal-resolution table with tge-opt-diy's own
reconstruction of the same result from the full hierarchical table.

Both downloaded tables use the same native HEALPix id/level convention as
tge-opt-diy itself, so no coordinate-frame conversion is needed: the two
maps are built and compared id-for-id.
"""

import importlib.util
from pathlib import Path

import healpy as hp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest


SCRIPT_PATH = Path(__file__).parent.parent / "tge-opt-diy.py"
spec = importlib.util.spec_from_file_location("tge_opt_diy", SCRIPT_PATH)
tge_opt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tge_opt)


OPT_TABLE_PATH = Path("/Users/djmarshall/Data/Gaia/DR3/TotalGalacticExtinctionMapOpt_001.csv.gz")
FULL_TABLE_PATH = Path("/Users/djmarshall/Data/Gaia/DR3/TotalGalacticExtinctionMap_001.csv.gz")
MAX_LEVEL = 9
MIN_TRACERS = 10.0
NSIDE = hp.order2nside(MAX_LEVEL)
NPIX = hp.nside2npix(NSIDE)
OUTPUT_DIR = Path(__file__).parent.parent / "full_sky_opt_diy_plots"
GOOD_STATUS = 0  # "Exit status for TGE": 0 means a real measurement is present.


def load_optimal_map() -> np.ndarray:
    """Flatten the archive's pre-built optimal table into a dense level-9 map.

    The opt table already stores one row per individual level-9 pixel (its
    optimum_hpx_level is metadata about which aggregation level produced that
    pixel's value, not a coarser id needing block expansion), so this is a
    direct one-to-one assignment.
    """
    table = pd.read_csv(OPT_TABLE_PATH, comment="#")
    good = (table["status"] == GOOD_STATUS).to_numpy()

    ids = table["healpix_id"].to_numpy(dtype=np.int64)[good]
    values = table["a0"].to_numpy(dtype=np.float64)[good]

    full_map = np.full(NPIX, hp.UNSEEN, dtype=np.float64)
    full_map[ids] = values
    return full_map


def load_full_table_rows() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the raw hierarchical table's (levels, ids, vals, tracers) arrays."""
    table = pd.read_csv(FULL_TABLE_PATH, comment="#")
    good = (table["status"] == GOOD_STATUS).to_numpy()

    levels = table["healpix_level"].to_numpy(dtype=np.int64)[good]
    ids = table["healpix_id"].to_numpy(dtype=np.int64)[good]
    values = table["a0"].to_numpy(dtype=np.float64)[good]
    tracers = table["num_tracers_used"].to_numpy(dtype=np.float64)[good]
    return levels, ids, values, tracers


def verify_base_level_and_tracer_gating(
    levels: np.ndarray,
    ids: np.ndarray,
    values: np.ndarray,
    tracers: np.ndarray,
    rebuilt_map: np.ndarray,
) -> None:
    """Report level-6 coverage and check the finer-level gating diagnostics."""
    base = levels == tge_opt.MIN_LEVEL
    base_group_size = 4 ** (MAX_LEVEL - tge_opt.MIN_LEVEL)
    base_starts = ids[base] * base_group_size
    covered = rebuilt_map[base_starts] != hp.UNSEEN
    print(f"level-6 rows reflected in rebuilt map: {covered.mean():.4%}")

    for level in range(tge_opt.MIN_LEVEL + 1, MAX_LEVEL + 1):
        below_threshold = (levels == level) & (tracers <= MIN_TRACERS)
        if not np.any(below_threshold):
            continue
        group_size = 4 ** (MAX_LEVEL - level)
        starts = ids[below_threshold] * group_size
        own_value = values[below_threshold]
        # A coincidental match is expected sometimes: extinction is spatially
        # smooth, so a rejected row's own a0 can sit close to the coarser
        # fallback value it was correctly replaced by. This is a diagnostic,
        # not a strict check (that lives in test_algorithm.py with synthetic,
        # collision-free data).
        matches_own_value = np.isclose(rebuilt_map[starts], own_value, atol=1e-4)
        print(
            f"level-{level} rows below min_tracers still matching their own (rejected) "
            f"value: {matches_own_value.mean():.4%} of {below_threshold.sum()} "
            "(expected to be small; spatial smoothness can cause rare coincidences)"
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
    levels, ids, values, tracers = load_full_table_rows()
    rebuilt_map, rows_seen, rows_used = tge_opt.build_map_from_rows(
        iter([(levels, ids, values, tracers)]),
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

    verify_base_level_and_tracer_gating(levels, ids, values, tracers, rebuilt_map)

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
