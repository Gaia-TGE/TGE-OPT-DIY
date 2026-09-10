#!/usr/bin/env python3
"""Run TGE-OPT-DIY remotely for three zones and compare with the FITS map.

The comparison is done per HEALPix pixel: the Gaia/TGE-OPT-DIY map (written
nested, equatorial) is resampled onto the reference map's nested Galactic
grid by rotating each Galactic pixel direction into equatorial coordinates
and looking up the nearest equatorial pixel. The difference is then computed
id-by-id and projected as a single map, rather than subtracting two
independently rendered images.
"""

from pathlib import Path
import subprocess
import sys

import healpy as hp
import matplotlib.pyplot as plt
import numpy as np

from plot_fits_zones import FITS_PATH, ZONES, load_ring_galactic_map


SCRIPT_PATH = Path(__file__).with_name("tge-opt-diy.py")
OUTPUT_DIR = Path("gaia_zone_comparisons")
MAX_LEVEL = 9
MIN_TRACERS = 10
PLOT_XSIZE = 500
PLOT_RESO_ARCMIN = 2.5
# Half-diagonal of the plotted square must fit inside the queried cone.
REMOTE_RADIUS_DEG = 15.0
UNSEEN_ABS_THRESHOLD = 1e29


def run_remote_zone(longitude: float, latitude: float, output_path: Path) -> None:
    """Run the production CLI in Gaia TAP mode for one zone."""
    command = [
        sys.executable,
        str(SCRIPT_PATH),
        "--l",
        str(longitude),
        "--b",
        str(latitude),
        "--rad",
        str(REMOTE_RADIUS_DEG),
        "--max-level",
        str(MAX_LEVEL),
        "--min-tracers",
        str(MIN_TRACERS),
        "--output",
        str(output_path),
    ]
    print("Running:", " ".join(command))
    subprocess.run(command, check=True)


def load_nested_equatorial_map(path: Path) -> np.ndarray:
    """Load the nested, equatorial HEALPix map written by tge-opt-diy."""
    values = hp.read_map(path, field=0, nest=True)
    return np.asarray(values, dtype=np.float64)


def resample_equatorial_to_galactic(
    equatorial_values: np.ndarray,
    nside: int,
    galactic_pixels: np.ndarray,
) -> np.ndarray:
    """Look up equatorial-map values at given nested Galactic pixel ids."""
    theta_g, phi_g = hp.pix2ang(nside, galactic_pixels, nest=True)
    rotator = hp.Rotator(coord=["G", "C"])
    theta_c, phi_c = rotator(theta_g, phi_g)
    equatorial_pixels = hp.ang2pix(nside, theta_c, phi_c, nest=True)
    return equatorial_values[equatorial_pixels]


def build_partial_map(npix: int, pixels: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Build a full-length HEALPix array with UNSEEN outside the given pixels."""
    full = np.full(npix, hp.UNSEEN, dtype=np.float64)
    full[pixels] = values
    return full


def save_gnomview(
    values: np.ndarray,
    longitude: float,
    latitude: float,
    path: Path,
    *,
    title: str,
    cmap: str = "viridis",
    value_range: tuple[float, float] | None = None,
) -> None:
    """Project a nested Galactic HEALPix map and save the resulting image."""
    plt.figure(figsize=(7, 7))
    kwargs = {}
    if value_range is not None:
        kwargs["min"], kwargs["max"] = value_range
    hp.gnomview(
        values,
        rot=(longitude, latitude),
        coord="G",
        nest=True,
        xsize=PLOT_XSIZE,
        ysize=PLOT_XSIZE,
        reso=PLOT_RESO_ARCMIN,
        cmap=cmap,
        title=title,
        unit="extinction",
        notext=True,
        hold=True,
        **kwargs,
    )
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")


def main() -> None:
    fits_ring_values, nside = load_ring_galactic_map(FITS_PATH)
    reference_nested = hp.reorder(fits_ring_values, r2n=True)
    npix = hp.nside2npix(nside)
    OUTPUT_DIR.mkdir(exist_ok=True)

    for longitude, latitude in ZONES:
        label = f"l{longitude:g}_b{latitude:g}"
        remote_path = OUTPUT_DIR / f"{label}_gaia.fits"
        run_remote_zone(longitude, latitude, remote_path)
        gaia_equatorial = load_nested_equatorial_map(remote_path)

        vector = hp.ang2vec(longitude, latitude, lonlat=True)
        galactic_pixels = hp.query_disc(
            nside,
            vector,
            np.radians(REMOTE_RADIUS_DEG),
            inclusive=True,
            nest=True,
            fact=4,
        )

        reference_zone = reference_nested[galactic_pixels]
        gaia_zone = resample_equatorial_to_galactic(gaia_equatorial, nside, galactic_pixels)

        reference_valid = np.isfinite(reference_zone) & (
            np.abs(reference_zone) < UNSEEN_ABS_THRESHOLD
        )
        gaia_valid = np.isfinite(gaia_zone) & (np.abs(gaia_zone) < UNSEEN_ABS_THRESHOLD)
        both_valid = reference_valid & gaia_valid

        difference_zone = np.full_like(reference_zone, hp.UNSEEN)
        difference_zone[both_valid] = gaia_zone[both_valid] - reference_zone[both_valid]

        reference_map = build_partial_map(npix, galactic_pixels, reference_zone)
        gaia_map = build_partial_map(npix, galactic_pixels, gaia_zone)
        difference_map = build_partial_map(npix, galactic_pixels, difference_zone)

        reference_plot = OUTPUT_DIR / f"{label}_fits.png"
        gaia_plot = OUTPUT_DIR / f"{label}_gaia.png"
        difference_plot = OUTPUT_DIR / f"{label}_difference.png"

        if np.any(reference_valid):
            ref_range = tuple(np.nanpercentile(reference_zone[reference_valid], [1, 99]))
        else:
            ref_range = None
        save_gnomview(
            reference_map,
            longitude,
            latitude,
            reference_plot,
            title=f"FITS: l={longitude:g}, b={latitude:g}",
            value_range=ref_range,
        )
        save_gnomview(
            gaia_map,
            longitude,
            latitude,
            gaia_plot,
            title=f"Gaia/TGE-OPT-DIY: l={longitude:g}, b={latitude:g}",
            value_range=ref_range,
        )

        if np.any(both_valid):
            diff_limit = np.nanpercentile(np.abs(difference_zone[both_valid]), 99)
        else:
            diff_limit = 1.0
        save_gnomview(
            difference_map,
            longitude,
            latitude,
            difference_plot,
            title=f"Difference (Gaia - FITS): l={longitude:g}, b={latitude:g}",
            cmap="coolwarm",
            value_range=(-diff_limit, diff_limit),
        )

        print(
            f"{label}: compared {both_valid.sum()} of {len(galactic_pixels)} pixels; "
            f"mean difference={np.mean(difference_zone[both_valid]):.6g}"
        )


if __name__ == "__main__":
    main()
