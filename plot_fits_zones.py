#!/usr/bin/env python3
"""Extract and plot three Galactic zones from a HEALPix FITS map."""

from pathlib import Path

import healpy as hp
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits


FITS_PATH = Path("/Users/djmarshall/Data/Gaia/DR3/TGE_opt_level-9.fits")
ZONES = (
    (5.0, 36.0),
    (300.0, -15.0),
    (123.0, 28.0),
)
RADIUS_DEG = 10.0
OUTPUT_DIR = Path("fits_zone_plots")


def load_ring_galactic_map(path: Path) -> tuple[np.ndarray, int]:
    """Read the implicit full-sky HEALPix table in Galactic RING ordering."""
    with fits.open(path) as hdul:
        header = hdul[1].header
        if header.get("PIXTYPE", "").strip().upper() != "HEALPIX":
            raise ValueError("FITS extension is not a HEALPix map")
        if header.get("ORDERING", "").strip().upper() != "RING":
            raise ValueError("Expected the reference map to use RING ordering")
        if header.get("OBJECT", "").strip().upper() != "FULLSKY":
            raise ValueError("Expected a full-sky reference map")

        values = np.asarray(hdul[1].data.field(0), dtype=np.float64).reshape(-1)
        nside = int(header["NSIDE"])

    expected_pixels = hp.nside2npix(nside)
    if values.size != expected_pixels:
        raise ValueError(
            f"Expected {expected_pixels} pixels for NSIDE={nside}, got {values.size}"
        )
    return values, nside


def zone_pixels(nside: int, longitude: float, latitude: float) -> np.ndarray:
    """Return RING pixel IDs inside a Galactic cone."""
    vector = hp.ang2vec(longitude, latitude, lonlat=True)
    return hp.query_disc(
        nside,
        vector,
        np.radians(RADIUS_DEG),
        inclusive=True,
        nest=False,
        fact=4,
    )


def main() -> None:
    values, nside = load_ring_galactic_map(FITS_PATH)
    OUTPUT_DIR.mkdir(exist_ok=True)

    for longitude, latitude in ZONES:
        pixels = zone_pixels(nside, longitude, latitude)
        zone_values = values[pixels]
        finite = np.isfinite(zone_values)

        title = f"l={longitude:g}, b={latitude:g}\n{finite.sum()} finite pixels"
        hp.gnomview(
            values,
            rot=(longitude, latitude),
            coord="G",
            nest=False,
            xsize=500,
            ysize=500,
            reso=2.5,
            min=np.nanpercentile(zone_values[finite], 1) if np.any(finite) else None,
            max=np.nanpercentile(zone_values[finite], 99) if np.any(finite) else None,
            title=title,
            unit="extinction",
            notext=True,
        )

        plt.figure(figsize=(7, 7))
        hp.gnomview(
            values,
            rot=(longitude, latitude),
            coord="G",
            nest=False,
            xsize=500,
            ysize=500,
            reso=2.5,
            min=np.nanpercentile(zone_values[finite], 1) if np.any(finite) else None,
            max=np.nanpercentile(zone_values[finite], 99) if np.any(finite) else None,
            title=title,
            unit="extinction",
            notext=True,
        )
        output_path = OUTPUT_DIR / f"zone_l{longitude:g}_b{latitude:g}.png"
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close("all")
        print(
            f"l={longitude:g}, b={latitude:g}: "
            f"{len(pixels)} pixels, {finite.sum()} finite, saved {output_path}"
        )


if __name__ == "__main__":
    main()
