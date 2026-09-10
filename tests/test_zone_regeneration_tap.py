"""Compare Gaia TAP queries with fixed Galactic zones from the reference FITS."""

import importlib.util
from pathlib import Path

import healpy as hp
import numpy as np
import pytest
from astropy.io import fits


SCRIPT_PATH = Path(__file__).parent.parent / "tge-opt-diy.py"
spec = importlib.util.spec_from_file_location("tge_opt_diy", SCRIPT_PATH)
tge_opt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tge_opt)


FITS_FILE = Path("/Users/djmarshall/Data/Gaia/DR3/TGE_opt_level-9.fits")
REFERENCE_LEVEL = 9
ZONE_LEVEL = 4
ZONE_IDS = (100, 1000, 2000)
MIN_TRACERS = 10.0


def load_reference_zones() -> np.ndarray:
    """Read selected level-4 RING Galactic zones from the FITS table."""
    with fits.open(FITS_FILE) as hdul:
        header = hdul[1].header
        assert header["PIXTYPE"] == "HEALPIX"
        assert header["ORDERING"].strip().upper() == "RING"
        assert header["NSIDE"] == hp.order2nside(REFERENCE_LEVEL)
        table = np.asarray(hdul[1].data.field(0), dtype=np.float64)

    expected_shape = (hp.order2npix(ZONE_LEVEL), 4 ** (REFERENCE_LEVEL - ZONE_LEVEL))
    assert table.shape == expected_shape
    return table[list(ZONE_IDS)]


def zone_center(zone_id: int) -> tuple[float, float, float]:
    """Return the Galactic center and radius of a level-4 RING zone."""
    nside = hp.order2nside(ZONE_LEVEL)
    lon, lat = hp.pix2ang(nside, zone_id, nest=False, lonlat=True)
    radius = np.degrees(hp.max_pixrad(nside))
    return float(lon), float(lat), float(radius)


def test_fixed_galactic_zones_from_gaia_tap_match_reference_fits():
    """Query three FITS zones through Gaia TAP and compare their means."""
    try:
        reference_zones = load_reference_zones()
    except (FileNotFoundError, PermissionError):
        pytest.skip(f"Reference FITS file unavailable: {FITS_FILE}")

    for zone_id, reference_zone in zip(ZONE_IDS, reference_zones):
        l_deg, b_deg, radius_deg = zone_center(zone_id)
        rows = tge_opt.gaia_rows(
            l_deg=l_deg,
            b_deg=b_deg,
            rad_deg=radius_deg,
            max_level=REFERENCE_LEVEL,
            query_batch_size=2000,
            tap_url=tge_opt.DEFAULT_TAP_URL,
            gaia_table=tge_opt.DEFAULT_GAIA_TABLE,
            value_column=tge_opt.DEFAULT_VALUE_COLUMN,
            tracer_column=tge_opt.DEFAULT_TRACER_COLUMN,
        )

        try:
            regenerated, rows_seen, rows_used = tge_opt.build_map_from_rows(
                rows,
                max_level=REFERENCE_LEVEL,
                min_tracers=MIN_TRACERS,
            )
        except RuntimeError as exc:
            pytest.skip(f"Gaia TAP unavailable: {exc}")

        mask = tge_opt.exact_cone_mask_c_frame(
            hp.order2nside(REFERENCE_LEVEL),
            l_deg,
            b_deg,
            radius_deg,
        )
        regenerated_values = regenerated[mask]
        regenerated_values = regenerated_values[regenerated_values != hp.UNSEEN]
        reference_values = reference_zone[np.isfinite(reference_zone)]

        assert rows_seen > 0, f"Gaia TAP returned no rows for zone {zone_id}"
        assert rows_used > 0, f"No usable Gaia rows for zone {zone_id}"
        assert regenerated_values.size > 0, f"No regenerated values for zone {zone_id}"
        assert reference_values.size > 0, f"No reference values for zone {zone_id}"

        np.testing.assert_allclose(
            np.mean(regenerated_values),
            np.mean(reference_values),
            rtol=0.10,
            atol=0.01,
            err_msg=f"Gaia TAP and FITS means differ for Galactic RING zone {zone_id}",
        )
