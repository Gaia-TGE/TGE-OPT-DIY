"""Compare Gaia TAP zone queries with the supplied level-9 FITS map."""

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


def load_reference_map() -> np.ndarray:
    """Load the reference map's compact level-4 zone rows."""
    with fits.open(FITS_FILE) as hdul:
        return np.asarray(hdul[1].data.field(0), dtype=np.float64)


def zone_cone(zone_id: int) -> tuple[float, float, float]:
    """Return the Galactic cone covering one fixed reference-map zone."""
    nside = hp.order2nside(ZONE_LEVEL)
    lon_c, lat_c = hp.pix2ang(nside, zone_id, nest=False, lonlat=True)
    radius_deg = np.degrees(hp.max_pixrad(nside))
    return float(lon_c), float(lat_c), float(radius_deg)


def test_fixed_zones_from_gaia_tap_match_reference_fits():
    """Query three fixed zones from Gaia TAP and compare them with the FITS map."""
    if not FITS_FILE.exists():
        pytest.skip(f"Reference FITS file not found: {FITS_FILE}")

    reference = load_reference_map()
    assert reference.shape == (hp.order2npix(ZONE_LEVEL), 4 ** (REFERENCE_LEVEL - ZONE_LEVEL))

    for zone_id in ZONE_IDS:
        l_deg, b_deg, radius_deg = zone_cone(zone_id)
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
        regenerated[~mask] = hp.UNSEEN
        valid = regenerated[regenerated != hp.UNSEEN]
        reference_zone = reference[zone_id]
        reference_zone = reference_zone[np.isfinite(reference_zone)]

        assert rows_seen > 0, f"Gaia TAP returned no rows for zone {zone_id}"
        assert rows_used > 0, f"No usable Gaia rows for zone {zone_id}"
        assert valid.size > 0, f"No regenerated pixels for zone {zone_id}"
        assert reference_zone.size > 0, f"No reference pixels for zone {zone_id}"

        np.testing.assert_allclose(
            np.mean(valid),
            np.mean(reference_zone),
            rtol=0.10,
            atol=0.01,
            err_msg=f"Gaia TAP and FITS zone means differ for zone {zone_id}",
        )