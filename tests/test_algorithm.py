from pathlib import Path
import importlib.util

import healpy as hp
import numpy as np
import pytest


SCRIPT_PATH = Path(__file__).parent.parent / "tge-opt-diy.py"
SPEC = importlib.util.spec_from_file_location("tge_opt_diy", SCRIPT_PATH)
tge_opt_diy = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tge_opt_diy)


def row_chunk(levels, ids, values, tracers):
    return (
        np.array(levels, dtype=np.int64),
        np.array(ids, dtype=np.int64),
        np.array(values, dtype=np.float64),
        np.array(tracers, dtype=np.float64),
    )


def test_one_pixel_is_filled():
    rows = [
        row_chunk(
            [6, 6, 6, 6],
            [1000, 1000, 1000, 1000],
            [0.5, 0.6, 0.55, 0.65],
            [100, 150, 120, 130],
        )
    ]

    result, rows_seen, rows_used = tge_opt_diy.build_map_from_rows(
        rows, max_level=6, min_tracers=50
    )

    assert rows_seen == 4
    assert rows_used == 4
    assert len(result) == hp.order2npix(6)
    assert result[1000] != hp.UNSEEN
    assert 0.5 <= result[1000] <= 0.65


def test_pixels_at_the_same_level_are_filled_independently():
    rows = [
        row_chunk(
            [6, 6, 6, 6],
            [1000, 1000, 1001, 1001],
            [0.5, 0.6, 0.4, 0.45],
            [100, 150, 80, 90],
        )
    ]

    result, rows_seen, rows_used = tge_opt_diy.build_map_from_rows(
        rows, max_level=6, min_tracers=50
    )

    assert rows_seen == 4
    assert rows_used == 4
    assert result[1000] != hp.UNSEEN
    assert result[1001] != hp.UNSEEN
    assert 0.5 <= result[1000] <= 0.6
    assert 0.4 <= result[1001] <= 0.45


@pytest.mark.parametrize("max_level", [6, 7, 8])
def test_output_map_size_matches_max_level(max_level):
    rows = [row_chunk([6], [1000], [0.5], [100])]

    result, _, _ = tge_opt_diy.build_map_from_rows(
        rows, max_level=max_level, min_tracers=50
    )

    assert len(result) == hp.order2npix(max_level)


def test_low_tracer_children_do_not_replace_parent_pixel():
    rows = [
        row_chunk([6], [1000], [0.3], [10]),
        row_chunk(
            [7, 7, 7, 7],
            [4000, 4001, 4002, 4003],
            [0.5, 0.6, 0.7, 0.8],
            [10, 10, 10, 10],
        ),
    ]

    result, rows_seen, rows_used = tge_opt_diy.build_map_from_rows(
        rows, max_level=7, min_tracers=50
    )

    assert rows_seen == 5
    assert rows_used == 5
    np.testing.assert_array_equal(result[4000:4004], [0.3, 0.3, 0.3, 0.3])


def test_processing_in_chunks_matches_processing_all_at_once():
    all_rows = row_chunk(
        [6, 6, 6, 6, 6, 6],
        [1000, 1000, 1001, 1001, 1002, 1002],
        [0.5, 0.6, 0.4, 0.45, 0.7, 0.65],
        [100, 150, 80, 90, 120, 110],
    )
    first_half = row_chunk(
        [6, 6, 6],
        [1000, 1000, 1001],
        [0.5, 0.6, 0.4],
        [100, 150, 80],
    )
    second_half = row_chunk(
        [6, 6, 6],
        [1001, 1002, 1002],
        [0.45, 0.7, 0.65],
        [90, 120, 110],
    )

    one_map, _, _ = tge_opt_diy.build_map_from_rows(
        [all_rows], max_level=6, min_tracers=50
    )
    chunked_map, _, _ = tge_opt_diy.build_map_from_rows(
        [first_half, second_half], max_level=6, min_tracers=50
    )

    np.testing.assert_array_equal(one_map, chunked_map)


def test_map_can_be_written_and_read_as_fits(tmp_path):
    rows = [row_chunk([6, 6], [1000, 1001], [0.5, 0.6], [100, 150])]
    result, _, _ = tge_opt_diy.build_map_from_rows(
        rows, max_level=6, min_tracers=50
    )
    output_path = tmp_path / "test_output.fits"

    hp.write_map(output_path, result, overwrite=True)
    saved_map = hp.read_map(output_path)

    assert output_path.is_file()
    np.testing.assert_array_equal(result, saved_map)
