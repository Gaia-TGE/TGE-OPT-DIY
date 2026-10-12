import csv
from pathlib import Path
import importlib.util

import pytest


SCRIPT_PATH = Path(__file__).parent.parent / "tge-opt-diy.py"
SPEC = importlib.util.spec_from_file_location("tge_opt_diy", SCRIPT_PATH)
tge_opt_diy = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tge_opt_diy)


def test_missing_input_file_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Input file not found"):
        with tge_opt_diy.open_text_input(tmp_path / "missing.csv", encoding="utf-8"):
            pass


def test_missing_gzip_file_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Input file not found"):
        with tge_opt_diy.open_text_input(tmp_path / "missing.csv.gz", encoding="utf-8"):
            pass


def test_non_integer_level_value_is_rejected(tmp_path):
    path = tmp_path / "float_levels.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["healpix_level", "healpix_id", "a0", "num_tracers_used"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "healpix_level": 6.5,
                "healpix_id": 1000,
                "a0": 0.5,
                "num_tracers_used": 100,
            }
        )

    with pytest.raises(OSError, match="non-integer healpix_level"):
        list(
            tge_opt_diy.stream_local_chunks(
                path,
                level_col="healpix_level",
                id_col="healpix_id",
                value_col="a0",
                tracer_col="num_tracers_used",
                chunk_size=100,
                encoding="utf-8",
            )
        )


def test_missing_required_column_is_reported(tmp_missing_columns_file):
    with pytest.raises(OSError, match="Column 'healpix_level' not found"):
        list(
            tge_opt_diy.stream_local_chunks(
                tmp_missing_columns_file,
                level_col="healpix_level",
                id_col="healpix_id",
                value_col="a0",
                tracer_col="num_tracers_used",
                chunk_size=100,
                encoding="utf-8",
            )
        )


def test_plain_csv_is_read(tmp_csv_file):
    chunks = list(
        tge_opt_diy.stream_local_chunks(
            tmp_csv_file,
            level_col="healpix_level",
            id_col="healpix_id",
            value_col="a0",
            tracer_col="num_tracers_used",
            chunk_size=100,
            encoding="utf-8",
        )
    )

    assert len(chunks) == 1
    levels, ids, values, tracers = chunks[0]
    assert len(levels) > 0
    assert len(ids) == len(values) == len(tracers) == len(levels)


def test_gzip_csv_is_read(tmp_csv_gz_file):
    chunks = list(
        tge_opt_diy.stream_local_chunks(
            tmp_csv_gz_file,
            level_col="healpix_level",
            id_col="healpix_id",
            value_col="a0",
            tracer_col="num_tracers_used",
            chunk_size=100,
            encoding="utf-8",
        )
    )

    assert len(chunks) == 1


def test_status_filter_keeps_only_matching_rows(tmp_path):
    path = tmp_path / "status.csv"
    path.write_text(
        "healpix_level,healpix_id,a0,num_tracers_used,status\n"
        "6,1000,0.5,100,0\n"
        "6,1001,0.6,100,1\n",
        encoding="utf-8",
    )

    chunks = list(
        tge_opt_diy.stream_local_chunks(
            path,
            level_col="healpix_level",
            id_col="healpix_id",
            value_col="a0",
            tracer_col="num_tracers_used",
            chunk_size=100,
            encoding="utf-8",
            status_col="status",
            status_value=0,
        )
    )

    assert len(chunks) == 1
    levels, ids, values, tracers = chunks[0]
    assert levels.tolist() == [6]
    assert ids.tolist() == [1000]
    assert values.tolist() == [0.5]
    assert tracers.tolist() == [100]


@pytest.mark.parametrize(
    "column_names",
    [
        ("HEALPIX_LEVEL", "HEALPIX_ID", "A0", "NUM_TRACERS_USED"),
        ("HealPix_Level", "HealPix_Id", "a0", "Num_Tracers_Used"),
    ],
)
def test_column_names_are_case_insensitive(tmp_csv_file, column_names):
    level, pixel_id, value, tracers = column_names
    chunks = list(
        tge_opt_diy.stream_local_chunks(
            tmp_csv_file,
            level_col=level,
            id_col=pixel_id,
            value_col=value,
            tracer_col=tracers,
            chunk_size=100,
            encoding="utf-8",
        )
    )

    assert len(chunks) == 1


def test_file_with_only_comments_has_no_header(tmp_path):
    path = tmp_path / "comments_only.csv"
    path.write_text("# This is a comment\n# Another comment\n", encoding="utf-8")

    with pytest.raises(ValueError, match="No CSV header line found"):
        with path.open(encoding="utf-8") as stream:
            tge_opt_diy.read_table_header(stream)


def test_empty_file_has_no_header(tmp_path):
    path = tmp_path / "empty.csv"
    path.touch()

    with pytest.raises(ValueError, match="No CSV header line found"):
        with path.open(encoding="utf-8") as stream:
            tge_opt_diy.read_table_header(stream)
