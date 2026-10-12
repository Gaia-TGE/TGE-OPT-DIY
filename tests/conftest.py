"""Shared test fixtures."""

import gzip
from pathlib import Path

import pytest


@pytest.fixture
def tmp_csv_file(tmp_path):
    path = tmp_path / "input.csv"
    path.write_text(
        "healpix_level,healpix_id,a0,num_tracers_used\n"
        "6,1000,0.5,100\n"
        "6,1000,0.6,150\n"
        "6,1001,0.4,80\n"
        "6,1001,0.45,90\n",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def tmp_csv_gz_file(tmp_path):
    path = tmp_path / "input.csv.gz"
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        stream.write(
            "healpix_level,healpix_id,a0,num_tracers_used\n"
            "6,2000,0.7,200\n"
            "6,2000,0.75,210\n"
        )
    return path


@pytest.fixture
def tmp_missing_columns_file(tmp_path):
    path = tmp_path / "missing_columns.csv"
    path.write_text("level,id,value\n6,1000,0.5\n", encoding="utf-8")
    return path
