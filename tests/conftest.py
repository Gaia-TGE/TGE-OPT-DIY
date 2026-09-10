"""Pytest fixtures for TGE tests."""

import csv
import gzip
from io import BytesIO
from pathlib import Path
import tempfile

import numpy as np
import pytest


@pytest.fixture
def tmp_csv_file():
    """Create a temporary CSV file with mock extinction data."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['healpix_level', 'healpix_id', 'a0', 'num_tracers_used'])
        writer.writeheader()
        # 4 points in level 6
        writer.writerow({'healpix_level': 6, 'healpix_id': 1000, 'a0': 0.5, 'num_tracers_used': 100})
        writer.writerow({'healpix_level': 6, 'healpix_id': 1000, 'a0': 0.6, 'num_tracers_used': 150})
        writer.writerow({'healpix_level': 6, 'healpix_id': 1001, 'a0': 0.4, 'num_tracers_used': 80})
        writer.writerow({'healpix_level': 6, 'healpix_id': 1001, 'a0': 0.45, 'num_tracers_used': 90})
        path = Path(f.name)
    yield path
    path.unlink()


@pytest.fixture
def tmp_csv_gz_file():
    """Create a temporary compressed CSV.GZ file with mock extinction data."""
    with tempfile.NamedTemporaryFile(suffix='.csv.gz', delete=False) as f:
        path = Path(f.name)
    
    with gzip.open(path, 'wt', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['healpix_level', 'healpix_id', 'a0', 'num_tracers_used'])
        writer.writeheader()
        writer.writerow({'healpix_level': 6, 'healpix_id': 2000, 'a0': 0.7, 'num_tracers_used': 200})
        writer.writerow({'healpix_level': 6, 'healpix_id': 2000, 'a0': 0.75, 'num_tracers_used': 210})
    yield path
    path.unlink()


@pytest.fixture
def tmp_corrupted_csv_file():
    """Create a temporary corrupted CSV file (non-integer level)."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['healpix_level', 'healpix_id', 'a0', 'num_tracers_used'])
        writer.writeheader()
        writer.writerow({'healpix_level': 'invalid', 'healpix_id': 1000, 'a0': 0.5, 'num_tracers_used': 100})
        path = Path(f.name)
    yield path
    path.unlink()


@pytest.fixture
def tmp_missing_columns_file():
    """Create a temporary CSV file missing required columns."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['level', 'id', 'value'])  # Wrong column names
        writer.writeheader()
        writer.writerow({'level': 6, 'id': 1000, 'value': 0.5})
        path = Path(f.name)
    yield path
    path.unlink()


@pytest.fixture
def tmp_output_dir():
    """Create a temporary directory for output files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)
