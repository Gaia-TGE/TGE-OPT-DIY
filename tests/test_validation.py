"""Tests for argument validation (Point 1)."""

import argparse
from pathlib import Path
import pytest
import importlib.util

# Load the script directly (filename has hyphens, can't use normal import)
script_path = Path(__file__).parent.parent / "tge-opt-diy.py"
spec = importlib.util.spec_from_file_location("tge_opt_diy", script_path)
tge_opt_diy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tge_opt_diy)

validate_args = tge_opt_diy.validate_args
MIN_LEVEL = tge_opt_diy.MIN_LEVEL
MAX_REMOTE_RADIUS_DEG = tge_opt_diy.MAX_REMOTE_RADIUS_DEG


class TestModeSelection:
    """Test that local and remote modes are mutually exclusive."""
    
    def test_local_mode_valid(self, tmp_csv_file, tmp_output_dir):
        """Local mode should require --input, not cone args."""
        args = argparse.Namespace(
            input=tmp_csv_file,
            l=None, b=None, rad=None,
            output=tmp_output_dir / "map.fits",
            max_level=8,
            min_tracers=50.0,
            chunk_size=1000,
            query_batch_size=100,
            encoding="utf-8",
            value_column="a0",
            tracer_column="num_tracers_used",
            id_column="healpix_id",
            level_column="healpix_level",
            tap_url="https://gea.esac.esa.int/tap-server/tap/sync",
            gaia_table="gaiadr3.total_galactic_extinction_map"
        )
        validate_args(args)  # Should not raise

    def test_status_filter_requires_column_and_value(self, tmp_csv_file, tmp_output_dir):
        args = argparse.Namespace(
            input=tmp_csv_file,
            l=None, b=None, rad=None,
            output=tmp_output_dir / "map.fits",
            max_level=8,
            min_tracers=50.0,
            chunk_size=1000,
            query_batch_size=100,
            encoding="utf-8",
            value_column="a0",
            tracer_column="num_tracers_used",
            id_column="healpix_id",
            level_column="healpix_level",
            status_column="status",
            status_value=None,
            tap_url="https://gea.esac.esa.int/tap-server/tap/sync",
            gaia_table="gaiadr3.total_galactic_extinction_map"
        )
        with pytest.raises(ValueError, match="--status-column and --status-value"):
            validate_args(args)

    def test_status_filter_is_local_only(self, tmp_output_dir):
        args = argparse.Namespace(
            input=None,
            l=180.0, b=30.0, rad=10.0,
            output=tmp_output_dir / "map.fits",
            max_level=8,
            min_tracers=50.0,
            chunk_size=1000,
            query_batch_size=100,
            encoding="utf-8",
            value_column="a0",
            tracer_column="num_tracers_used",
            id_column="healpix_id",
            level_column="healpix_level",
            status_column="status",
            status_value=0,
            tap_url="https://gea.esac.esa.int/tap-server/tap/sync",
            gaia_table="gaiadr3.total_galactic_extinction_map"
        )
        with pytest.raises(ValueError, match="only be used with local --input"):
            validate_args(args)
    
    def test_remote_mode_valid(self, tmp_output_dir):
        """Remote mode should require --l, --b, --rad, not --input."""
        args = argparse.Namespace(
            input=None,
            l=180.0, b=30.0, rad=10.0,
            output=tmp_output_dir / "map.fits",
            max_level=8,
            min_tracers=50.0,
            chunk_size=1000,
            query_batch_size=100,
            encoding="utf-8",
            value_column="a0",
            tracer_column="num_tracers_used",
            id_column="healpix_id",
            level_column="healpix_level",
            tap_url="https://gea.esac.esa.int/tap-server/tap/sync",
            gaia_table="gaiadr3.total_galactic_extinction_map"
        )
        validate_args(args)  # Should not raise
    
    def test_both_modes_specified_fails(self, tmp_csv_file, tmp_output_dir):
        """Specifying both --input and cone args should raise."""
        args = argparse.Namespace(
            input=tmp_csv_file,
            l=180.0, b=30.0, rad=10.0,
            output=tmp_output_dir / "map.fits",
            max_level=8,
            min_tracers=50.0,
            chunk_size=1000,
            query_batch_size=100,
            encoding="utf-8",
            value_column="a0",
            tracer_column="num_tracers_used",
            id_column="healpix_id",
            level_column="healpix_level",
            tap_url="https://gea.esac.esa.int/tap-server/tap/sync",
            gaia_table="gaiadr3.total_galactic_extinction_map"
        )
        with pytest.raises(ValueError, match="Use either local --input or Gaia cone"):
            validate_args(args)
    
    def test_neither_mode_specified_fails(self, tmp_output_dir):
        """Specifying neither mode should raise."""
        args = argparse.Namespace(
            input=None,
            l=None, b=None, rad=None,
            output=tmp_output_dir / "map.fits",
            max_level=8,
            min_tracers=50.0,
            chunk_size=1000,
            query_batch_size=100,
            encoding="utf-8",
            value_column="a0",
            tracer_column="num_tracers_used",
            id_column="healpix_id",
            level_column="healpix_level",
            tap_url="https://gea.esac.esa.int/tap-server/tap/sync",
            gaia_table="gaiadr3.total_galactic_extinction_map"
        )
        with pytest.raises(ValueError, match="Provide either --input"):
            validate_args(args)
    
    def test_partial_cone_args_fails(self, tmp_output_dir):
        """Providing only some of --l, --b, --rad should raise."""
        args = argparse.Namespace(
            input=None,
            l=180.0, b=30.0, rad=None,  # Missing rad
            output=tmp_output_dir / "map.fits",
            max_level=8,
            min_tracers=50.0,
            chunk_size=1000,
            query_batch_size=100,
            encoding="utf-8",
            value_column="a0",
            tracer_column="num_tracers_used",
            id_column="healpix_id",
            level_column="healpix_level",
            tap_url="https://gea.esac.esa.int/tap-server/tap/sync",
            gaia_table="gaiadr3.total_galactic_extinction_map"
        )
        with pytest.raises(ValueError, match="--l, --b, and --rad must be provided together"):
            validate_args(args)


class TestMaxLevel:
    """Test max-level constraint."""
    
    def test_max_level_too_low(self, tmp_csv_file, tmp_output_dir):
        """max-level < 6 should raise."""
        args = argparse.Namespace(
            input=tmp_csv_file,
            l=None, b=None, rad=None,
            output=tmp_output_dir / "map.fits",
            max_level=MIN_LEVEL - 1,
            min_tracers=50.0,
            chunk_size=1000,
            query_batch_size=100,
            encoding="utf-8",
            value_column="a0",
            tracer_column="num_tracers_used",
            id_column="healpix_id",
            level_column="healpix_level",
            tap_url="https://gea.esac.esa.int/tap-server/tap/sync",
            gaia_table="gaiadr3.total_galactic_extinction_map"
        )
        with pytest.raises(ValueError, match=f"max-level must be >= {MIN_LEVEL}"):
            validate_args(args)


class TestChunkSize:
    """Test chunk-size and query-batch-size constraints."""
    
    def test_chunk_size_zero_fails(self, tmp_csv_file, tmp_output_dir):
        """chunk-size < 1 should raise."""
        args = argparse.Namespace(
            input=tmp_csv_file,
            l=None, b=None, rad=None,
            output=tmp_output_dir / "map.fits",
            max_level=8,
            min_tracers=50.0,
            chunk_size=0,
            query_batch_size=100,
            encoding="utf-8",
            value_column="a0",
            tracer_column="num_tracers_used",
            id_column="healpix_id",
            level_column="healpix_level",
            tap_url="https://gea.esac.esa.int/tap-server/tap/sync",
            gaia_table="gaiadr3.total_galactic_extinction_map"
        )
        with pytest.raises(ValueError, match="chunk-size must be >= 1"):
            validate_args(args)
    
    def test_query_batch_size_zero_fails(self, tmp_output_dir):
        """query-batch-size < 1 should raise."""
        args = argparse.Namespace(
            input=None,
            l=180.0, b=30.0, rad=10.0,
            output=tmp_output_dir / "map.fits",
            max_level=8,
            min_tracers=50.0,
            chunk_size=1000,
            query_batch_size=0,
            encoding="utf-8",
            value_column="a0",
            tracer_column="num_tracers_used",
            id_column="healpix_id",
            level_column="healpix_level",
            tap_url="https://gea.esac.esa.int/tap-server/tap/sync",
            gaia_table="gaiadr3.total_galactic_extinction_map"
        )
        with pytest.raises(ValueError, match="query-batch-size must be >= 1"):
            validate_args(args)


class TestRadius:
    """Test radius constraints for remote mode."""
    
    def test_radius_zero_fails(self, tmp_output_dir):
        """rad <= 0 should raise."""
        args = argparse.Namespace(
            input=None,
            l=180.0, b=30.0, rad=0.0,
            output=tmp_output_dir / "map.fits",
            max_level=8,
            min_tracers=50.0,
            chunk_size=1000,
            query_batch_size=100,
            encoding="utf-8",
            value_column="a0",
            tracer_column="num_tracers_used",
            id_column="healpix_id",
            level_column="healpix_level",
            tap_url="https://gea.esac.esa.int/tap-server/tap/sync",
            gaia_table="gaiadr3.total_galactic_extinction_map"
        )
        with pytest.raises(ValueError, match="rad must be > 0"):
            validate_args(args)
    
    def test_radius_exceeds_limit_fails(self, tmp_output_dir):
        """rad > MAX_REMOTE_RADIUS_DEG should raise."""
        args = argparse.Namespace(
            input=None,
            l=180.0, b=30.0, rad=MAX_REMOTE_RADIUS_DEG + 1,
            output=tmp_output_dir / "map.fits",
            max_level=8,
            min_tracers=50.0,
            chunk_size=1000,
            query_batch_size=100,
            encoding="utf-8",
            value_column="a0",
            tracer_column="num_tracers_used",
            id_column="healpix_id",
            level_column="healpix_level",
            tap_url="https://gea.esac.esa.int/tap-server/tap/sync",
            gaia_table="gaiadr3.total_galactic_extinction_map"
        )
        with pytest.raises(ValueError, match="exceeds remote-mode hard limit"):
            validate_args(args)
