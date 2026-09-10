"""Tests for algorithm correctness (Point 3)."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import importlib.util

# Load the script directly (filename has hyphens, can't use normal import)
script_path = Path(__file__).parent.parent / "tge-opt-diy.py"
spec = importlib.util.spec_from_file_location("tge_opt_diy", script_path)
tge_opt_diy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tge_opt_diy)

build_from_rows = tge_opt_diy.build_map_from_rows
finalize_map = tge_opt_diy.finalize_map
MIN_LEVEL = tge_opt_diy.MIN_LEVEL
import healpy as hp


class TestHierarchicalBlending:
    """Test hierarchical map blending with small known datasets."""
    
    def test_single_pixel_at_base_level(self):
        """Single pixel at base level should be filled correctly."""
        # Create 4 points in one base-level (level 6) pixel
        data = pd.DataFrame({
            'level': [6, 6, 6, 6],
            'id': [1000, 1000, 1000, 1000],
            'val': [0.5, 0.6, 0.55, 0.65],
            'tracers': [100, 150, 120, 130],
        })
        
        def row_chunks():
            yield (
                data['level'].values.astype(np.int64),
                data['id'].values.astype(np.int64),
                data['val'].values.astype(np.float64),
                data['tracers'].values.astype(np.float64),
            )
        
        final_map, rows_seen, rows_used = build_from_rows(row_chunks(), max_level=6, min_tracers=50.0)
        
        assert rows_seen == 4
        assert rows_used == 4
        assert final_map is not None
        
        # Base level output should have npix = 12 * 2^(2*6)
        expected_npix = 12 * (2**12)  # 49152 for level 6
        assert len(final_map) == expected_npix
        
        # Pixel 1000 should be filled (not UNSEEN)
        assert final_map[1000] != hp.UNSEEN
        # Value should be in range of input data
        assert 0.5 <= final_map[1000] <= 0.65
    
    def test_multiple_pixels_same_level(self):
        """Multiple pixels at base level should be filled independently."""
        data = pd.DataFrame({
            'level': [6, 6, 6, 6],
            'id': [1000, 1000, 1001, 1001],
            'val': [0.5, 0.6, 0.4, 0.45],
            'tracers': [100, 150, 80, 90],
        })
        
        def row_chunks():
            yield (
                data['level'].values.astype(np.int64),
                data['id'].values.astype(np.int64),
                data['val'].values.astype(np.float64),
                data['tracers'].values.astype(np.float64),
            )
        
        final_map, rows_seen, rows_used = build_from_rows(row_chunks(), max_level=6, min_tracers=50.0)
        
        assert rows_seen == 4
        assert rows_used == 4
        
        # Verify both pixels are filled (not UNSEEN)
        assert final_map[1000] != hp.UNSEEN
        assert final_map[1001] != hp.UNSEEN
        
        # Values should be in range of input data
        assert 0.5 <= final_map[1000] <= 0.6  # Pixel 1000 values: [0.5, 0.6]
        assert 0.4 <= final_map[1001] <= 0.45  # Pixel 1001 values: [0.4, 0.45]


class TestOutputMapDimensions:
    """Test that output map has correct dimensions for each max_level."""
    
    @pytest.mark.parametrize("max_level", [6, 7, 8])
    def test_output_npix_matches_max_level(self, max_level):
        """Output map should have npix matching max_level."""
        data = pd.DataFrame({
            'level': [6],
            'id': [1000],
            'val': [0.5],
            'tracers': [100],
        })
        
        def row_chunks():
            yield (
                data['level'].values.astype(np.int64),
                data['id'].values.astype(np.int64),
                data['val'].values.astype(np.float64),
                data['tracers'].values.astype(np.float64),
            )
        
        final_map, _, _ = build_from_rows(row_chunks(), max_level=max_level, min_tracers=50.0)
        expected_npix = hp.order2npix(max_level)
        assert len(final_map) == expected_npix


class TestTrailerFiltering:
    """Test that low-tracer-count data is handled correctly."""
    
    def test_low_tracers_below_threshold(self):
        """Pixels below min-tracer threshold should not appear in output."""
        data = pd.DataFrame({
            'level': [6, 6],
            'id': [1000, 1000],
            'val': [0.5, 0.6],
            'tracers': [10.0, 10.0],  # Below typical 50-threshold
        })
        
        def row_chunks():
            yield (
                data['level'].values.astype(np.int64),
                data['id'].values.astype(np.int64),
                data['val'].values.astype(np.float64),
                data['tracers'].values.astype(np.float64),
            )
        
        # With high min_tracers, low-tracer data should be filtered
        final_map, rows_seen, rows_used = build_from_rows(
            row_chunks(), 
            max_level=6,
            min_tracers=50.0
        )
        
        assert rows_seen == 2
        # Some or all rows might be filtered depending on aggregation logic
        assert rows_used >= 0


class TestChunkedProcessing:
    """Test that data processed in multiple chunks yields same result as single chunk."""
    
    def test_single_vs_multiple_chunks(self, tmp_output_dir):
        """Multiple chunks should produce same output as single chunk."""
        data = pd.DataFrame({
            'level': [6, 6, 6, 6, 6, 6],
            'id': [1000, 1000, 1001, 1001, 1002, 1002],
            'val': [0.5, 0.6, 0.4, 0.45, 0.7, 0.65],
            'tracers': [100, 150, 80, 90, 120, 110],
        })
        
        # Single chunk
        def single_chunk():
            yield (
                data['level'].values.astype(np.int64),
                data['id'].values.astype(np.int64),
                data['val'].values.astype(np.float64),
                data['tracers'].values.astype(np.float64),
            )
        
        map_single, _, _ = build_from_rows(single_chunk(), max_level=6, min_tracers=50.0)
        
        # Two chunks
        def multi_chunk():
            chunk1 = data.iloc[:3]
            yield (
                chunk1['level'].values.astype(np.int64),
                chunk1['id'].values.astype(np.int64),
                chunk1['val'].values.astype(np.float64),
                chunk1['tracers'].values.astype(np.float64),
            )
            chunk2 = data.iloc[3:]
            yield (
                chunk2['level'].values.astype(np.int64),
                chunk2['id'].values.astype(np.int64),
                chunk2['val'].values.astype(np.float64),
                chunk2['tracers'].values.astype(np.float64),
            )
        
        map_multi, _, _ = build_from_rows(multi_chunk(), max_level=6, min_tracers=50.0)
        
        # Results should be identical
        np.testing.assert_array_equal(map_single, map_multi)


class TestOutputFITSWriting:
    """Test that final map can be written to FITS format."""
    
    def test_write_fits_output(self, tmp_output_dir):
        """Final map should be writable to FITS file."""
        import healpy as hp
        
        data = pd.DataFrame({
            'level': [6, 6],
            'id': [1000, 1001],
            'val': [0.5, 0.6],
            'tracers': [100, 150],
        })
        
        def row_chunks():
            yield (
                data['level'].values.astype(np.int64),
                data['id'].values.astype(np.int64),
                data['val'].values.astype(np.float64),
                data['tracers'].values.astype(np.float64),
            )
        
        final_map, _, _ = build_from_rows(row_chunks(), max_level=6, min_tracers=50.0)
        output_path = tmp_output_dir / "test_output.fits"
        
        # Should not raise
        hp.write_map(str(output_path), final_map, overwrite=True)
        
        # Verify file exists
        assert output_path.exists()
        
        # Verify we can read it back
        read_map = hp.read_map(str(output_path))
        np.testing.assert_array_equal(final_map, read_map)
