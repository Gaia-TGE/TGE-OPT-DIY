"""Tests for file I/O robustness (Point 2)."""

from pathlib import Path
import pytest
import importlib.util
import csv

# Load the script directly (filename has hyphens, can't use normal import)
script_path = Path(__file__).parent.parent / "tge-opt-diy.py"
spec = importlib.util.spec_from_file_location("tge_opt_diy", script_path)
tge_opt_diy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tge_opt_diy)

stream_local_chunks = tge_opt_diy.stream_local_chunks
open_text_input = tge_opt_diy.open_text_input
read_table_header = tge_opt_diy.read_table_header


class TestFileNotFound:
    """Test handling of missing files."""
    
    def test_missing_input_file(self):
        """Missing input file should raise FileNotFoundError with clear message."""
        missing_path = Path("/nonexistent/missing_file.csv")
        with pytest.raises(FileNotFoundError, match="Input file not found"):
            with open_text_input(missing_path, encoding="utf-8"):
                pass
    
    def test_missing_gzip_file(self):
        """Missing .gz file should raise FileNotFoundError."""
        missing_path = Path("/nonexistent/missing_file.csv.gz")
        with pytest.raises(FileNotFoundError, match="Input file not found"):
            with open_text_input(missing_path, encoding="utf-8"):
                pass


class TestCorruptedCSV:
    """Test handling of corrupted/malformed CSV files."""
    
    def test_non_integer_level_values(self, tmp_output_dir):
        """Non-integer level values should raise OSError (wrapped ValueError)."""
        # Create CSV with float level values (e.g., 6.5)
        path = tmp_output_dir / "float_levels.csv"
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=['healpix_level', 'healpix_id', 'a0', 'num_tracers_used'])
            writer.writeheader()
            writer.writerow({'healpix_level': 6.5, 'healpix_id': 1000, 'a0': 0.5, 'num_tracers_used': 100})
        
        with pytest.raises(OSError, match="non-integer healpix_level"):
            for _ in stream_local_chunks(
                path,
                level_col="healpix_level",
                id_col="healpix_id",
                value_col="a0",
                tracer_col="num_tracers_used",
                chunk_size=100,
                encoding="utf-8"
            ):
                pass
    
    def test_missing_required_columns(self, tmp_missing_columns_file):
        """Missing required columns should raise OSError (wrapped KeyError)."""
        with pytest.raises(OSError, match="Column 'healpix_level' not found"):
            for _ in stream_local_chunks(
                tmp_missing_columns_file,
                level_col="healpix_level",
                id_col="healpix_id",
                value_col="a0",
                tracer_col="num_tracers_used",
                chunk_size=100,
                encoding="utf-8"
            ):
                pass


class TestValidCSVs:
    """Test that valid CSV files are handled correctly."""
    
    def test_valid_plain_csv(self, tmp_csv_file):
        """Valid plain CSV file should stream without errors."""
        chunks = list(stream_local_chunks(
            tmp_csv_file,
            level_col="healpix_level",
            id_col="healpix_id",
            value_col="a0",
            tracer_col="num_tracers_used",
            chunk_size=100,
            encoding="utf-8"
        ))
        assert len(chunks) > 0
        levels, ids, vals, tracers = chunks[0]
        assert len(levels) > 0
        assert len(ids) == len(levels)
        assert len(vals) == len(levels)
        assert len(tracers) == len(levels)
    
    def test_valid_gzip_csv(self, tmp_csv_gz_file):
        """Valid gzip-compressed CSV file should stream without errors."""
        chunks = list(stream_local_chunks(
            tmp_csv_gz_file,
            level_col="healpix_level",
            id_col="healpix_id",
            value_col="a0",
            tracer_col="num_tracers_used",
            chunk_size=100,
            encoding="utf-8"
        ))
        assert len(chunks) > 0

    def test_status_filter_keeps_only_matching_rows(self, tmp_output_dir):
        """Optional status filtering should be applied before map construction."""
        path = tmp_output_dir / "status.csv"
        path.write_text(
            "healpix_level,healpix_id,a0,num_tracers_used,status\n"
            "6,1000,0.5,100,0\n"
            "6,1001,0.6,100,1\n",
            encoding="utf-8",
        )

        chunks = list(
            stream_local_chunks(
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


class TestCaseInsensitiveColumns:
    """Test that column names are case-insensitive."""
    
    def test_uppercase_column_names(self, tmp_csv_file):
        """Column name search should be case-insensitive."""
        chunks = list(stream_local_chunks(
            tmp_csv_file,
            level_col="HEALPIX_LEVEL",  # Different case
            id_col="HEALPIX_ID",
            value_col="A0",
            tracer_col="NUM_TRACERS_USED",
            chunk_size=100,
            encoding="utf-8"
        ))
        assert len(chunks) > 0
    
    def test_mixed_case_column_names(self, tmp_csv_file):
        """Mixed case column names should work."""
        chunks = list(stream_local_chunks(
            tmp_csv_file,
            level_col="HealPix_Level",
            id_col="HealPix_Id",
            value_col="a0",
            tracer_col="Num_Tracers_Used",
            chunk_size=100,
            encoding="utf-8"
        ))
        assert len(chunks) > 0


class TestEmptyHeaderHandling:
    """Test handling of malformed headers."""
    
    def test_file_with_only_comments(self, tmp_output_dir):
        """File with only comments and no header should raise ValueError."""
        path = tmp_output_dir / "comments_only.csv"
        with open(path, "w") as f:
            f.write("# This is a comment\n")
            f.write("# Another comment\n")
        
        with pytest.raises(ValueError, match="No CSV header line found"):
            with open(path) as stream:
                read_table_header(stream)
    
    def test_empty_file(self, tmp_output_dir):
        """Empty file should raise ValueError."""
        path = tmp_output_dir / "empty.csv"
        path.touch()
        
        with pytest.raises(ValueError, match="No CSV header line found"):
            with open(path) as stream:
                read_table_header(stream)
