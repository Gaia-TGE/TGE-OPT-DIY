#!/usr/bin/env python3
"""Build a variable-resolution HEALPix map from local CSV/GZ or Gaia TAP.

Local mode streams a large CSV or CSV.GZ file in chunks and only reads the
columns needed for map construction.

Remote mode accepts a Galactic cone (l, b, radius) and queries
gaiadr3.total_galactic_extinction_map through the Gaia TAP sync endpoint.
The cone query is buffered by roughly one max-resolution pixel so boundary
pixels can still be refined, then the final map is masked back to the exact
cone.

The hierarchical logic is the same in both modes:
1. Fill the output map using level 6 values.
2. For each finer level L (7..max), accept child pixels that meet the tracer
   threshold.
3. Replace the corresponding output region only when all four children of a
   parent (in nested indexing) are accepted.
"""

from __future__ import annotations

import argparse
import csv
import gzip
from io import BytesIO
from pathlib import Path
from typing import Iterable, Iterator, TextIO
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import healpy as hp
import numpy as np
import pandas as pd
from astropy.table import Table


# Constants defining the hierarchical map structure and defaults
MIN_LEVEL = 6  # Coarsest resolution level (HEALPix order 6 = 12,288 pixels)
DEFAULT_CHUNK_SIZE = 1_000_000  # How many CSV rows to process at once (memory control)
DEFAULT_QUERY_BATCH_SIZE = 2_000  # How many HEALPix IDs to query from Gaia per request
DEFAULT_VALUE_COLUMN = "a0"  # Extinction value column name
DEFAULT_TRACER_COLUMN = "num_tracers_used"  # Number of data points contributing to each pixel
DEFAULT_ID_COLUMN = "healpix_id"  # HEALPix pixel ID column
DEFAULT_LEVEL_COLUMN = "healpix_level"  # HEALPix resolution level column
DEFAULT_TAP_URL = "https://gea.esac.esa.int/tap-server/tap/sync"  # Gaia TAP sync endpoint
DEFAULT_GAIA_TABLE = "gaiadr3.total_galactic_extinction_map"  # Gaia table name
MAX_REMOTE_RADIUS_DEG = 30.0  # Hard limit for cone queries (prevents runaway Gaia requests)


def parse_args() -> argparse.Namespace:
    """Parse and return command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Create a variable-resolution HEALPix map from a local CSV/CSV.GZ file "
            "or by querying the Gaia archive for a Galactic cone."
        )
    )
    parser.add_argument("--input", type=Path, help="Local CSV or CSV.GZ file.")
    parser.add_argument("--l", type=float, help="Galactic longitude in degrees.")
    parser.add_argument("--b", type=float, help="Galactic latitude in degrees.")
    parser.add_argument(
        "--rad",
        type=float,
        help=f"Cone radius in degrees (remote mode hard limit: {MAX_REMOTE_RADIUS_DEG:g}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output FITS file path for the final map.",
    )
    parser.add_argument(
        "--max-level",
        type=int,
        required=True,
        help="Maximum HEALPix level for the final output map.",
    )
    parser.add_argument(
        "--min-tracers",
        type=float,
        required=True,
        help="Minimum tracer count required for a child pixel to be considered valid.",
    )
    parser.add_argument(
        "--value-column",
        default=DEFAULT_VALUE_COLUMN,
        help=f"Column name used as the map value (default: {DEFAULT_VALUE_COLUMN}).",
    )
    parser.add_argument(
        "--tracer-column",
        default=DEFAULT_TRACER_COLUMN,
        help=f"Tracer-count column name (default: {DEFAULT_TRACER_COLUMN}).",
    )
    parser.add_argument(
        "--id-column",
        default=DEFAULT_ID_COLUMN,
        help=f"HEALPix id column name (default: {DEFAULT_ID_COLUMN}).",
    )
    parser.add_argument(
        "--level-column",
        default=DEFAULT_LEVEL_COLUMN,
        help=f"HEALPix level column name (default: {DEFAULT_LEVEL_COLUMN}).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Rows per chunk when streaming a local input file (default: {DEFAULT_CHUNK_SIZE}).",
    )
    parser.add_argument(
        "--query-batch-size",
        type=int,
        default=DEFAULT_QUERY_BATCH_SIZE,
        help=f"Number of HEALPix ids per Gaia TAP request (default: {DEFAULT_QUERY_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--encoding",
        default="utf-8",
        help="Text encoding used to read local input files (default: utf-8).",
    )
    parser.add_argument(
        "--tap-url",
        default=DEFAULT_TAP_URL,
        help=f"Gaia TAP sync endpoint (default: {DEFAULT_TAP_URL}).",
    )
    parser.add_argument(
        "--gaia-table",
        default=DEFAULT_GAIA_TABLE,
        help=f"Gaia archive table name (default: {DEFAULT_GAIA_TABLE}).",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    """Validate command-line arguments for consistency and correctness.
    
    Checks:
    - Cone mode (--l, --b, --rad) is all-or-nothing (can't mix with --input)
    - Local mode (--input) can't coexist with cone mode
    - max_level is at least MIN_LEVEL
    - Chunk sizes and batch sizes are positive
    - Radius is positive and within MAX_REMOTE_RADIUS_DEG
    """
    # Determine if user is attempting remote (cone) mode
    use_cone = any(value is not None for value in (args.l, args.b, args.rad))
    
    # Cone mode requires all three parameters
    if use_cone and not all(value is not None for value in (args.l, args.b, args.rad)):
        raise ValueError("--l, --b, and --rad must be provided together")
    
    # Must use exactly one mode: either local --input or remote cone args
    if not use_cone and args.input is None:
        raise ValueError("Provide either --input for local mode or --l/--b/--rad for Gaia mode")
    if use_cone and args.input is not None:
        raise ValueError("Use either local --input or Gaia cone arguments, not both")
    
    # HEALPix resolution level must be at least MIN_LEVEL
    if args.max_level < MIN_LEVEL:
        raise ValueError(f"max-level must be >= {MIN_LEVEL}")
    
    # Chunk size must allow at least one row per chunk
    if args.chunk_size < 1:
        raise ValueError("chunk-size must be >= 1")
    
    # Query batch size must allow at least one ID per batch
    if args.query_batch_size < 1:
        raise ValueError("query-batch-size must be >= 1")
    
    # Radius must be positive if provided
    if args.rad is not None and args.rad <= 0:
        raise ValueError("rad must be > 0")
    
    # Enforce hard limit on remote cone radius (prevents huge Gaia queries)
    if args.rad is not None and args.rad > MAX_REMOTE_RADIUS_DEG:
        raise ValueError(
            f"rad={args.rad:g} exceeds remote-mode hard limit of {MAX_REMOTE_RADIUS_DEG:g} deg"
        )


def open_text_input(path: Path, encoding: str) -> TextIO:
    """Open a text file, handling both plain and gzip-compressed formats.
    
    Args:
        path: File path (may end in .gz)
        encoding: Text encoding (e.g., 'utf-8')
    
    Returns:
        Open file object in text mode
        
    Notes:
        - errors='replace' silently replaces unparseable characters (graceful failure)
        - newline='' prevents pandas from mishandling line endings across OS boundaries
    """
    if path.suffix == ".gz":
        # Open gzip file in text mode, replacing bad characters instead of crashing
        return gzip.open(path, "rt", encoding=encoding, errors="replace", newline="")
    # Open plain text file, replacing bad characters
    return path.open("r", encoding=encoding, errors="replace", newline="")


def parse_csv_header_line(line: str) -> list[str]:
    """Parse a single CSV header line into column names, stripping whitespace.
    
    Uses csv.reader for proper handling of quoted columns and delimiters.
    """
    # csv.reader parses the line; [0] gets the first (only) row; strip removes whitespace
    return [cell.strip() for cell in next(csv.reader([line]))]


def read_table_header(stream: TextIO) -> list[str]:
    """Find and parse the CSV header line, skipping empty lines and comments.
    
    Reads from stream until a non-comment, non-empty line is found.
    Comment lines start with '#'.
    
    Raises:
        ValueError: If no header line is found after scanning entire stream
    """
    for line in stream:
        stripped = line.strip()
        # Skip empty lines
        if not stripped:
            continue
        # Skip comment lines (start with #)
        if stripped.startswith("#"):
            continue
        # This is the header line; parse and return
        return parse_csv_header_line(line)
    
    # Reached end of stream without finding a header
    raise ValueError("No CSV header line found after comment block")


def find_col(cols: list[str], name: str) -> str:
    """Find a column name in a list, case-insensitive.
    
    Returns the actual column name from the list (preserving original case).
    Raises KeyError if not found.
    
    This allows users to specify --value-column="A0" even if the file has "a0".
    """
    # Create lowercase->actual mapping for case-insensitive lookup
    folded = {col.casefold(): col for col in cols}
    key = name.casefold()
    
    if key not in folded:
        raise KeyError(f"Column '{name}' not found. Available: {cols}")
    
    return folded[key]


def stream_local_chunks(
    path: Path,
    level_col: str,
    id_col: str,
    value_col: str,
    tracer_col: str,
    chunk_size: int,
    encoding: str,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Stream CSV/GZ file in chunks, yielding (levels, ids, values, tracers) tuples.
    
    This generator-based approach prevents loading the entire file into memory.
    Only the four required columns are read (usecols parameter).
    
    Yields:
        (levels, ids, values, tracers) as numpy arrays, one chunk per iteration
        
    Raises:
        ValueError: If non-integer level or ID values are found (data quality check)
        KeyError: If required columns don't exist (case-insensitive lookup)
    """
    with open_text_input(path, encoding=encoding) as stream:
        # Find the header and resolve case-insensitive column names
        cols = read_table_header(stream)
        level_col = find_col(cols, level_col)
        id_col = find_col(cols, id_col)
        value_col = find_col(cols, value_col)
        tracer_col = find_col(cols, tracer_col)

        # Use pandas read_csv with chunksize to stream data
        # low_memory=False prevents dtype inference issues across chunks
        reader = pd.read_csv(
            stream,
            sep=",",
            comment="#",
            header=None,  # We already read the header manually
            names=cols,
            usecols=[level_col, id_col, value_col, tracer_col],
            chunksize=chunk_size,
            low_memory=False,
        )

        for df in reader:
            # Convert columns to numpy arrays as floats (even integers, for NaN detection)
            levels = pd.to_numeric(df[level_col], errors="coerce").to_numpy()
            ids = pd.to_numeric(df[id_col], errors="coerce").to_numpy()
            vals = pd.to_numeric(df[value_col], errors="coerce").to_numpy()
            tracers = pd.to_numeric(df[tracer_col], errors="coerce").to_numpy()

            # Find rows with valid level and id (both finite; NaN from coerce = invalid)
            rows_ok = np.isfinite(levels) & np.isfinite(ids)
            if not np.any(rows_ok):
                # Skip this chunk if all rows are invalid
                continue

            # Filter out invalid rows
            levels = levels[rows_ok]
            ids = ids[rows_ok]
            vals = vals[rows_ok]
            tracers = tracers[rows_ok]

            # Validate that levels and IDs are integers (no 3.5 as a level, etc.)
            level_int = levels.astype(np.int64)
            id_int = ids.astype(np.int64)
            # Check if original float values equal their integer equivalents
            integral = (levels == level_int) & (ids == id_int)
            if not np.all(integral):
                # Data quality issue: report examples and fail
                bad_levels = levels[~integral][:5].tolist()
                bad_ids = ids[~integral][:5].tolist()
                raise ValueError(
                    "Found non-integer healpix_level or healpix_id values. "
                    f"Example levels: {bad_levels}, example ids: {bad_ids}"
                )

            # Yield this chunk's data as integer arrays
            yield level_int, id_int, vals, tracers


def cone_center_c_frame(l_deg: float, b_deg: float) -> tuple[float, float]:
    """Convert Galactic coordinates (l, b) to celestial frame (theta, phi).
    
    Galactic frame: longitude l, latitude b
    Celestial frame: spherical coordinates theta (polar angle), phi (azimuth)
    
    Uses healpy's Rotator to handle the coordinate system transformation.
    
    Returns:
        (theta_c, phi_c) in celestial frame
    """
    # Create a rotator that transforms Galactic -> Celestial coordinates
    rot = hp.Rotator(coord=["G", "C"])
    
    # Convert Galactic (l, b) to spherical coordinates
    # Note: HEALPix uses theta = 90 - latitude convention
    theta_g = np.radians(90.0 - b_deg)
    phi_g = np.radians(l_deg)
    
    # Apply rotation to get celestial frame
    theta_c, phi_c = rot(theta_g, phi_g)
    
    return float(theta_c), float(phi_c)


def cone_vector_c_frame(l_deg: float, b_deg: float) -> np.ndarray:
    """Convert Galactic cone center to 3D unit vector in celestial frame.
    
    HEALPix queries require 3D vectors on the unit sphere.
    This converts (l, b) -> (theta, phi) -> 3D vector.
    """
    theta_c, phi_c = cone_center_c_frame(l_deg, b_deg)
    # ang2vec converts spherical angles to 3D Cartesian unit vector
    return hp.ang2vec(theta_c, phi_c)


def exact_cone_mask_c_frame(nside: int, l_deg: float, b_deg: float, rad_deg: float) -> np.ndarray:
    """Create a boolean mask of pixels strictly within the cone region.
    
    The mask is used later to zero out pixels outside the exact cone
    (since the initial query used a buffered radius).
    
    Args:
        nside: HEALPix nside parameter at max resolution
        l_deg, b_deg: Galactic cone center
        rad_deg: Exact cone radius in degrees
        
    Returns:
        Boolean array of length npix, True where pixel is in cone
    """
    theta_c, phi_c = cone_center_c_frame(l_deg, b_deg)
    vec = hp.ang2vec(theta_c, phi_c)
    
    # Query all pixels within exact radius (using fact=4 for accuracy)
    pixels = hp.query_disc(
        nside,
        vec,
        np.radians(rad_deg),
        inclusive=True,  # Include boundary pixels
        nest=True,  # Use nested indexing (matches our map)
        fact=4,  # Higher accuracy pixel selection
    )
    
    # Create boolean mask: all False, then set cone pixels to True
    mask = np.zeros(hp.nside2npix(nside), dtype=bool)
    mask[pixels] = True
    return mask


def fetch_gaia_rows(
    tap_url: str,
    gaia_table: str,
    level: int,
    ids: np.ndarray,
    columns: list[str],
) -> Table:
    """Query Gaia TAP for rows at a given level with given HEALPix IDs.
    
    Sends ADQL query to Gaia TAP endpoint, parses VOTable response.
    Returns empty table if no results.
    
    Args:
        tap_url: Gaia TAP sync endpoint URL
        gaia_table: Table name (e.g., gaiadr3.total_galactic_extinction_map)
        level: HEALPix resolution level
        ids: Array of HEALPix pixel IDs to query
        columns: Column names to retrieve
        
    Returns:
        astropy Table with query results
        
    Raises:
        RuntimeError: On HTTP error, URL error, or response parsing failure
    """
    # Empty query case: return empty table
    if len(ids) == 0:
        return Table()

    # Build ADQL query string
    select_list = ", ".join(columns)
    id_list = ", ".join(str(int(x)) for x in ids)  # Convert IDs to string list for SQL
    query = (
        f"SELECT {select_list} "
        f"FROM {gaia_table} "
        f"WHERE {DEFAULT_LEVEL_COLUMN} = {level} "
        f"AND {DEFAULT_ID_COLUMN} IN ({id_list})"
    )

    # Build HTTP request with ADQL query as payload
    payload = urlencode(
        {
            "REQUEST": "doQuery",
            "LANG": "ADQL",  # ADQL = Astronomical Data Query Language
            "FORMAT": "votable",  # VOTable = XML format for astronomical data
            "QUERY": query,
        }
    ).encode("utf-8")
    request = Request(tap_url, data=payload, method="POST")
    request.add_header("Content-Type", "application/x-www-form-urlencoded; charset=UTF-8")

    # Execute HTTP request with timeout
    try:
        with urlopen(request, timeout=120) as response:
            # Read entire response into memory
            data = response.read()
    except HTTPError as exc:
        raise RuntimeError(f"Gaia TAP query failed for level {level}: HTTP {exc.code} {exc.reason}") from exc
    except URLError as exc:
        raise RuntimeError(f"Gaia TAP query failed for level {level}: {exc.reason}") from exc

    # Parse response as VOTable XML
    try:
        return Table.read(BytesIO(data), format="votable")
    except Exception as exc:
        # On parse error, show response snippet for debugging
        snippet = data[:500].decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Failed to parse Gaia TAP response for level {level}. Response starts with:\n{snippet}"
        ) from exc


def upsample_to_max(level_map: np.ndarray, level: int, max_level: int) -> np.ndarray:
    """Resample a HEALPix map from its level to max_level using bilinear interpolation.
    
    If already at max_level, returns the map unchanged.
    Otherwise uses healpy's ud_grade (upgrade) to resample to finer resolution.
    
    Args:
        level_map: Map at current resolution level
        level: Current HEALPix resolution level
        max_level: Target resolution level
        
    Returns:
        Resampled map at max_level
    """
    if level == max_level:
        # Already at target resolution
        return level_map
    
    # ud_grade: upgrade to finer resolution (NEST = nested indexing)
    return hp.ud_grade(
        level_map,
        nside_out=hp.order2nside(max_level),
        order_in="NEST",
        order_out="NEST",
    )


def init_level_maps(max_level: int) -> dict[int, np.ndarray]:
    """Create empty maps for each HEALPix level from MIN_LEVEL to max_level.
    
    Each map is pre-allocated with the correct number of pixels for its level
    and filled with hp.UNSEEN (sentinel value indicating "no data").
    
    Args:
        max_level: Maximum HEALPix resolution level
        
    Returns:
        Dictionary mapping level -> numpy array of size npix at that level
        
    Example:
        For max_level=8, creates maps for levels 6, 7, 8 with
        12288, 49152, 196608 pixels respectively.
    """
    return {
        level: np.full(hp.order2npix(level), hp.UNSEEN, dtype=np.float32)
        for level in range(MIN_LEVEL, max_level + 1)
    }


def init_parent_counts(max_level: int) -> dict[int, np.ndarray]:
    """Create counters for tracking valid children per parent pixel.
    
    For each refined level (MIN_LEVEL+1 to max_level), creates an array
    tracking how many of the 4 children of each parent pixel are valid.
    
    In HEALPix nested indexing: 4 children have IDs (4*parent, 4*parent+1, 4*parent+2, 4*parent+3).
    
    Args:
        max_level: Maximum HEALPix resolution level
        
    Returns:
        Dictionary mapping level -> uint8 counter array of size npix_parent
        
    Example:
        For level 7, there are npix(7)/4 = 12288 parent pixels at level 6.
        Counter array has 12288 entries, each tracking 0-4 valid children.
    """
    return {
        level: np.zeros(hp.order2npix(level) // 4, dtype=np.uint8)
        for level in range(MIN_LEVEL + 1, max_level + 1)
    }


def validate_ids(level: int, ids: np.ndarray) -> None:
    """Check that all pixel IDs are within valid range for a HEALPix level.
    
    Valid range is 0 to npix(level)-1.
    
    Args:
        level: HEALPix resolution level
        ids: Array of pixel IDs to validate
        
    Raises:
        ValueError: If any ID is out of range (with examples)
    """
    npix_level = hp.order2npix(level)
    # Check for IDs outside valid range [0, npix_level)
    bad = (ids < 0) | (ids >= npix_level)
    if not np.any(bad):
        # All IDs are valid
        return

    # Fail with informative error showing examples
    bad_ids = ids[bad]
    sample = bad_ids[:10].tolist()
    raise ValueError(
        f"Found {bad_ids.size} out-of-range HealpixId values for level {level} "
        f"(valid range: 0..{npix_level - 1}). Example bad ids: {sample}"
    )


def process_base_level(level_map: np.ndarray, ids: np.ndarray, vals: np.ndarray) -> None:
    """Fill the base-level map with extinction values.
    
    At the coarsest level (MIN_LEVEL), we simply record the value for each pixel.
    Only finite values are written (NaN and inf are skipped).
    
    Args:
        level_map: Pre-allocated map array (modified in-place)
        ids: Array of pixel IDs
        vals: Array of extinction values corresponding to IDs
    """
    # Find which values are finite (not NaN, not inf)
    finite_vals = np.isfinite(vals)
    
    if np.any(finite_vals):
        # Write valid values to their pixel locations in the map
        level_map[ids[finite_vals]] = vals[finite_vals].astype(np.float32)


def process_refined_level(
    level_map: np.ndarray,
    parent_counts: np.ndarray,
    ids: np.ndarray,
    vals: np.ndarray,
    tracers: np.ndarray,
    min_tracers: float,
) -> None:
    """Fill refined-level map, only accepting high-confidence pixels.
    
    At refined levels (7+), pixels are only accepted if:
    1. Both value and tracer count are finite
    2. Tracer count >= min_tracers threshold
    3. Pixel hasn't been seen before (UNSEEN in level_map)
    
    When a child pixel is accepted, increment its parent's counter.
    The counter is used later to check if ALL 4 children are present.
    
    Args:
        level_map: Pre-allocated map for this level (modified in-place)
        parent_counts: Counter array for parents at this level (modified in-place)
        ids: Array of pixel IDs
        vals: Array of extinction values
        tracers: Array of tracer counts
        min_tracers: Minimum tracer count to accept a pixel
    """
    # Find pixels that pass all quality checks
    eligible = np.isfinite(vals) & np.isfinite(tracers) & (tracers >= min_tracers)
    if not np.any(eligible):
        # No eligible pixels in this chunk
        return

    # Extract eligible pixels
    child_ids = ids[eligible]
    child_vals = vals[eligible]

    # Only accept pixels that haven't been seen yet (still marked UNSEEN)
    first_seen = level_map[child_ids] == hp.UNSEEN
    if not np.any(first_seen):
        # All eligible pixels were already processed
        return

    # Update maps for newly-seen pixels
    child_ids = child_ids[first_seen]
    child_vals = child_vals[first_seen].astype(np.float32)
    level_map[child_ids] = child_vals

    # Increment parent counters for each child that was accepted
    # In nested indexing: parent_id = child_id // 4
    parent_ids = child_ids // 4
    # bincount: count how many times each parent appears, then add to existing counts
    parent_counts += np.bincount(parent_ids, minlength=parent_counts.size).astype(np.uint8)


def finalize_map(
    level_maps: dict[int, np.ndarray],
    parent_counts: dict[int, np.ndarray],
    max_level: int,
) -> np.ndarray:
    """Construct final hierarchical map by blending levels.
    
    Core hierarchical algorithm:
    1. Start with base level (6) upsampled to max resolution
    2. For each finer level, replace pixels only where ALL 4 children are valid
    3. This preserves coarse resolution where fine data is incomplete
    
    Args:
        level_maps: Dict mapping level -> extinction map
        parent_counts: Dict mapping level -> child-count array
        max_level: Target output resolution level
        
    Returns:
        Final map at max_level resolution
    """
    # Initialize with base level upsampled to max resolution
    final_map = upsample_to_max(level_maps[MIN_LEVEL], MIN_LEVEL, max_level).astype(np.float32)

    # Progressively overlay finer levels
    for level in range(MIN_LEVEL + 1, max_level + 1):
        level_map = level_maps[level]
        
        # Find parent pixels where all 4 children are present
        complete_parents = parent_counts[level] == 4
        if not np.any(complete_parents):
            # No complete parents at this level; skip
            continue

        # View level_map as (num_parents, 4) so a parent mask can index all 4 children at once
        children_view = level_map.reshape(-1, 4)
        # Mark all children of incomplete parents as UNSEEN (don't use them)
        children_view[~complete_parents] = hp.UNSEEN

        # Upsample refined level to max resolution
        refined = upsample_to_max(level_map, level, max_level)
        
        # Create mask of valid (non-UNSEEN) pixels at this level
        mask = refined != hp.UNSEEN
        
        # Replace final map with refined values where available
        final_map[mask] = refined[mask]

    return final_map


def build_from_rows(
    rows: Iterable[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    max_level: int,
    min_tracers: float,
) -> tuple[np.ndarray, int, int]:
    """Core map-building algorithm: process data rows hierarchically.
    
    Iterates through chunks of data (from local file or Gaia TAP), populating
    the hierarchical maps and parent counters. Returns the final map and statistics.
    
    Args:
        rows: Iterator of (levels, ids, vals, tracers) tuples from data source
        max_level: Maximum HEALPix resolution level
        min_tracers: Minimum tracer count for refined levels
        
    Returns:
        (final_map, rows_seen, rows_used) where:
        - final_map: numpy array of extinction values at max_level
        - rows_seen: total rows processed
        - rows_used: rows within valid level range
    """
    # Initialize all level maps and parent counters
    level_maps = init_level_maps(max_level)
    parent_counts = init_parent_counts(max_level)
    rows_seen = 0
    rows_used = 0

    # Process rows from data source
    for levels, ids, vals, tracers in rows:
        rows_seen += len(levels)

        # Filter rows to valid level range [MIN_LEVEL, max_level]
        in_range = (levels >= MIN_LEVEL) & (levels <= max_level)
        if not np.any(in_range):
            # No rows in valid range; skip chunk
            continue

        levels = levels[in_range]
        ids = ids[in_range]
        vals = vals[in_range]
        tracers = tracers[in_range]
        rows_used += len(levels)

        # Process each level separately (levels are mixed in a single chunk)
        for level in np.unique(levels):
            # Find rows belonging to this level
            use = levels == level
            level_ids = ids[use]
            level_vals = vals[use]
            level_tracers = tracers[use]

            # Data quality check: all IDs must be in valid range
            validate_ids(level, level_ids)

            # Base level: just fill values
            if level == MIN_LEVEL:
                process_base_level(level_maps[level], level_ids, level_vals)
                continue

            # Refined levels: apply quality threshold and track parent completeness
            process_refined_level(
                level_maps[level],
                parent_counts[level],
                level_ids,
                level_vals,
                level_tracers,
                min_tracers,
            )

    # Blend levels and return final map
    return finalize_map(level_maps, parent_counts, max_level), rows_seen, rows_used


def local_rows(
    input_path: Path,
    level_column: str,
    id_column: str,
    value_column: str,
    tracer_column: str,
    chunk_size: int,
    encoding: str,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Yield data chunks from a local CSV/GZ file.
    
    This is a simple wrapper that yields from stream_local_chunks.
    Exists mainly for code symmetry with gaia_rows().
    """
    yield from stream_local_chunks(
        input_path,
        level_column,
        id_column,
        value_column,
        tracer_column,
        chunk_size,
        encoding,
    )


def gaia_rows(
    l_deg: float,
    b_deg: float,
    rad_deg: float,
    max_level: int,
    query_batch_size: int,
    tap_url: str,
    gaia_table: str,
    value_column: str,
    tracer_column: str,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Query Gaia TAP for all pixels in a Galactic cone, yielding results in batches.
    
    Algorithm:
    1. Convert cone center (l, b) to 3D vector in celestial frame
    2. Calculate buffered radius (exact radius + one max-level pixel size)
    3. For each HEALPix level 6..max_level:
       - Find all pixels in buffered cone at this level
       - Query Gaia in batches for those pixels
       - Yield valid data rows
    
    The buffering ensures boundary pixels can be refined; masking is done later.
    
    Args:
        l_deg, b_deg: Galactic cone center
        rad_deg: Cone radius in degrees
        max_level: Maximum HEALPix resolution level to query
        query_batch_size: Max HEALPix IDs per single TAP query
        tap_url: Gaia TAP endpoint
        gaia_table: Gaia table name
        value_column: Column name for extinction values
        tracer_column: Column name for tracer counts
        
    Yields:
        (levels, ids, vals, tracers) tuples of query results
    """
    # Get 3D vector for cone center in celestial frame
    cone_vec = cone_vector_c_frame(l_deg, b_deg)
    
    # Buffer the query radius by ~1 pixel at max resolution
    # This ensures boundary pixels can be refined
    buffered_radius_deg = rad_deg + np.degrees(hp.max_pixrad(hp.order2nside(max_level)))

    # Column names to retrieve from Gaia
    query_columns = [DEFAULT_LEVEL_COLUMN, DEFAULT_ID_COLUMN, value_column, tracer_column]

    # Query each HEALPix level separately
    for level in range(MIN_LEVEL, max_level + 1):
        nside = hp.order2nside(level)
        
        # Find all pixels in buffered cone at this level
        pixels = hp.query_disc(
            nside,
            cone_vec,
            np.radians(buffered_radius_deg),
            inclusive=True,
            nest=True,
            fact=4,
        )
        if len(pixels) == 0:
            # No pixels at this level in the cone
            continue

        # Query Gaia in batches to avoid overwhelming the server
        for start in range(0, len(pixels), query_batch_size):
            batch_ids = pixels[start : start + query_batch_size]
            
            # Query Gaia TAP for this batch
            table = fetch_gaia_rows(
                tap_url=tap_url,
                gaia_table=gaia_table,
                level=level,
                ids=batch_ids,
                columns=query_columns,
            )
            if len(table) == 0:
                # No results for this batch
                continue

            # Resolve column names (case-insensitive)
            level_col = find_col(table.colnames, DEFAULT_LEVEL_COLUMN)
            id_col = find_col(table.colnames, DEFAULT_ID_COLUMN)
            value_col = find_col(table.colnames, value_column)
            tracer_col = find_col(table.colnames, tracer_column)

            # Extract columns as numpy arrays with appropriate dtypes
            levels = np.asarray(table[level_col], dtype=np.int64)
            ids = np.asarray(table[id_col], dtype=np.int64)
            vals = np.asarray(table[value_col], dtype=np.float64)
            tracers = np.asarray(table[tracer_col], dtype=np.float64)

            # Only yield rows with valid level and ID
            valid = np.isfinite(levels) & np.isfinite(ids)
            if np.any(valid):
                yield levels[valid], ids[valid], vals[valid], tracers[valid]


def main() -> None:
    """Main entry point: parse args, validate, build map, write output."""
    # Parse and validate command-line arguments
    args = parse_args()
    validate_args(args)

    # Choose data source and build map
    if args.input is not None:
        # LOCAL MODE: read from CSV/GZ file
        rows = local_rows(
            input_path=args.input,
            level_column=args.level_column,
            id_column=args.id_column,
            value_column=args.value_column,
            tracer_column=args.tracer_column,
            chunk_size=args.chunk_size,
            encoding=args.encoding,
        )
        final_map, rows_seen, rows_used = build_from_rows(
            rows,
            max_level=args.max_level,
            min_tracers=args.min_tracers,
        )
    else:
        # REMOTE MODE: query Gaia TAP for cone region
        rows = gaia_rows(
            l_deg=args.l,
            b_deg=args.b,
            rad_deg=args.rad,
            max_level=args.max_level,
            query_batch_size=args.query_batch_size,
            tap_url=args.tap_url,
            gaia_table=args.gaia_table,
            value_column=args.value_column,
            tracer_column=args.tracer_column,
        )
        final_map, rows_seen, rows_used = build_from_rows(
            rows,
            max_level=args.max_level,
            min_tracers=args.min_tracers,
        )

        # Mask map to exact cone (not buffered cone used for queries)
        exact_mask = exact_cone_mask_c_frame(
            hp.order2nside(args.max_level),
            args.l,
            args.b,
            args.rad,
        )
        final_map[~exact_mask] = hp.UNSEEN

    # Create output directory if needed, write FITS map
    args.output.parent.mkdir(parents=True, exist_ok=True)
    hp.write_map(args.output, final_map, overwrite=True, nest=True, coord="C")

    # Print summary statistics
    print(f"Processed {rows_seen} rows; used {rows_used} rows in levels {MIN_LEVEL}..{args.max_level}")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
