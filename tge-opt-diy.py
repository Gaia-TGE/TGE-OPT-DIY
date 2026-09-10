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


MIN_LEVEL = 6
DEFAULT_CHUNK_SIZE = 1_000_000
DEFAULT_QUERY_BATCH_SIZE = 2_000
DEFAULT_VALUE_COLUMN = "a0"
DEFAULT_TRACER_COLUMN = "num_tracers_used"
DEFAULT_ID_COLUMN = "healpix_id"
DEFAULT_LEVEL_COLUMN = "healpix_level"
DEFAULT_TAP_URL = "https://gea.esac.esa.int/tap-server/tap/sync"
DEFAULT_GAIA_TABLE = "gaiadr3.total_galactic_extinction_map"
MAX_REMOTE_RADIUS_DEG = 30.0


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for both local and remote modes.
    
    Returns
    -------
    argparse.Namespace
        Parsed arguments with fields for mode selection, output path, and parameter overrides.
    """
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
    
    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.
    
    Raises
    ------
    ValueError
        If arguments violate constraints (e.g., mode mismatch, out-of-range values).
    """
    use_cone = any(value is not None for value in (args.l, args.b, args.rad))
    if use_cone and not all(value is not None for value in (args.l, args.b, args.rad)):
        raise ValueError("--l, --b, and --rad must be provided together")
    if not use_cone and args.input is None:
        raise ValueError("Provide either --input for local mode or --l/--b/--rad for Gaia mode")
    if use_cone and args.input is not None:
        raise ValueError("Use either local --input or Gaia cone arguments, not both")
    if args.max_level < MIN_LEVEL:
        raise ValueError(f"max-level must be >= {MIN_LEVEL}")
    if args.chunk_size < 1:
        raise ValueError("chunk-size must be >= 1")
    if args.query_batch_size < 1:
        raise ValueError("query-batch-size must be >= 1")
    if args.rad is not None and args.rad <= 0:
        raise ValueError("rad must be > 0")
    if args.rad is not None and args.rad > MAX_REMOTE_RADIUS_DEG:
        raise ValueError(
            f"rad={args.rad:g} exceeds remote-mode hard limit of {MAX_REMOTE_RADIUS_DEG:g} deg"
        )


def open_text_input(path: Path, encoding: str) -> TextIO:
    """Open a text file, handling both plain and gzip-compressed formats.
    
    Parameters
    ----------
    path : Path
        File path (may end in .gz).
    encoding : str
        Text encoding (e.g., 'utf-8').
    
    Returns
    -------
    TextIO
        Open file object in text mode.
    
    Raises
    ------
    FileNotFoundError
        If file does not exist.
    PermissionError
        If file cannot be read due to permissions.
    IOError
        On other file I/O failures (e.g., corrupted gzip, disk errors).
    """
    try:
        if path.suffix == ".gz":
            return gzip.open(path, "rt", encoding=encoding, errors="replace", newline="")
        return path.open("r", encoding=encoding, errors="replace", newline="")
    except FileNotFoundError:
        raise FileNotFoundError(f"Input file not found: {path}")
    except PermissionError:
        raise PermissionError(f"Permission denied reading {path}")
    except OSError as exc:
        raise IOError(f"Failed to open {path}: {exc}")


def parse_csv_header_line(line: str) -> list[str]:
    """Parse a single CSV header line into column names, stripping whitespace.
    
    Parameters
    ----------
    line : str
        A CSV header line.
    
    Returns
    -------
    list[str]
        Column names.
    """
    return [cell.strip() for cell in next(csv.reader([line]))]


def read_table_header(stream: TextIO) -> list[str]:
    """Find and parse the CSV header line, skipping empty lines and comments.
    
    Parameters
    ----------
    stream : TextIO
        Open text stream positioned at start of CSV data.
    
    Returns
    -------
    list[str]
        Column names from the header line.
    
    Raises
    ------
    ValueError
        If no header line is found or header cannot be parsed.
    """
    try:
        for line in stream:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                continue
            return parse_csv_header_line(line)
        raise ValueError("No CSV header line found after comment block")
    except Exception as exc:
        if isinstance(exc, ValueError):
            raise
        raise ValueError(f"Error reading CSV header: {exc}") from exc


def find_col(cols: list[str], name: str) -> str:
    """Find a column name in a list, case-insensitive.
    
    Parameters
    ----------
    cols : list[str]
        Available column names.
    name : str
        Desired column name (case-insensitive).
    
    Returns
    -------
    str
        The actual column name from the list (preserving original case).
    
    Raises
    ------
    KeyError
        If column not found.
    """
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
    
    Parameters
    ----------
    path : Path
        CSV or CSV.GZ file path.
    level_col, id_col, value_col, tracer_col : str
        Column names (case-insensitive).
    chunk_size : int
        Rows per chunk.
    encoding : str
        Text encoding.
    
    Yields
    ------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        (levels, ids, values, tracers) as int64, int64, float64, float64 arrays.
    
    Raises
    ------
    ValueError
        If non-integer level or ID values are found, or if file format is invalid.
    KeyError
        If required columns don't exist.
    FileNotFoundError
        If input file does not exist.
    IOError
        On file I/O failures (corrupted gzip, encoding errors, disk errors).
    """
    try:
        with open_text_input(path, encoding=encoding) as stream:
            cols = read_table_header(stream)
            level_col = find_col(cols, level_col)
            id_col = find_col(cols, id_col)
            value_col = find_col(cols, value_col)
            tracer_col = find_col(cols, tracer_col)

            reader = pd.read_csv(
                stream,
                sep=",",
                comment="#",
                header=None,
                names=cols,
                usecols=[level_col, id_col, value_col, tracer_col],
                chunksize=chunk_size,
                low_memory=False,
            )

            for df in reader:
                levels = pd.to_numeric(df[level_col], errors="coerce").to_numpy()
                ids = pd.to_numeric(df[id_col], errors="coerce").to_numpy()
                vals = pd.to_numeric(df[value_col], errors="coerce").to_numpy()
                tracers = pd.to_numeric(df[tracer_col], errors="coerce").to_numpy()

                rows_ok = np.isfinite(levels) & np.isfinite(ids)
                if not np.any(rows_ok):
                    continue

                levels = levels[rows_ok]
                ids = ids[rows_ok]
                vals = vals[rows_ok]
                tracers = tracers[rows_ok]

                level_int = levels.astype(np.int64)
                id_int = ids.astype(np.int64)
                integral = (levels == level_int) & (ids == id_int)
                if not np.all(integral):
                    bad_levels = levels[~integral][:5].tolist()
                    bad_ids = ids[~integral][:5].tolist()
                    raise ValueError(
                        "Found non-integer healpix_level or healpix_id values. "
                        f"Example levels: {bad_levels}, example ids: {bad_ids}"
                    )

                yield level_int, id_int, vals, tracers
    except (FileNotFoundError, PermissionError, IOError):
        raise  # Re-raise file access errors
    except pd.errors.ParserError as exc:
        raise ValueError(f"CSV parsing error in {path}: {exc}") from exc
    except Exception as exc:
        raise IOError(f"Unexpected error reading {path}: {exc}") from exc


def exact_cone_mask_c_frame(nside: int, l_deg: float, b_deg: float, rad_deg: float) -> np.ndarray:
    """Create a boolean mask of pixels strictly within the cone region.
    
    Parameters
    ----------
    nside : int
        HEALPix nside parameter.
    l_deg : float
        Galactic cone center longitude.
    b_deg : float
        Galactic cone center latitude.
    rad_deg : float
        Exact cone radius in degrees.
    
    Returns
    -------
    np.ndarray
        Boolean array of length npix, True where pixel is in cone.
    """
    rot = hp.Rotator(coord=["G", "C"])
    ra_deg, dec_deg = rot(l_deg, b_deg, lonlat=True)
    vec = hp.ang2vec(ra_deg, dec_deg, lonlat=True)
    pixels = hp.query_disc(
        nside,
        vec,
        np.radians(rad_deg),
        inclusive=True,
        nest=True,
        fact=4,
    )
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
    
    Parameters
    ----------
    tap_url : str
        Gaia TAP sync endpoint URL.
    gaia_table : str
        Table name (e.g., gaiadr3.total_galactic_extinction_map).
    level : int
        HEALPix resolution level.
    ids : np.ndarray
        Array of HEALPix pixel IDs to query.
    columns : list[str]
        Column names to retrieve.
    
    Returns
    -------
    astropy.table.Table
        Query results.
    
    Raises
    ------
    RuntimeError
        On HTTP error, URL error, or response parsing failure.
    """
    if len(ids) == 0:
        return Table()

    select_list = ", ".join(columns)
    id_list = ", ".join(str(int(x)) for x in ids)
    query = (
        f"SELECT {select_list} "
        f"FROM {gaia_table} "
        f"WHERE {DEFAULT_LEVEL_COLUMN} = {level} "
        f"AND {DEFAULT_ID_COLUMN} IN ({id_list})"
    )

    payload = urlencode(
        {
            "REQUEST": "doQuery",
            "LANG": "ADQL",
            "FORMAT": "votable",
            "QUERY": query,
        }
    ).encode("utf-8")
    request = Request(tap_url, data=payload, method="POST")
    request.add_header("Content-Type", "application/x-www-form-urlencoded; charset=UTF-8")

    try:
        with urlopen(request, timeout=120) as response:
            data = response.read()
    except HTTPError as exc:
        raise RuntimeError(f"Gaia TAP query failed for level {level}: HTTP {exc.code} {exc.reason}") from exc
    except URLError as exc:
        raise RuntimeError(f"Gaia TAP query failed for level {level}: {exc.reason}") from exc

    try:
        return Table.read(BytesIO(data), format="votable")
    except Exception as exc:
        snippet = data[:500].decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Failed to parse Gaia TAP response for level {level}. Response starts with:\n{snippet}"
        ) from exc


def upsample_to_max(level_map: np.ndarray, level: int, max_level: int) -> np.ndarray:
    """Resample a HEALPix map from its level to max_level using upgrade.
    
    Parameters
    ----------
    level_map : np.ndarray
        Map at current resolution level.
    level : int
        Current HEALPix resolution level.
    max_level : int
        Target resolution level.
    
    Returns
    -------
    np.ndarray
        Resampled map at max_level.
    """
    if level == max_level:
        return level_map
    return hp.ud_grade(
        level_map,
        nside_out=hp.order2nside(max_level),
        order_in="NEST",
        order_out="NEST",
    )


def init_level_maps(max_level: int) -> dict[int, np.ndarray]:
    """Create empty maps for each HEALPix level from MIN_LEVEL to max_level.
    
    Parameters
    ----------
    max_level : int
        Maximum HEALPix resolution level.
    
    Returns
    -------
    dict[int, np.ndarray]
        Dictionary mapping level -> extinction map (filled with hp.UNSEEN sentinel).
    """
    return {
        level: np.full(hp.order2npix(level), hp.UNSEEN, dtype=np.float64)
        for level in range(MIN_LEVEL, max_level + 1)
    }


def init_tracer_maps(max_level: int) -> dict[int, np.ndarray]:
    """Create empty tracer-count maps for each HEALPix level.
    
    Parameters
    ----------
    max_level : int
        Maximum HEALPix resolution level.
    
    Returns
    -------
    dict[int, np.ndarray]
        Dictionary mapping level -> tracer-count array, zero-filled (0 always
        fails any positive min_tracers threshold).
    """
    return {
        level: np.zeros(hp.order2npix(level), dtype=np.float64)
        for level in range(MIN_LEVEL, max_level + 1)
    }


def validate_ids(level: int, ids: np.ndarray) -> None:
    """Check that all pixel IDs are within valid range for a HEALPix level.
    
    Parameters
    ----------
    level : int
        HEALPix resolution level.
    ids : np.ndarray
        Array of pixel IDs to validate.
    
    Raises
    ------
    ValueError
        If any ID is out of range.
    """
    npix_level = hp.order2npix(level)
    bad = (ids < 0) | (ids >= npix_level)
    if not np.any(bad):
        return

    bad_ids = ids[bad]
    sample = bad_ids[:10].tolist()
    raise ValueError(
        f"Found {bad_ids.size} out-of-range HealpixId values for level {level} "
        f"(valid range: 0..{npix_level - 1}). Example bad ids: {sample}"
    )


def process_level(
    level_map: np.ndarray,
    tracer_map: np.ndarray,
    ids: np.ndarray,
    vals: np.ndarray,
    tracers: np.ndarray,
) -> None:
    """Store raw values and tracer counts for one level, unconditionally.
    
    Eligibility (tracers >= min_tracers) is decided later in finalize_map,
    which needs every level's true tracer count to look one level ahead.
    
    Parameters
    ----------
    level_map : np.ndarray
        Pre-allocated value map for this level (modified in-place).
    tracer_map : np.ndarray
        Pre-allocated tracer-count map for this level (modified in-place).
    ids : np.ndarray
        Array of pixel IDs.
    vals : np.ndarray
        Array of extinction values.
    tracers : np.ndarray
        Array of tracer counts.
    """
    finite = np.isfinite(vals) & np.isfinite(tracers)
    if np.any(finite):
        level_map[ids[finite]] = vals[finite].astype(np.float64)
        tracer_map[ids[finite]] = tracers[finite]


def finalize_map(
    level_maps: dict[int, np.ndarray],
    tracer_maps: dict[int, np.ndarray],
    min_tracers: float,
    max_level: int,
) -> np.ndarray:
    """Construct the tracer-threshold map using native nested IDs.

    Gaia's ``healpix_id`` values in these tables are nested IDs. A level-L
    pixel therefore owns the contiguous max-level block beginning at
    ``pixel * 4 ** (max_level - L)``; its four immediate children are the
    contiguous IDs ``pixel * 4`` through ``pixel * 4 + 3``. Level 6 is the
    unconditional fallback; refinement requires a strict tracer count above
    the threshold.
    """
    npix_max = hp.order2npix(max_level)
    final_map = np.full(npix_max, hp.UNSEEN, dtype=np.float64)

    for level in range(MIN_LEVEL, max_level + 1):
        group_size = 4 ** (max_level - level)
        pixel_ids = np.arange(len(level_maps[level]))
        passes = (level == MIN_LEVEL) | (tracer_maps[level] > min_tracers)
        already_filled = final_map[pixel_ids * group_size] != hp.UNSEEN

        if level < max_level:
            child_passes = tracer_maps[level + 1] > min_tracers
            all_children_pass = child_passes.reshape(-1, 4).all(axis=1)
        else:
            all_children_pass = np.zeros(len(pixel_ids), dtype=bool)

        selected = passes & ~already_filled & ~all_children_pass
        selected_ids = pixel_ids[selected]
        if selected_ids.size == 0:
            continue

        output_ids = selected_ids[:, None] * group_size + np.arange(group_size)
        final_map[output_ids] = level_maps[level][selected_ids, None]

    return final_map


def build_map_from_rows(
    rows: Iterable[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    max_level: int,
    min_tracers: float,
) -> tuple[np.ndarray, int, int]:
    """Core map-building algorithm: process data rows hierarchically.
    
    Parameters
    ----------
    rows : Iterable[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
        Iterator of (levels, ids, vals, tracers) tuples from data source.
    max_level : int
        Maximum HEALPix resolution level.
    min_tracers : float
        Minimum tracer count for refined levels.
    
    Returns
    -------
    tuple[np.ndarray, int, int]
        (final_map, rows_seen, rows_used) where:
        - final_map: extinction values at max_level
        - rows_seen: total rows processed
        - rows_used: rows within valid level range
    """
    level_maps = init_level_maps(max_level)
    tracer_maps = init_tracer_maps(max_level)
    rows_seen = 0
    rows_used = 0

    for levels, ids, vals, tracers in rows:
        rows_seen += len(levels)

        in_range = (levels >= MIN_LEVEL) & (levels <= max_level)
        if not np.any(in_range):
            continue

        levels = levels[in_range]
        ids = ids[in_range]
        vals = vals[in_range]
        tracers = tracers[in_range]
        rows_used += len(levels)

        for level in np.unique(levels):
            use = levels == level
            level_ids = ids[use]
            level_vals = vals[use]
            level_tracers = tracers[use]

            validate_ids(level, level_ids)
            process_level(level_maps[level], tracer_maps[level], level_ids, level_vals, level_tracers)

    return finalize_map(level_maps, tracer_maps, min_tracers, max_level), rows_seen, rows_used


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
    
    Parameters
    ----------
    input_path : Path
        CSV or CSV.GZ file path.
    level_column, id_column, value_column, tracer_column : str
        Column names (case-insensitive).
    chunk_size : int
        Rows per chunk.
    encoding : str
        Text encoding.
    
    Yields
    ------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        (levels, ids, values, tracers) arrays.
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
    
    Parameters
    ----------
    l_deg : float
        Galactic cone center longitude.
    b_deg : float
        Galactic cone center latitude.
    rad_deg : float
        Cone radius in degrees.
    max_level : int
        Maximum HEALPix resolution level to query.
    query_batch_size : int
        Max HEALPix IDs per single TAP query.
    tap_url : str
        Gaia TAP endpoint.
    gaia_table : str
        Gaia table name.
    value_column : str
        Column name for extinction values.
    tracer_column : str
        Column name for tracer counts.
    
    Yields
    ------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        (levels, ids, vals, tracers) tuples of query results.
    """
    rot = hp.Rotator(coord=["G", "C"])
    ra_deg, dec_deg = rot(l_deg, b_deg, lonlat=True)
    cone_vec = hp.ang2vec(ra_deg, dec_deg, lonlat=True)
    buffered_radius_deg = rad_deg + np.degrees(hp.max_pixrad(hp.order2nside(max_level)))

    query_columns = [DEFAULT_LEVEL_COLUMN, DEFAULT_ID_COLUMN, value_column, tracer_column]

    for level in range(MIN_LEVEL, max_level + 1):
        nside = hp.order2nside(level)
        pixels = hp.query_disc(
            nside,
            cone_vec,
            np.radians(buffered_radius_deg),
            inclusive=True,
            nest=True,
            fact=4,
        )
        if len(pixels) == 0:
            continue

        for start in range(0, len(pixels), query_batch_size):
            batch_ids = pixels[start : start + query_batch_size]
            table = fetch_gaia_rows(
                tap_url=tap_url,
                gaia_table=gaia_table,
                level=level,
                ids=batch_ids,
                columns=query_columns,
            )
            if len(table) == 0:
                continue

            level_col = find_col(table.colnames, DEFAULT_LEVEL_COLUMN)
            id_col = find_col(table.colnames, DEFAULT_ID_COLUMN)
            value_col = find_col(table.colnames, value_column)
            tracer_col = find_col(table.colnames, tracer_column)

            levels = np.asarray(table[level_col], dtype=np.int64)
            ids = np.asarray(table[id_col], dtype=np.int64)
            vals = np.asarray(table[value_col], dtype=np.float64)
            tracers = np.asarray(table[tracer_col], dtype=np.float64)

            valid = np.isfinite(levels) & np.isfinite(ids)
            if np.any(valid):
                yield levels[valid], ids[valid], vals[valid], tracers[valid]


def main() -> None:
    """Main entry point: parse args, validate, build map, write output."""
    args = parse_args()
    validate_args(args)

    if args.input is not None:
        rows = local_rows(
            input_path=args.input,
            level_column=args.level_column,
            id_column=args.id_column,
            value_column=args.value_column,
            tracer_column=args.tracer_column,
            chunk_size=args.chunk_size,
            encoding=args.encoding,
        )
        final_map, rows_seen, rows_used = build_map_from_rows(
            rows,
            max_level=args.max_level,
            min_tracers=args.min_tracers,
        )
    else:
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
        final_map, rows_seen, rows_used = build_map_from_rows(
            rows,
            max_level=args.max_level,
            min_tracers=args.min_tracers,
        )

        exact_mask = exact_cone_mask_c_frame(
            hp.order2nside(args.max_level),
            args.l,
            args.b,
            args.rad,
        )
        final_map[~exact_mask] = hp.UNSEEN

    args.output.parent.mkdir(parents=True, exist_ok=True)
    hp.write_map(args.output, final_map, overwrite=True, nest=True, coord="C")

    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()