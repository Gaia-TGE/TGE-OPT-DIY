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
3. Use finer-resolution values only when all four finer-resolution elements
   covering a coarser pixel meet the tracer requirement; otherwise retain the
   coarser value.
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
MAX_LEVEL = 11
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
    """Parse command-line arguments for both local and remote modes."""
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
        "--status-column",
        help="Optional status column used to filter local input rows.",
    )
    parser.add_argument(
        "--status-value",
        type=float,
        help="Keep local input rows whose numeric status column equals this value.",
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
    """Validate command-line arguments for consistency and correctness."""
    use_cone = any(value is not None for value in (args.l, args.b, args.rad))
    if use_cone and not all(value is not None for value in (args.l, args.b, args.rad)):
        raise ValueError("--l, --b, and --rad must be provided together")
    if not use_cone and args.input is None:
        raise ValueError("Provide either --input for local mode or --l/--b/--rad for Gaia mode")
    if use_cone and args.input is not None:
        raise ValueError("Use either local --input or Gaia cone arguments, not both")
    status_column = getattr(args, "status_column", None)
    status_value = getattr(args, "status_value", None)
    if (status_column is None) != (status_value is None):
        raise ValueError("--status-column and --status-value must be provided together")
    if use_cone and status_column is not None:
        raise ValueError("--status-column and --status-value can only be used with local --input")
    if args.max_level < MIN_LEVEL:
        raise ValueError(f"max-level must be >= {MIN_LEVEL}")
    if args.max_level > MAX_LEVEL:
        raise ValueError(f"max-level must be <= {MAX_LEVEL}")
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
    """Open a local CSV or CSV.GZ file in text mode."""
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
    """Parse a single CSV header line into column names, stripping whitespace."""
    return [cell.strip() for cell in next(csv.reader([line]))]


def read_table_header(stream: TextIO) -> list[str]:
    """Find and parse the CSV header line, skipping blank/comment lines."""
    try:
        for line in stream:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            return parse_csv_header_line(line)
        raise ValueError("No CSV header line found after comment block")
    except Exception as exc:
        if isinstance(exc, ValueError):
            raise
        raise ValueError(f"Error reading CSV header: {exc}") from exc


def find_col(cols: list[str], name: str) -> str:
    """Return the actual (original-case) column name matching `name`, case-insensitively."""
    folded = {col.casefold(): col for col in cols}
    key = name.casefold()
    if key not in folded:
        raise KeyError(f"Column '{name}' not found. Available: {cols}")
    return folded[key]


def _check_and_convert_healpix_indices(levels: np.ndarray, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cast level/id columns to int64, raising ValueError if any value isn't a whole number."""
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
    return level_int, id_int


def exact_cone_mask_c_frame(nside: int, l_deg: float, b_deg: float, rad_deg: float) -> np.ndarray:
    """Boolean mask (equatorial frame, nested order) of pixels within the exact cone."""
    rot = hp.Rotator(coord=["G", "C"])
    ra_deg, dec_deg = rot(l_deg, b_deg, lonlat=True)
    vec = hp.ang2vec(ra_deg, dec_deg, lonlat=True)
    pixels = hp.query_disc(nside, vec, np.radians(rad_deg), inclusive=True, nest=True, fact=4)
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
    """Query Gaia TAP for rows at a given level with the given HEALPix ids."""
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
    """Query Gaia TAP for all pixels in a Galactic cone, yielding (levels, ids, vals, tracers) batches."""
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


def stream_local_chunks(
    path: Path,
    level_col: str,
    id_col: str,
    value_col: str,
    tracer_col: str,
    chunk_size: int,
    encoding: str,
    status_col: str | None = None,
    status_value: float | None = None,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Stream a CSV/GZ file in chunks, yielding (levels, ids, values, tracers) arrays."""
    if (status_col is None) != (status_value is None):
        raise ValueError("status_col and status_value must be provided together")
    try:
        with open_text_input(path, encoding=encoding) as stream:
            cols = read_table_header(stream)
            level_col = find_col(cols, level_col)
            id_col = find_col(cols, id_col)
            value_col = find_col(cols, value_col)
            tracer_col = find_col(cols, tracer_col)
            if status_col is not None:
                status_col = find_col(cols, status_col)

            usecols = [level_col, id_col, value_col, tracer_col]
            if status_col is not None:
                usecols.append(status_col)
            reader = pd.read_csv(
                stream,
                sep=",",
                comment="#",
                header=None,
                names=cols,
                usecols=usecols,
                chunksize=chunk_size,
                low_memory=False,
            )

            for df in reader:
                levels = pd.to_numeric(df[level_col], errors="coerce").to_numpy()
                ids = pd.to_numeric(df[id_col], errors="coerce").to_numpy()
                vals = pd.to_numeric(df[value_col], errors="coerce").to_numpy()
                tracers = pd.to_numeric(df[tracer_col], errors="coerce").to_numpy()

                rows_ok = np.isfinite(levels) & np.isfinite(ids)
                if status_col is not None:
                    statuses = pd.to_numeric(df[status_col], errors="coerce").to_numpy()
                    rows_ok &= statuses == status_value
                if not np.any(rows_ok):
                    continue

                levels = levels[rows_ok]
                ids = ids[rows_ok]
                vals = vals[rows_ok]
                tracers = tracers[rows_ok]

                level_int, id_int = _check_and_convert_healpix_indices(levels, ids)
                yield level_int, id_int, vals, tracers
    except (FileNotFoundError, PermissionError, IOError):
        raise  # Re-raise file access errors
    except pd.errors.ParserError as exc:
        raise ValueError(f"CSV parsing error in {path}: {exc}") from exc
    except Exception as exc:
        raise IOError(f"Unexpected error reading {path}: {exc}") from exc


def init_level_maps(max_level: int) -> dict[int, np.ndarray]:
    """Create empty (UNSEEN-filled) value maps for each level from MIN_LEVEL to max_level."""
    return {
        level: np.full(hp.order2npix(level), hp.UNSEEN, dtype=np.float64)
        for level in range(MIN_LEVEL, max_level + 1)
    }


def init_tracer_maps(max_level: int) -> dict[int, np.ndarray]:
    """Create zero-filled tracer-count maps for each level (0 fails any positive threshold)."""
    return {
        level: np.zeros(hp.order2npix(level), dtype=np.float64)
        for level in range(MIN_LEVEL, max_level + 1)
    }


def validate_ids(level: int, ids: np.ndarray) -> None:
    """Raise ValueError if any pixel id is out of range for a HEALPix level."""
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
    """Store raw values and tracer counts for one level, unconditionally (in-place).

    Eligibility (tracers >= min_tracers) is decided later in finalise_map,
    which needs every level's true tracer count to look one level ahead.
    """
    finite = np.isfinite(vals) & np.isfinite(tracers)
    if np.any(finite):
        level_map[ids[finite]] = vals[finite].astype(np.float64)
        tracer_map[ids[finite]] = tracers[finite]


def build_map_from_rows(
    rows: Iterable[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    max_level: int,
    min_tracers: float,
) -> tuple[np.ndarray, int, int]:
    """Core map-building algorithm: process (levels, ids, vals, tracers) row chunks.

    Returns (final_map, rows_seen, rows_used).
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

    return finalise_map(level_maps, tracer_maps, min_tracers, max_level), rows_seen, rows_used


def finalise_map(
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
    unconditional fallback; refinement requires a tracer count at least equal
    to the threshold.
    """
    npix_max = hp.order2npix(max_level)
    final_map = np.full(npix_max, hp.UNSEEN, dtype=np.float64)

    for level in range(MIN_LEVEL, max_level + 1):
        # The final array is stored at max_level resolution. A coarser pixel
        # therefore covers a contiguous block of max-level pixels.
        group_size = 4 ** (max_level - level)
        pixel_ids = np.arange(len(level_maps[level]))
        passes = (level == MIN_LEVEL) | (tracer_maps[level] >= min_tracers)
        already_filled = final_map[pixel_ids * group_size] != hp.UNSEEN

        # A coarser pixel can be replaced only when all four finer-resolution
        # elements covering it meet the tracer requirement.
        if level < max_level:
            child_passes = tracer_maps[level + 1] >= min_tracers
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


def main() -> None:
    """Main entry point: parse args, validate, build map, write output."""
    args = parse_args()
    validate_args(args)

    if args.input is not None:
        rows = stream_local_chunks(
            args.input,
            level_col=args.level_column,
            id_col=args.id_column,
            value_col=args.value_column,
            tracer_col=args.tracer_column,
            chunk_size=args.chunk_size,
            encoding=args.encoding,
            status_col=args.status_column,
            status_value=args.status_value,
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
