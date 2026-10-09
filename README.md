# build_variable_resolution_hpx_map.py

Build a variable-resolution HEALPix map in nested indexing from either:

- A local CSV or CSV.GZ table (streamed in chunks)
- A Gaia TAP cone query against gaiadr3.total_galactic_extinction_map

Script path: scripts/build_variable_resolution_hpx_map.py

## What this script does

The map-building logic is the same in both modes:

1. Fill the base map from level 6 values.
2. For each finer level L from 7 to max-level, keep child pixels that satisfy the tracer threshold.
3. Apply a finer-level replacement only for parents where all 4 children are valid.

This preserves coarse values where finer data are incomplete.

## Modes

### 1) Local file mode

Use --input with a single CSV or CSV.GZ table.

- Reads only required columns.
- Streams rows in chunks to control memory usage.
- Works with comment-prefixed metadata blocks before the true CSV header.

Required content in the table (column names can be overridden):

- healpix_level
- healpix_id
- a0
- num_tracers_used

### 2) Gaia cone mode

Use --l, --b, and --rad (all required together, and mutually exclusive with --input).

- Queries Gaia TAP sync endpoint in batches of HEALPix IDs.
- Buffers the query cone by about one max-resolution pixel, then masks the final output back to the exact cone.
- Enforces hard radius cap: rad <= 30 deg.

## Installation

From repo root:

python3 -m venv .venv
source .venv/bin/activate
pip install -r scripts/requirements_build_variable_resolution_hpx_map.txt

## Usage

### Local CSV.GZ example

./.venv/bin/python scripts/build_variable_resolution_hpx_map.py \
  --input scripts/TotalGalacticExtinctionMap_001.csv.gz \
  --output TGE_local_level9.fits \
  --max-level 9 \
  --min-tracers 3

### Gaia cone example

./.venv/bin/python scripts/build_variable_resolution_hpx_map.py \
  --l 15 \
  --b 10 \
  --rad 10 \
  --max-level 9 \
  --min-tracers 5 \
  --output TGE_l15_b10_rad10_level9_mintr5.fits

## Arguments

Required:

- --output: output FITS path
- --max-level: maximum HEALPix level in output map (must be >= 6)
- --min-tracers: minimum tracer count for child pixels at levels > 6

Mode selection:

- Local mode: --input
- Gaia mode: --l, --b, --rad

Optional:

- --value-column (default: a0)
- --tracer-column (default: num_tracers_used)
- --id-column (default: healpix_id)
- --level-column (default: healpix_level)
- --chunk-size (default: 1000000)
- --query-batch-size (default: 2000)
- --encoding (default: utf-8)
- --status-column and --status-value (optional pair for filtering local input rows by a numeric status value)
- --tap-url (default: https://gea.esac.esa.int/tap-server/tap/sync)
- --gaia-table (default: gaiadr3.total_galactic_extinction_map)

## Output

- FITS map in nested HEALPix indexing.
- Coordinate flag is C (equatorial) in the written FITS metadata.
- Pixels outside the exact Gaia cone are set to UNSEEN in Gaia mode.

## Validation and errors

The script fails fast for common issues:

- Mixed mode usage (both --input and cone args)
- Partial cone args (only some of --l/--b/--rad)
- rad <= 0 or rad > 30
- max-level < 6
- Non-integer or out-of-range healpix_id/healpix_level values
- Missing required columns

## Performance notes

- Prefer larger --chunk-size for faster local reads when memory allows.
- Reduce --chunk-size on memory-constrained systems.
- --query-batch-size controls HEALPix IDs per TAP request and helps keep remote queries stable.
