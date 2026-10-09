# TGE-OPT-DIY

`tge-opt-diy.py` builds a variable-resolution HEALPix extinction map from
either a local CSV/CSV.GZ table or a Gaia TAP cone query. It is a standalone
command-line script; run it directly with Python from the repository root.

## Installation

Requires Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

## How map construction works

The output is a full-sky map at the requested maximum HEALPix level, using
nested pixel ordering. Level 6 values provide the coarse fallback. At finer
levels, a pixel is eligible when its tracer count is at least `--min-tracers`.
A coarser value is replaced by finer-resolution values only when all four
immediate child pixels pass that threshold. If the finer data are incomplete,
the coarser value is retained.

The map-building algorithm is shared by local-file and Gaia TAP input.

## Input modes

### Local CSV or CSV.GZ

Use `--input` to read one local table. The script streams the file in chunks
and reads only the requested columns. Blank lines and comment lines beginning
with `#` before the CSV header are ignored.

By default, the table must contain these columns:

- `healpix_level`
- `healpix_id`
- `a0`
- `num_tracers_used`

Column names can be changed with `--level-column`, `--id-column`,
`--value-column`, and `--tracer-column`. To filter rows by a numeric status
field, provide both `--status-column` and `--status-value`; only rows whose
status equals the requested value are used.

Example using the sample table included in this repository:

```bash
python tge-opt-diy.py \
  --input samples/example_level8.csv.gz \
  --output TGE_local_level8.fits \
  --max-level 8 \
  --min-tracers 3
```

### Gaia TAP cone query

Use `--l`, `--b`, and `--rad` together to query a Galactic cone. These
arguments cannot be combined with `--input`. The cone radius must be greater
than zero and no more than 30 degrees.

The query region is buffered by approximately one maximum-resolution pixel
so boundary pixels can be retrieved. The final map is masked to the requested
cone.

Example:

```bash
python tge-opt-diy.py \
  --l 15 \
  --b 10 \
  --rad 10 \
  --output TGE_l15_b10_rad10_level9_mintr5.fits \
  --max-level 9 \
  --min-tracers 5
```

## Command-line arguments

Required in either mode:

- `--output`: destination FITS file; parent directories are created if needed.
- `--max-level`: maximum HEALPix level, from 6 upward.
- `--min-tracers`: minimum tracer count for finer-resolution pixels to be
  eligible.

Choose exactly one input mode:

- Local: `--input PATH`
- Gaia TAP: `--l LONGITUDE --b LATITUDE --rad DEGREES`

Optional:

- `--value-column` (default `a0`)
- `--tracer-column` (default `num_tracers_used`)
- `--id-column` (default `healpix_id`)
- `--level-column` (default `healpix_level`)
- `--status-column` and `--status-value`: optional pair for numeric status
  filtering; local input only.
- `--chunk-size` (default `1000000`): rows per local-file chunk.
- `--query-batch-size` (default `2000`): HEALPix IDs per Gaia TAP request.
- `--encoding` (default `utf-8`): local input text encoding.
- `--tap-url` (default
  `https://gea.esac.esa.int/tap-server/tap/sync`): Gaia TAP sync endpoint.
- `--gaia-table` (default `gaiadr3.total_galactic_extinction_map`): Gaia
  table to query.

Run `python tge-opt-diy.py --help` for the CLI help text.

## Output and validation

The output is a FITS HEALPix map in nested ordering with the coordinate
metadata set to `C` (equatorial). For Gaia cone queries, pixels outside the
cone mask are set to HEALPix `UNSEEN`.

The script checks that:

- Exactly one valid input mode is selected.
- Cone parameters are complete and the radius is within its allowed range.
- `--max-level` is at least 6 and at most 11, and chunk/batch sizes are positive.
- Optional status-filter arguments are supplied together and used only with
  local input.
- Required input columns exist, HEALPix levels and IDs are whole numbers, and
  IDs are in range for their level.

For local input, rows with levels below 6 or above `--max-level` are ignored.
Malformed or inaccessible files, missing columns, non-integer HEALPix indices,
and out-of-range pixel IDs produce an error. Rows whose map values or tracer
counts are not finite are not used in map construction.

For large local tables, increase `--chunk-size` if memory allows. For Gaia
queries, `--query-batch-size` controls the number of pixel IDs sent per TAP
request.
