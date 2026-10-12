from argparse import Namespace
from pathlib import Path
import importlib.util

import pytest


SCRIPT_PATH = Path(__file__).parent.parent / "tge-opt-diy.py"
SPEC = importlib.util.spec_from_file_location("tge_opt_diy", SCRIPT_PATH)
tge_opt_diy = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tge_opt_diy)


def valid_args(tmp_path, remote=False):
    if remote:
        input_path = None
        longitude = 180.0
        latitude = 30.0
        radius = 10.0
    else:
        input_path = tmp_path / "input.csv"
        longitude = None
        latitude = None
        radius = None

    return Namespace(
        input=input_path,
        l=longitude,
        b=latitude,
        rad=radius,
        max_level=8,
        chunk_size=1000,
        query_batch_size=100,
        status_column=None,
        status_value=None,
    )


def test_local_arguments_are_valid(tmp_path):
    tge_opt_diy.validate_args(valid_args(tmp_path))


def test_remote_arguments_are_valid(tmp_path):
    tge_opt_diy.validate_args(valid_args(tmp_path, remote=True))


def test_input_or_cone_is_required(tmp_path):
    args = valid_args(tmp_path)
    args.input = None
    with pytest.raises(ValueError, match="Provide either --input"):
        tge_opt_diy.validate_args(args)


def test_local_input_and_cone_cannot_be_used_together(tmp_path):
    args = valid_args(tmp_path)
    args.l = 180.0
    args.b = 30.0
    args.rad = 10.0
    with pytest.raises(ValueError, match="Use either local --input or Gaia cone"):
        tge_opt_diy.validate_args(args)


def test_all_cone_arguments_must_be_provided(tmp_path):
    args = valid_args(tmp_path, remote=True)
    args.rad = None
    with pytest.raises(ValueError, match="--l, --b, and --rad must be provided together"):
        tge_opt_diy.validate_args(args)


@pytest.mark.parametrize(
    ("status_column", "status_value"),
    [("status", None), (None, 0)],
)
def test_status_filter_needs_both_arguments(tmp_path, status_column, status_value):
    args = valid_args(tmp_path)
    args.status_column = status_column
    args.status_value = status_value
    with pytest.raises(ValueError, match="--status-column and --status-value"):
        tge_opt_diy.validate_args(args)


def test_status_filter_is_only_allowed_for_local_input(tmp_path):
    args = valid_args(tmp_path, remote=True)
    args.status_column = "status"
    args.status_value = 0
    with pytest.raises(ValueError, match="can only be used with local --input"):
        tge_opt_diy.validate_args(args)


@pytest.mark.parametrize(
    ("max_level", "message"),
    [
        (tge_opt_diy.MIN_LEVEL - 1, f"max-level must be >= {tge_opt_diy.MIN_LEVEL}"),
        (tge_opt_diy.MAX_LEVEL + 1, f"max-level must be <= {tge_opt_diy.MAX_LEVEL}"),
    ],
)
def test_max_level_must_be_in_range(tmp_path, max_level, message):
    args = valid_args(tmp_path)
    args.max_level = max_level
    with pytest.raises(ValueError, match=message):
        tge_opt_diy.validate_args(args)


def test_chunk_size_must_be_positive(tmp_path):
    args = valid_args(tmp_path)
    args.chunk_size = 0
    with pytest.raises(ValueError, match="chunk-size must be >= 1"):
        tge_opt_diy.validate_args(args)


def test_query_batch_size_must_be_positive(tmp_path):
    args = valid_args(tmp_path)
    args.query_batch_size = 0
    with pytest.raises(ValueError, match="query-batch-size must be >= 1"):
        tge_opt_diy.validate_args(args)


@pytest.mark.parametrize(
    ("rad", "message"),
    [
        (0, "rad must be > 0"),
        (
            tge_opt_diy.MAX_REMOTE_RADIUS_DEG + 1,
            "exceeds remote-mode hard limit",
        ),
    ],
)
def test_remote_radius_must_be_within_limits(tmp_path, rad, message):
    args = valid_args(tmp_path, remote=True)
    args.rad = rad
    with pytest.raises(ValueError, match=message):
        tge_opt_diy.validate_args(args)
