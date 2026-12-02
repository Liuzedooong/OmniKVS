"""Measured H20 costs for Full's bounded wait decision."""
import json
from math import isfinite
from pathlib import Path

FIELDS = (
    "native_step_s", "mapped_extra_s_per_token", "restore_fixed_s", "restore_s_per_token",
)


def load_prices(path):
    data = json.loads(Path(path).read_bytes())
    if set(data) != {"evidence", *FIELDS} or not isinstance(data["evidence"], str) or not data["evidence"].strip():
        raise ValueError("Price table needs the four measured coefficients and an evidence reference")
    if not all(type(data[key]) in (float, int) and isfinite(data[key]) and data[key] > 0 for key in FIELDS):
        raise ValueError("H20 cost coefficients must be finite and positive")
    return data
