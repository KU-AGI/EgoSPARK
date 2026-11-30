"""JSON output helper of caption_merge_judge.py: dump_json writes standard JSON (NaN / inf -> null, numpy scalars ->
Python numbers)."""
import json
import math


def _clean(value):
    """NaN / inf -> None and numpy scalars -> Python, so the output is standard JSON."""
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if hasattr(value, 'item') and not isinstance(value, (list, dict, str)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def dump_json(path, results):
    """results: {name: {"summary": ..., "samples": [...]}}"""
    with open(path, 'w') as f:
        json.dump(_clean(results), f, indent=2, ensure_ascii=False)
