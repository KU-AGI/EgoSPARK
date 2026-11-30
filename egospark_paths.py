"""Local paths of datasets, models and outputs.

Every script reads its default paths from configs/paths.yaml, or from the YAML file named by the
environment variable EGOSPARK_PATHS. Copy configs/paths.yaml, fill in the entries you need and set
EGOSPARK_PATHS to the copy. A command-line argument of a script, where it has one, overrides the default.

    from egospark_paths import path
    root = path('train_gt_root')                  # the value of train_gt_root
    labels = path('train_gt_root', 'labels')      # joined with further parts
"""
import os

REPO = os.path.dirname(os.path.abspath(__file__))
PATHS_FILE = os.environ.get('EGOSPARK_PATHS', os.path.join(REPO, 'configs', 'paths.yaml'))
_cache = None


def _load():
    global _cache
    if _cache is None:
        import yaml
        with open(PATHS_FILE) as f:
            _cache = yaml.safe_load(f) or {}
    return _cache


def path(key, *parts):
    """The value of `key` in the paths file (with ~ and $VARS expanded), joined with `parts`."""
    cfg = _load()
    if key not in cfg:
        raise KeyError('"%s" is not set in %s' % (key, PATHS_FILE))
    value = os.path.expandvars(os.path.expanduser(str(cfg[key])))
    return os.path.join(value, *parts) if parts else value
