"""Reading and writing the ``.npz`` caches that make experiments re-runnable.

Every expensive experiment writes its results to ``output/<name>.npz`` and
reads them back on the next run, exactly as the original script did.  Arrays
are stored under descriptive names rather than the positional ``arr_0``,
``arr_1`` keys the original used, so a cache file documents itself.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Mapping

import numpy as np


def load_npz(path: str | Path) -> dict[str, np.ndarray]:
    """Return every array stored in ``path`` as a ``{name: array}`` dict."""
    path = Path(path)
    with np.load(path) as handle:
        return {name: handle[name] for name in handle.files}


def save_npz(path: str | Path, arrays: Mapping[str, np.ndarray]) -> Path:
    """Write ``arrays`` to ``path``, creating the parent directory if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    return path


def cached_npz(
    path: str | Path,
    compute: Callable[[], Mapping[str, np.ndarray]],
    *,
    refresh: bool = False,
    label: str | None = None,
) -> dict[str, np.ndarray]:
    """Return the arrays cached in ``path``, computing and storing them if absent.

    Parameters
    ----------
    path
        Cache file.  Its parent directory is created when the cache is written.
    compute
        Called only when the cache is missing or ``refresh`` is true.
    refresh
        Recompute even if ``path`` exists.
    label
        Name used in the printed progress message; defaults to ``path.name``.
    """
    path = Path(path)
    name = label or path.name
    if path.exists() and not refresh:
        print(f"[cache] loaded {name} from {path}")
        return load_npz(path)

    arrays = dict(compute())
    save_npz(path, arrays)
    print(f"[cache] wrote {name} to {path}")
    return arrays
