"""Restricted pickle loading for local model artifacts.

Unpickling attacker-controlled bytes can execute arbitrary code. Loaders in
this project only reconstruct numpy arrays and a small set of known types.
"""

from __future__ import annotations

import pickle
from typing import BinaryIO, Iterable, Tuple

AllowedGlobal = Tuple[str, str]

_DEFAULT_ALLOWED_GLOBALS: frozenset[AllowedGlobal] = frozenset(
    {
        ("numpy", "dtype"),
        ("numpy", "ndarray"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "scalar"),
    }
)


class RestrictedUnpickler(pickle.Unpickler):
    """Unpickler that only imports an explicit allowlist of globals."""

    def __init__(
        self,
        file: BinaryIO,
        *,
        extra_globals: Iterable[AllowedGlobal] = (),
    ) -> None:
        super().__init__(file)
        self._allowed = set(_DEFAULT_ALLOWED_GLOBALS)
        self._allowed.update(extra_globals)

    def find_class(self, module: str, name: str):
        if (module, name) not in self._allowed:
            raise pickle.UnpicklingError(
                f"refusing to deserialize untrusted global {module}.{name}"
            )
        return super().find_class(module, name)


def load_restricted_pickle(
    file: BinaryIO,
    *,
    extra_globals: Iterable[AllowedGlobal] = (),
):
    """Load a pickle stream after restricting reconstructable globals."""
    return RestrictedUnpickler(file, extra_globals=extra_globals).load()
