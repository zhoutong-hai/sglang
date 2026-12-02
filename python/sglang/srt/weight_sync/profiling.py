"""Host wall timings around existing weight-load operations; no extra GPU fences."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from time import perf_counter


@contextmanager
def weight_load_stage(
    observer: Callable[[float, str], None] | None, source: str
) -> Iterator[None]:
    if observer is None:
        yield
        return
    start = perf_counter()
    try:
        yield
    finally:
        observer(perf_counter() - start, source)
