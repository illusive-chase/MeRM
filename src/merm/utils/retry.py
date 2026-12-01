"""Retry-with-backoff wrapper for flaky calls (mirror downloads, transient network/IO errors)."""

from __future__ import annotations

import itertools
import time
from functools import wraps
from typing import Callable, Optional, ParamSpec, Tuple, Type, TypeVar

from merm.utils import console

R = TypeVar('R')
P = ParamSpec('P')


def retry(
    fn: Callable[P, R],
    *,
    retries: int = 0,
    wait: float = 30.0,
    max_wait: float = 300.0,
    exceptions: Tuple[Type[Exception], ...] = (Exception,),
    label: Optional[str] = None,
) -> Callable[P, R]:
    """
    Wrap ``fn`` to retry on ``exceptions`` with linear backoff (``min(wait * attempt, max_wait)``).

    ``retries`` counts extra attempts after the first failure; ``0`` retries forever — use it for
    unattended bulk jobs where the only sane response to a flaky remote is to keep waiting. Each
    failure is reported with ``label`` (defaults to the function name) so a permanently failing
    call is visible in the logs rather than a silent spin.
    """
    name = label or getattr(fn, '__name__', 'call')

    @wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        for attempt in itertools.count(1):
            try:
                return fn(*args, **kwargs)
            except exceptions as e:
                if retries > 0 and attempt > retries:
                    raise
                delay = min(wait * attempt, max_wait)
                console.print(f'[yellow]WARN[/yellow] {name} failed ({type(e).__name__}: {e}), '
                              f'retry {attempt} in {delay:.0f}s')
                time.sleep(delay)
        raise AssertionError('unreachable')  # itertools.count never ends

    return wrapper
