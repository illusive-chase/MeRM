from __future__ import annotations

import contextlib
from typing import Any, Iterable, Iterator, TypeVar

from rich.console import Console
from rich.progress import (
    BarColumn,
    DownloadColumn,
    MofNCompleteColumn,
    Progress,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)
from rich.theme import Theme

from merm.utils.decorator import cache as _cache

T = TypeVar('T')

class _EquivProtocol:
    def __call__(self, item: Iterable[T], /, **kwargs) -> Iterable[T]:
        return item

class _ConsoleProxy:

    def __init__(self) -> None:
        self._console = Console(
            theme=Theme({
                'progress.download': 'red',
                'progress.percentage': 'magenta',
                'progress.elapsed': 'cyan',
                'progress.remaining': 'bright_yellow'
            }),
        )
        self._time = None
        self._live = False

    def _set_live(self) -> None:
        assert not self._live, "Duplicated console context."
        self._live = True

@_cache(maxsize=1)
def _PROXY() -> _ConsoleProxy:
    return _ConsoleProxy()

@contextlib.contextmanager
def status(desc: str) -> Iterator[None]:
    live = _PROXY()._console.status('[bold][bright_yellow]' + desc, spinner='bouncingBall')
    _PROXY()._set_live()
    live.start()
    try:
        yield None
    finally:
        _PROXY()._live = False
        live.stop()

@contextlib.contextmanager
def progress(
    desc: str,
    *,
    transient: bool = False,
    wrap_file: bool = False,
    enabled: bool = True,
) -> Iterator[_EquivProtocol]:
    if enabled:
        progress = Progress(
            TextColumn('[bold][bright_yellow]' + desc),
            BarColumn(None),
            *([TransferSpeedColumn(), DownloadColumn()] if wrap_file else [MofNCompleteColumn()]),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=_PROXY()._console,
            transient=transient
        )
        _PROXY()._set_live()
        progress.start()
    try:
        if not enabled:
            yield _EquivProtocol()
        elif wrap_file:
            yield progress.wrap_file
        else:
            yield progress.track
    finally:
        if enabled:
            progress.stop()
            _PROXY()._live = False

def print(
    *objects: Any,
    sep: str = " ",
    end: str = "\n",
) -> None:
    _PROXY()._console.print(*objects, sep=sep, end=end)

