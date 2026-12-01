"""
Crash-tolerant multiprocessing map with progress, ordered results, and per-worker GPU pinning.

``multiprocessing.Pool`` cannot survive a worker dying hard (native abort on failed malloc,
segfault, OOM/cgroup kill): it respawns the worker but the in-flight task is never resubmitted, so
``imap`` blocks forever — observed as an end-of-run deadlock in long data-prep jobs. The
implementation here manages worker processes explicitly, with per-worker task assignment so the
parent always knows exactly which items a dead worker was holding: those items are requeued (up to
``max_task_retries`` crashes per chunk, then a loud ``RuntimeError`` instead of a silent hang) and
the worker slot is respawned with its original initializer arguments (preserving GPU pinning).
"""

from __future__ import annotations

import queue as _queue
import traceback
from collections import deque
from functools import partial
from typing import (
    Any,
    Callable,
    Concatenate,
    Iterator,
    List,
    Optional,
    ParamSpec,
    Sequence,
    Tuple,
    TypeVar,
)

import torch
import torch.multiprocessing as mp

from merm.utils import console

T = TypeVar('T')
R = TypeVar('R')
P = ParamSpec('P')

_POLL_SECONDS = 0.5
_IDLE_RESPAWNS_PER_SLOT = 2  # deaths outside any task (e.g. initializer crash) before giving up


def _pin_cuda_device(gpu_id: int) -> None:
    torch.cuda.set_device(torch.device(f'cuda:{gpu_id}'))


def _worker_loop(
    fn: Callable[[T], R],
    inbox: mp.Queue,
    outbox: mp.Queue,
    slot: int,
    initializer: Optional[Callable[[Any], None]],
    init_arg: Any,
) -> None:
    """Process chunks from ``inbox`` until a ``None`` sentinel; report to ``outbox``."""
    if initializer is not None:
        initializer(init_arg)
    while True:
        task = inbox.get()
        if task is None:
            return
        chunk_id, chunk = task
        try:
            out = [(idx, fn(item)) for idx, item in chunk]
        except Exception:  # noqa: BLE001 — reported to the parent, which raises
            outbox.put(('error', slot, chunk_id, traceback.format_exc()))
            continue
        outbox.put(('done', slot, chunk_id, out))


class _WorkerFleet:

    """Explicitly-managed worker processes with exact in-flight task attribution."""

    def __init__(
        self,
        fn: Callable[[T], R],
        num_workers: int,
        *,
        initializer: Optional[Callable[[Any], None]],
        init_args: Optional[List[Any]],
        max_task_retries: int,
    ) -> None:
        self.fn = fn
        self.ctx = mp.get_context('spawn')
        self.outbox: mp.Queue = self.ctx.Queue()
        self.initializer = initializer
        self.init_args = init_args if init_args is not None else [None] * num_workers
        self.max_task_retries = max_task_retries
        self.inboxes: List[mp.Queue] = [self.ctx.Queue() for _ in range(num_workers)]
        self.procs: List[Optional[mp.Process]] = [None] * num_workers
        self.holding: List[Optional[int]] = [None] * num_workers
        self.idle_respawns = [0] * num_workers
        for slot in range(num_workers):
            self._spawn(slot)

    def _spawn(self, slot: int) -> None:
        proc = self.ctx.Process(
            target=_worker_loop,
            args=(self.fn, self.inboxes[slot], self.outbox, slot, self.initializer, self.init_args[slot]),
            daemon=True,
        )
        proc.start()
        self.procs[slot] = proc

    def run(self, chunks: List[List[Tuple[int, T]]]) -> Iterator[Tuple[int, R]]:
        """
        Yield ``(index, result)`` pairs in completion order; crash-retry, raise on fn errors.

        Chunks execute at-least-once: a worker dying right after reporting a chunk can cause a
        benign duplicate execution (the second result is ignored via ``done`` bookkeeping).
        """
        pending = deque(range(len(chunks)))
        crashes = [0] * len(chunks)
        done = [False] * len(chunks)
        completed = 0
        try:
            self._dispatch(pending, chunks)
            while completed < len(chunks):
                # drain everything available before the liveness sweep, so a 'done' sent by a
                # worker that died right afterwards is not mis-attributed as a crashed task
                messages = []
                try:
                    messages.append(self.outbox.get(timeout=_POLL_SECONDS))
                    while True:
                        messages.append(self.outbox.get_nowait())
                except _queue.Empty:
                    pass
                for kind, slot, chunk_id, payload in messages:
                    if self.holding[slot] == chunk_id:
                        self.holding[slot] = None
                    if kind == 'error':
                        raise RuntimeError(f'parallel worker failed on chunk {chunk_id}:\n{payload}')
                    if not done[chunk_id]:
                        done[chunk_id] = True
                        completed += 1
                        yield from payload
                self._sweep_dead(pending, chunks, crashes, done)
                self._dispatch(pending, chunks)
        finally:
            self._shutdown()

    def _dispatch(self, pending: deque, chunks: List[List[Tuple[int, T]]]) -> None:
        for slot, proc in enumerate(self.procs):
            if not pending:
                return
            if self.holding[slot] is None and proc is not None and proc.is_alive():
                chunk_id = pending.popleft()
                self.holding[slot] = chunk_id
                self.inboxes[slot].put((chunk_id, chunks[chunk_id]))

    def _sweep_dead(
        self,
        pending: deque,
        chunks: List[List[Tuple[int, T]]],
        crashes: List[int],
        done: List[bool],
    ) -> None:
        for slot, proc in enumerate(self.procs):
            if proc is None or proc.is_alive():
                continue
            held, self.holding[slot] = self.holding[slot], None
            if held is not None and done[held]:
                self._spawn(slot)  # died after reporting its chunk: nothing lost, just replace it
                continue
            if held is not None:
                crashes[held] += 1
                if crashes[held] > self.max_task_retries:
                    indices = [idx for idx, _ in chunks[held]]
                    raise RuntimeError(
                        f'items {indices} crashed a worker {crashes[held]} times '
                        f'(last exitcode {proc.exitcode}); likely OOM or a native crash on these items'
                    )
                console.print(
                    f'[yellow][parallel] worker died (exitcode {proc.exitcode}) while processing '
                    f'chunk {held}; requeued (crash {crashes[held]}/{self.max_task_retries})[/yellow]'
                )
                pending.appendleft(held)
            else:
                self.idle_respawns[slot] += 1
                if self.idle_respawns[slot] > _IDLE_RESPAWNS_PER_SLOT:
                    raise RuntimeError(
                        f'worker slot {slot} keeps dying outside any task '
                        f'(exitcode {proc.exitcode}); check the initializer / environment'
                    )
            self._spawn(slot)

    def _shutdown(self) -> None:
        for slot, proc in enumerate(self.procs):
            if proc is not None and proc.is_alive():
                try:
                    self.inboxes[slot].put_nowait(None)
                except _queue.Full:
                    pass
        for proc in self.procs:
            if proc is not None:
                proc.join(timeout=2.0)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=2.0)
        for q in (*self.inboxes, self.outbox):
            q.close()
            q.cancel_join_thread()


def _run_fleet(
    fn: Callable[[T], R],
    lst: Sequence[T],
    *,
    chunk_size: int,
    num_workers: int,
    initializer: Optional[Callable[[Any], None]] = None,
    init_args: Optional[List[Any]] = None,
    max_task_retries: int = 3,
    progress: Optional[str] = None,
) -> List[R]:
    if len(lst) == 0:
        return []
    indexed = list(enumerate(lst))
    chunks = [indexed[i:i + chunk_size] for i in range(0, len(indexed), chunk_size)]
    num_workers = max(1, min(num_workers, len(chunks)))
    if init_args is not None:
        init_args = init_args[:num_workers]
    fleet = _WorkerFleet(
        fn, num_workers,
        initializer=initializer, init_args=init_args, max_task_retries=max_task_retries,
    )
    results: List[Optional[R]] = [None] * len(lst)
    with console.progress(progress, enabled=progress is not None) as ptrack:
        for idx, result in ptrack(fleet.run(chunks), total=len(lst)):
            results[idx] = result
    return results  # every index filled: run() only completes after all chunks succeed


def parallel(
    fn: Callable[Concatenate[T, P], R],
    *,
    chunk_size: int = 1,
    num_processes: Optional[int] = None,
    max_task_retries: int = 3,
    progress: Optional[str] = None,
) -> Callable[Concatenate[Sequence[T], P], List[R]]:
    """CPU parallel map preserving input order; see the module docstring for crash semantics."""

    def wrapper(lst: Sequence[T], **kwargs: P.kwargs) -> List[R]:
        return _run_fleet(
            partial(fn, **kwargs), lst,
            chunk_size=chunk_size,
            num_workers=num_processes if num_processes is not None else mp.cpu_count(),
            max_task_retries=max_task_retries,
            progress=progress,
        )

    return wrapper


def parallel_with_cuda_balance(
    fn: Callable[Concatenate[T, P], R],
    *,
    chunk_size: int = 1,
    num_processes_per_gpu: int = 1,
    device_ids: Optional[List[int]] = None,
    max_task_retries: int = 3,
    progress: Optional[str] = None,
) -> Callable[Concatenate[Sequence[T], P], List[R]]:
    """Like :func:`parallel`, with workers pinned round-robin to GPUs (respawn keeps the pin)."""

    if device_ids is None:
        device_ids = list(range(torch.cuda.device_count()))

    def wrapper(lst: Sequence[T], **kwargs: P.kwargs) -> List[R]:
        num_workers = len(device_ids) * num_processes_per_gpu
        if num_workers == 0:
            raise RuntimeError('No CUDA devices available for parallel execution.')
        # slot -> gpu id, grouped by gpu: gpu0 x n_per_gpu, gpu1 x n_per_gpu, ...
        init_args = [device_ids[slot // num_processes_per_gpu] for slot in range(num_workers)]
        return _run_fleet(
            partial(fn, **kwargs), lst,
            chunk_size=chunk_size,
            num_workers=num_workers,
            initializer=_pin_cuda_device,
            init_args=init_args,
            max_task_retries=max_task_retries,
            progress=progress,
        )

    return wrapper
