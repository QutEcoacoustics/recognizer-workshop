"""Run blocking UI operations in worker threads and publish only the latest result.

Each new invocation supersedes earlier invocations. Start, success, and error
callbacks run on the asyncio event loop, so UI code can update safely without
performing its blocking operation on the event-loop thread.
"""

import asyncio
from collections.abc import Callable
from typing import Any


class LatestThreadTask:
    """Run blocking callables in worker threads, accepting only the latest result."""

    def __init__(
        self,
        *,
        on_start: Callable[[], None] | None = None,
        on_success: Callable[[Any], None] | None = None,
        on_error: Callable[[Exception], None] | None = None,
    ):
        self._on_start = on_start
        self._on_success = on_success
        self._on_error = on_error
        self._generation = 0
        self._tasks: set[asyncio.Task] = set()

    def invalidate(self) -> None:
        """Prevent an in-progress invocation from publishing its result."""
        self._generation += 1

    def run(self, operation: Callable[..., Any], *args, **kwargs) -> asyncio.Task:
        """Schedule an invocation and return its asyncio task."""
        self._generation += 1
        generation = self._generation
        if self._on_start is not None:
            self._on_start()
        task = asyncio.create_task(
            self._run(generation, operation, *args, **kwargs)
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def _run(
        self,
        generation: int,
        operation: Callable[..., Any],
        *args,
        **kwargs,
    ) -> None:
        try:
            result = await asyncio.to_thread(operation, *args, **kwargs)
        except Exception as exc:
            if generation == self._generation and self._on_error is not None:
                self._on_error(exc)
            return

        if generation == self._generation and self._on_success is not None:
            self._on_success(result)
