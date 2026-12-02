"""Run blocking UI operations and publish only each caller's latest result.

Each instance deduplicates identical in-flight calls for one caller. Newer,
different invocations supersede earlier results. Callbacks run on the asyncio
event loop, so UI code updates safely without blocking its event-loop thread.
"""

import asyncio
from collections.abc import Callable, Mapping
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
        self._in_flight: dict[tuple, asyncio.Task] = {}
        self._latest_key: tuple | None = None
        self._latest_task: asyncio.Task | None = None

    def invalidate(self) -> None:
        """Prevent an in-progress invocation from publishing its result."""
        self._generation += 1
        self._latest_key = None
        self._latest_task = None

    def run(self, operation: Callable[..., Any], *args, **kwargs) -> asyncio.Task:
        """Schedule an invocation and return its asyncio task."""
        key = self._request_key(operation, args, kwargs)
        if (
            key == self._latest_key
            and self._latest_task is not None
            and not self._latest_task.done()
        ):
            return self._latest_task

        self._generation += 1
        generation = self._generation
        if self._on_start is not None:
            self._on_start()

        operation_task = self._in_flight.get(key)
        if operation_task is not None and operation_task.done():
            self._in_flight.pop(key)
            operation_task = None
        if operation_task is None:
            operation_task = asyncio.create_task(
                asyncio.to_thread(operation, *args, **kwargs)
            )
            self._in_flight[key] = operation_task
            operation_task.add_done_callback(
                lambda completed, request_key=key: self._discard_in_flight(
                    request_key, completed
                )
            )

        task = asyncio.create_task(
            self._publish(generation, operation_task)
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        self._latest_key = key
        self._latest_task = task
        task.add_done_callback(
            lambda completed: self._clear_latest(completed)
        )
        return task

    async def _publish(
        self,
        generation: int,
        operation_task: asyncio.Task,
    ) -> None:
        try:
            result = await operation_task
        except Exception as exc:
            if generation == self._generation and self._on_error is not None:
                self._on_error(exc)
            return

        if generation == self._generation and self._on_success is not None:
            self._on_success(result)

    @classmethod
    def _request_key(
        cls,
        operation: Callable[..., Any],
        args: tuple,
        kwargs: dict,
    ) -> tuple:
        bound_self = getattr(operation, "__self__", None)
        bound_func = getattr(operation, "__func__", None)
        operation_key = (
            ("method", id(bound_self), bound_func)
            if bound_self is not None and bound_func is not None
            else ("callable", id(operation))
        )
        return (
            operation_key,
            cls._freeze(args),
            cls._freeze(kwargs),
        )

    @classmethod
    def _freeze(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            return (
                "mapping",
                tuple(
                    sorted(
                        (
                            (cls._freeze(key), cls._freeze(item))
                            for key, item in value.items()
                        ),
                        key=repr,
                    )
                ),
            )
        if isinstance(value, tuple):
            return ("tuple", tuple(cls._freeze(item) for item in value))
        if isinstance(value, list):
            return ("list", tuple(cls._freeze(item) for item in value))
        if isinstance(value, (set, frozenset)):
            items = (cls._freeze(item) for item in value)
            return ("set", tuple(sorted(items, key=repr)))

        try:
            hash(value)
        except TypeError:
            return ("object", type(value), repr(value))
        return ("value", type(value), value)

    def _discard_in_flight(
        self,
        key: tuple,
        completed: asyncio.Task,
    ) -> None:
        if self._in_flight.get(key) is completed:
            del self._in_flight[key]

    def _clear_latest(self, completed: asyncio.Task) -> None:
        if self._latest_task is completed:
            self._latest_key = None
            self._latest_task = None
