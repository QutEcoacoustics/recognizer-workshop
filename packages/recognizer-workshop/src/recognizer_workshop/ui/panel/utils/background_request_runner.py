"""Run blocking UI operations and publish only the latest result.

In situations where some user input triggers a potentially long-running operation like a server api request
and a callback is invoked after the response comes back, this class ensures that only the latest result
invokes the callback. 

1. Deduplicate identical in-flight calls
Each instance deduplicates identical in-flight calls: If a caller repeatedly 
requests the same operation with the same arguments before the first items resolve, 
only the first response triggers the callback executed - subsequent identical requests are ignored.

2. Discard stale responses if a newer request has been made in the meantime. 
If a request is made and while still in progress another request is made with different arguments, 
the result of the first request is discarded and only the latest result is published.
This is for example if a user quickly changes filter settings in a UI: only the result of the latest filter is applied. This 
stops the earlier result from showing while the newer one is still pending, which could be confusing. 

"""

import asyncio
from collections.abc import Callable
from typing import Any


class BackgroundRequestRunner:
    """Long-lived runner for repeated blocking requests from one UI component, with one single callback for completion. 
    """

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

        # gets incremented for each new request, ensuring only the latest result is published.
        self._generation = 0
        self._tasks: set[asyncio.Task] = set()

        # Worker-thread fetches still running, as (request, fetch task) pairs.
        # A list searched with == rather than a dict, because dict keys must be
        # hashable and the filter arguments are dicts/lists. It stays tiny.
        self._in_flight: list[tuple[tuple, asyncio.Task]] = []

        # The (operation, args, kwargs) of the latest run() and the task handling it,
        # used to ignore repeat calls with equal arguments while it is still running.
        self._latest_request: tuple | None = None
        self._latest_task: asyncio.Task | None = None

    def invalidate(self) -> None:
        """
        Incrememnt the generation counter so any in-progress results with lower generation numbers can 
        be considered stale and ignored. Clear latest request and latest task, so subsequent calls will be treated as new requests.

        This can be called by the consumer if something happens so that any in-progress results should be considered stale. 
        """
        self._generation += 1
        self._latest_request = None
        self._latest_task = None

    def run(self, operation: Callable[..., Any], *args, **kwargs) -> asyncio.Task:
        """Run an operation in a worker thread, unless the latest request is identical and still in progress.

        When the operation completes, call the appropriate callback (success or error) if this request is still current.
        If it's not still current, don't call the callback and let the result be discarded. 

        An operation is considered non-current if a newer request has been made or if the runner has been explicitly invalidated

        Args:
            operation: Blocking callable to run in a worker thread. It must not
                update UI widgets; use the configured callbacks for that.
            *args and **kwargs are the arguments of ``operation``.

        Returns:
            An asyncio task that waits for the operation and invokes the
            configured callback.  This is mainly used for tests, normal operation typically relies on the 
            callbacks rather than awaiting this task.
        """
        # Compared with ==, so equal dicts/lists built separately (e.g. the same
        # filter re-parsed on each event) match, and so does the same bound method.
        # Note: == does not distinguish False from 0 (or True from 1 and 1.0), so
        # e.g. {"x": False} and {"x": 0} count as the same request. This doesn't
        # matter for filter payloads, and a sensible schema shouldn't give such
        # values different meanings for the same property anyway.
        request = (operation, args, kwargs)

        # If the current request matches the latest one and it's still running, reuse it
        # i.e. return the existing task so the callback is only invoked when that exiting task completes. 
        if (
            request == self._latest_request
            and self._latest_task is not None
            and not self._latest_task.done()
        ):
            return self._latest_task

        # Increment the generation so that previous requests will be considered stale when they return
        self._generation += 1
        generation = self._generation

        # invoke the on_start callback if it is defined. 
        if self._on_start is not None:
            self._on_start()

        # A filter can change A -> B -> A before A finishes; reuse A's running
        # fetch, but with the new generation so its result can still be shown.
        fetch_task = self._find_in_flight(request)
        if fetch_task is None:
            fetch_task = asyncio.create_task(
                asyncio.to_thread(operation, *args, **kwargs)
            )
            self._in_flight.append((request, fetch_task))
            fetch_task.add_done_callback(self._discard_in_flight)

        task = asyncio.create_task(self._publish(generation, fetch_task))
        # Retain publishing tasks until completion even if callers ignore them.
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        self._latest_request = request
        self._latest_task = task
        task.add_done_callback(
            lambda completed: self._clear_latest(completed)
        )
        return task

    async def _publish(
        self,
        generation: int,
        fetch_task: asyncio.Task,
    ) -> None:
        """Publish success or failure only if this request is still current."""
        try:
            result = await fetch_task
        except Exception as exc:
            if generation == self._generation and self._on_error is not None:
                self._on_error(exc)
            return

        if generation == self._generation and self._on_success is not None:
            self._on_success(result)

    def _find_in_flight(self, request: tuple) -> asyncio.Task | None:
        for in_flight_request, fetch_task in self._in_flight:
            if in_flight_request == request and not fetch_task.done():
                return fetch_task
        return None

    def _discard_in_flight(self, completed: asyncio.Task) -> None:
        self._in_flight = [
            entry for entry in self._in_flight if entry[1] is not completed
        ]

    def _clear_latest(self, completed: asyncio.Task) -> None:
        if self._latest_task is completed:
            self._latest_request = None
            self._latest_task = None
