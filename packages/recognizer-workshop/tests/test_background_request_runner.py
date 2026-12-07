import asyncio
import threading

from recognizer_workshop.ui.panel.utils.background_request_runner import BackgroundRequestRunner


def test_background_request_runner_only_publishes_latest_result():
    """Prevent a slow earlier request from replacing a newer result."""
    async def run_scenario():
        release_first = threading.Event()
        successes = []
        task_runner = BackgroundRequestRunner(on_success=successes.append)

        def first_operation():
            release_first.wait(timeout=2)
            return "first"

        first_task = task_runner.run(first_operation)
        second_task = task_runner.run(lambda: "second")

        await second_task
        release_first.set()
        await first_task

        return successes

    assert asyncio.run(run_scenario()) == ["second"]


def test_background_request_runner_invalidate_discards_result_and_reports_current_error():
    """Drop invalidated results while still reporting failures of current requests."""
    async def run_scenario():
        release_result = threading.Event()
        successes = []
        errors = []
        task_runner = BackgroundRequestRunner(
            on_success=successes.append,
            on_error=errors.append,
        )

        def delayed_result():
            release_result.wait(timeout=2)
            return "stale"

        stale_task = task_runner.run(delayed_result)
        task_runner.invalidate()
        release_result.set()
        await stale_task

        def fail():
            raise ValueError("current failure")

        await task_runner.run(fail)
        return successes, errors

    successes, errors = asyncio.run(run_scenario())

    assert successes == []
    assert len(errors) == 1
    assert str(errors[0]) == "current failure"


def test_background_request_runner_deduplicates_identical_in_flight_request():
    """Avoid duplicate work and notifications when the same request is in flight."""
    async def run_scenario():
        release_result = threading.Event()
        calls = []
        starts = []
        successes = []
        task_runner = BackgroundRequestRunner(
            on_start=lambda: starts.append(1),
            on_success=successes.append,
        )

        def operation(filter_params):
            calls.append(filter_params)
            release_result.wait(timeout=2)
            return filter_params

        first_task = task_runner.run(operation, {"regions.id": {"in": [11]}})
        second_task = task_runner.run(operation, {"regions.id": {"in": [11]}})
        await asyncio.sleep(0)
        release_result.set()
        await first_task

        return first_task is second_task, starts, calls, successes

    is_same_task, starts, calls, successes = asyncio.run(run_scenario())

    assert is_same_task
    assert starts == [1]
    assert calls == [{"regions.id": {"in": [11]}}]
    assert successes == [{"regions.id": {"in": [11]}}]


def test_background_request_runner_deduplicates_same_bound_method():
    """Match repeat calls via the same bound method, as the Database page passes one."""
    class Engine:
        def __init__(self):
            self.calls = 0
            self.release = threading.Event()

        def get_count(self, filter_params):
            self.calls += 1
            self.release.wait(timeout=2)
            return 1

    async def run_scenario():
        engine = Engine()
        task_runner = BackgroundRequestRunner()
        # Each `engine.get_count` access creates a new bound-method object.
        first_task = task_runner.run(engine.get_count, {"projects.id": {"in": [1]}})
        second_task = task_runner.run(engine.get_count, {"projects.id": {"in": [1]}})
        await asyncio.sleep(0)
        engine.release.set()
        await first_task
        return first_task is second_task, engine.calls

    is_same_task, calls = asyncio.run(run_scenario())

    assert is_same_task
    assert calls == 1


def test_background_request_runner_reuses_older_matching_request_after_newer_request():
    """Reuse an unfinished request when its input becomes current again."""
    async def run_scenario():
        release_first = threading.Event()
        release_second = threading.Event()
        calls = []
        successes = []
        task_runner = BackgroundRequestRunner(on_success=successes.append)

        def operation(filter_params):
            calls.append(filter_params["projects.id"]["in"][0])
            if filter_params["projects.id"]["in"][0] == 1:
                release_first.wait(timeout=2)
            else:
                release_second.wait(timeout=2)
            return filter_params["projects.id"]["in"][0]

        # Separately built dicts, so a match relies on == rather than identity.
        first_task = task_runner.run(operation, {"projects.id": {"in": [1]}})
        second_task = task_runner.run(operation, {"projects.id": {"in": [2]}})
        reused_task = task_runner.run(operation, {"projects.id": {"in": [1]}})
        await asyncio.sleep(0)

        release_first.set()
        await first_task
        await reused_task
        release_second.set()
        await second_task

        return calls, successes

    calls, successes = asyncio.run(run_scenario())

    assert calls.count(1) == 1
    assert calls.count(2) == 1
    assert successes == [1]


def test_background_request_runner_starts_new_identical_request_after_completion():
    """Fetch again after completion so old counts are not cached indefinitely."""
    async def run_scenario():
        calls = []
        task_runner = BackgroundRequestRunner()

        def operation():
            calls.append(1)
            return 1

        await task_runner.run(operation)
        await task_runner.run(operation)
        return calls

    assert asyncio.run(run_scenario()) == [1, 1]


def test_background_request_runner_deduplicates_identical_failure():
    """Report one error when identical in-flight requests share a failure."""
    async def run_scenario():
        release_result = threading.Event()
        calls = []
        errors = []
        task_runner = BackgroundRequestRunner(on_error=errors.append)

        def operation():
            calls.append(1)
            release_result.wait(timeout=2)
            raise ValueError("same failure")

        first_task = task_runner.run(operation)
        second_task = task_runner.run(operation)
        await asyncio.sleep(0)
        release_result.set()
        await first_task

        return first_task is second_task, calls, errors

    is_same_task, calls, errors = asyncio.run(run_scenario())

    assert is_same_task
    assert calls == [1]
    assert len(errors) == 1
    assert str(errors[0]) == "same failure"
