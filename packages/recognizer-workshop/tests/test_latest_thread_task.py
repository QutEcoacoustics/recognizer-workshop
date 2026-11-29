import asyncio
import threading

from recognizer_workshop.ui.panel.utils.latest_thread_task import LatestThreadTask


def test_latest_thread_task_only_publishes_latest_result():
    async def run_scenario():
        release_first = threading.Event()
        successes = []
        task_runner = LatestThreadTask(on_success=successes.append)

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


def test_latest_thread_task_invalidate_discards_result_and_reports_current_error():
    async def run_scenario():
        release_result = threading.Event()
        successes = []
        errors = []
        task_runner = LatestThreadTask(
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
