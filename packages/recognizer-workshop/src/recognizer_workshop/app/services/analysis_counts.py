from concurrent.futures import ThreadPoolExecutor

from baw_helpers.baw_helpers import get_record_count

from recognizer_workshop.app.create_database.create_database import (
    BAW_ANALYSIS_JOB_ID,
    DEFAULT_BAW_ANALYSIS_NAME,
)
from recognizer_workshop.app.services.baw_filters import RECORDING_FILTER_FIELDS


def _recording_filter_for_availability(filter_params: dict | bool) -> dict:
    """Validate and unwrap the simple recording filter used by the UI."""
    if filter_params is False:
        return {}

    if not isinstance(filter_params, dict):
        raise ValueError("filter_params must be a dictionary or False.")

    if "filter" in filter_params:
        recording_filter = filter_params["filter"]
    else:
        recording_filter = filter_params

    if not isinstance(recording_filter, dict):
        raise ValueError("The recording filter must be a dictionary.")

    unsupported_keys = set(recording_filter) - RECORDING_FILTER_FIELDS.keys()
    if unsupported_keys:
        unsupported = ", ".join(sorted(unsupported_keys))
        raise ValueError(
            "Database availability counts support only configured recording "
            f"filters; got unsupported key(s): {unsupported}."
        )

    return recording_filter


def get_database_analysis_count(api_client, filter_params: dict | bool) -> dict[str, int]:
    """Count source recordings and available embeddings for database creation."""
    if api_client is None:
        raise ValueError("BAW API client not initialized.")

    recording_filter = _recording_filter_for_availability(filter_params)
    analysis_identifier = DEFAULT_BAW_ANALYSIS_NAME.rsplit("_", 1)[0]

    analysis_filter = {
        **recording_filter,
        "scripts.analysis_identifier": {"eq": analysis_identifier},
        "status": {"eq": "finished"},
        "result": {"eq": "success"},
    }

    with ThreadPoolExecutor(max_workers=2) as executor:
        recording_count_future = executor.submit(
            get_record_count,
            api_client,
            "audio_recordings",
            recording_filter,
        )
        analysis_count_future = executor.submit(
            get_record_count,
            api_client,
            f"analysis_jobs/{BAW_ANALYSIS_JOB_ID}/items",
            analysis_filter,
        )

        return {
            "audio_recording_count": recording_count_future.result(),
            "analysis_count": analysis_count_future.result(),
        }
