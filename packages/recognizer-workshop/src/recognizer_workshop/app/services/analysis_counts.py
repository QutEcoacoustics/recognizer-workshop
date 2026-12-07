from concurrent.futures import ThreadPoolExecutor

from baw_helpers.baw_helpers import get_record_count

from recognizer_workshop.app.services.baw_constants import (
    EmbeddingAnalysis,
    get_embedding_analysis,
)
from recognizer_workshop.app.services.baw_filters import RECORDING_FILTER_FIELDS


def _recording_filter_for_availability(filter_params: dict | bool) -> dict:
    """Unwrap and validate the editor's filter for both count endpoints.

    The same keys are sent to recordings and analysis items, where unsupported
    fields such as ``id`` could refer to different kinds of records.
    """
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


def _get_analysis_count(api_client, analysis: EmbeddingAnalysis, recording_filter: dict) -> int:
    """Count successful items that produced the embeddings we download."""
    # Results are downloaded from
    # ".../{script.analysis_identifier}_{provenance.version}/{result_filename}".
    # Filter on both parts: the provenance pins the model output (a script
    # revision keeps its provenance unless its output changes), and the
    # identifier excludes other scripts, e.g. a classifier, that share it.
    analysis_filter = {
        **recording_filter,
        "scripts.analysis_identifier": {"eq": analysis.analysis_identifier},
        "scripts.provenance_id": {"eq": analysis.provenance_id},
        "status": {"eq": "finished"},
        "result": {"eq": "success"},
    }
    return get_record_count(
        api_client,
        f"analysis_jobs/{analysis.analysis_job_id}/items",
        analysis_filter,
    )


def get_database_analysis_count(api_client, filter_params: dict | bool) -> dict[str, int]:
    """Count matching recordings and successful analysis items for the UI.

    The counts are separate because not every matching recording has an
    available result from the analysis used for database creation.
    """
    if api_client is None:
        raise ValueError("BAW API client not initialized.")

    recording_filter = _recording_filter_for_availability(filter_params)
    analysis = get_embedding_analysis(api_client.base_url)

    # Fetch both independent totals concurrently to reduce the wait for the UI.
    with ThreadPoolExecutor(max_workers=2) as executor:
        recording_count_future = executor.submit(
            get_record_count,
            api_client,
            "audio_recordings",
            recording_filter,
        )
        analysis_count_future = executor.submit(
            _get_analysis_count,
            api_client,
            analysis,
            recording_filter,
        )

        return {
            "audio_recording_count": recording_count_future.result(),
            "analysis_count": analysis_count_future.result(),
        }
