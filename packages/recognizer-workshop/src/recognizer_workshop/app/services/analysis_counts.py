from baw_helpers.baw_helpers import get_analysis_count

from recognizer_workshop.app.create_database.create_database import (
    BAW_ANALYSIS_JOB_ID,
    DEFAULT_BAW_ANALYSIS_NAME,
)


def get_database_analysis_count(api_client, filter_params: dict | bool) -> dict[str, int]:
    """Count source recordings and available embeddings for database creation."""
    if api_client is None:
        raise ValueError("BAW API client not initialized.")

    analysis_identifier = DEFAULT_BAW_ANALYSIS_NAME.rsplit("_", 1)[0]
    return get_analysis_count(
        api_client,
        filter_params,
        analysis_job_id=BAW_ANALYSIS_JOB_ID,
        analysis_identifier=analysis_identifier,
    )
