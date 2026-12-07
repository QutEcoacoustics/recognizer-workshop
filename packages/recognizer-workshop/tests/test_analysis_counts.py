from unittest.mock import Mock

import pytest

from recognizer_workshop.app.services.baw_constants import get_embedding_analysis
from recognizer_workshop.app.services.analysis_counts import (
    get_database_analysis_count,
)

ECOSOUNDS_API = "https://api.ecosounds.org"


def _mock_client():
    client = Mock()
    client.base_url = ECOSOUNDS_API
    return client


def _mock_record_counts(monkeypatch):
    """Stub count requests so tests can inspect filters without HTTP."""
    def model_count(_client, model, _filter):
        return 42 if model == "audio_recordings" else 17

    count = Mock(side_effect=model_count)
    monkeypatch.setattr(
        "recognizer_workshop.app.services.analysis_counts.get_record_count",
        count,
    )
    return count


@pytest.mark.parametrize(
    "api_url",
    [ECOSOUNDS_API, "api.ecosounds.org", "https://api.ecosounds.org/"],
)
def test_get_embedding_analysis_resolves_workbench_from_api_url(api_url):
    """Config URLs may omit the scheme, so match on hostname."""
    analysis = get_embedding_analysis(api_url)

    assert analysis.workbench == "ecosounds"
    assert analysis.analysis_job_id == 3
    assert analysis.analysis_name == "perch-embeddings_4"
    assert analysis.provenance_id == 1
    assert analysis.result_filename == "embeddings.parquet"


@pytest.mark.parametrize(
    ("api_url", "message"),
    [
        ("https://api.acousticobservatory.org", "not available on the a2o workbench"),
        ("https://api.example.org", "No workbench is configured"),
    ],
)
def test_get_embedding_analysis_rejects_unconfigured_workbenches(api_url, message):
    """Never fall back to another workbench's analysis job."""
    with pytest.raises(ValueError, match=message):
        get_embedding_analysis(api_url)


def test_get_database_analysis_count_rejects_unconfigured_workbench_before_requests(
    monkeypatch,
):
    count = _mock_record_counts(monkeypatch)
    client = _mock_client()
    client.base_url = "https://api.acousticobservatory.org"

    with pytest.raises(ValueError, match="not available"):
        get_database_analysis_count(client, False)

    count.assert_not_called()


def test_get_database_analysis_count_combines_endpoint_specific_counts(monkeypatch):
    """Ensure the UI receives both totals and analysis counts use the configured provenance."""
    count = _mock_record_counts(monkeypatch)
    client = _mock_client()
    recording_filter = {"regions.id": {"in": [11, 12]}}

    result = get_database_analysis_count(client, recording_filter)

    assert result == {
        "audio_recording_count": 42,
        "analysis_count": 17,
    }
    assert count.call_count == 2
    count.assert_any_call(client, "audio_recordings", recording_filter)
    count.assert_any_call(
        client,
        "analysis_jobs/3/items",
        {
            **recording_filter,
            "scripts.analysis_identifier": {"eq": "perch-embeddings"},
            "scripts.provenance_id": {"eq": 1},
            "status": {"eq": "finished"},
            "result": {"eq": "success"},
        },
    )
    client.baw_filter.assert_not_called()


def test_get_database_analysis_count_supports_all_recordings(monkeypatch):
    """The wildcard must count all recordings while still restricting analysis results."""
    count = _mock_record_counts(monkeypatch)
    client = _mock_client()

    get_database_analysis_count(client, False)

    assert count.call_count == 2
    count.assert_any_call(client, "audio_recordings", {})
    count.assert_any_call(
        client,
        "analysis_jobs/3/items",
        {
            "scripts.analysis_identifier": {"eq": "perch-embeddings"},
            "scripts.provenance_id": {"eq": 1},
            "status": {"eq": "finished"},
            "result": {"eq": "success"},
        },
    )


@pytest.mark.integration
def test_get_database_analysis_count_live(prod_api_client):
    """Smoke-test the real API's filter fields and totals for a known project."""
    counts = get_database_analysis_count(
        prod_api_client,
        {"projects.id": {"in": [1189]}},
    )

    assert counts["audio_recording_count"] > 0
    assert 0 < counts["analysis_count"] <= counts["audio_recording_count"]


@pytest.mark.parametrize(
    "filter_params",
    [
        {"id": {"in": [21, 22]}},
        {"original_file_name": {"eq": "recording.wav"}},
    ],
)
def test_get_database_analysis_count_rejects_unsupported_keys(filter_params):
    """Avoid applying recording-specific keys to a different analysis-item field."""
    with pytest.raises(ValueError, match="unsupported key"):
        get_database_analysis_count(
            Mock(),
            filter_params,
        )
