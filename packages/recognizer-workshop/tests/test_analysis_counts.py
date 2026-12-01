from unittest.mock import Mock

import pytest

from recognizer_workshop.app.services.analysis_counts import (
    get_database_analysis_count,
)


def test_get_database_analysis_count_combines_endpoint_specific_counts(monkeypatch):
    def model_count(_client, model, _filter):
        return 42 if model == "audio_recordings" else 17

    count = Mock(side_effect=model_count)
    monkeypatch.setattr(
        "recognizer_workshop.app.services.analysis_counts.get_record_count",
        count,
    )
    client = Mock()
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
            "status": {"eq": "finished"},
            "result": {"eq": "success"},
        },
    )


def test_get_database_analysis_count_supports_all_recordings(monkeypatch):
    def model_count(_client, model, _filter):
        return 42 if model == "audio_recordings" else 17

    count = Mock(side_effect=model_count)
    monkeypatch.setattr(
        "recognizer_workshop.app.services.analysis_counts.get_record_count",
        count,
    )

    get_database_analysis_count(Mock(), False)

    assert count.call_count == 2
    client = count.call_args_list[0].args[0]
    count.assert_any_call(client, "audio_recordings", {})
    count.assert_any_call(
        client,
        "analysis_jobs/3/items",
        {
            "scripts.analysis_identifier": {"eq": "perch-embeddings"},
            "status": {"eq": "finished"},
            "result": {"eq": "success"},
        },
    )


@pytest.mark.parametrize(
    "filter_params",
    [
        {"id": {"in": [21, 22]}},
        {"original_file_name": {"eq": "recording.wav"}},
    ],
)
def test_get_database_analysis_count_rejects_unsupported_keys(filter_params):
    with pytest.raises(ValueError, match="unsupported key"):
        get_database_analysis_count(
            Mock(),
            filter_params,
        )
