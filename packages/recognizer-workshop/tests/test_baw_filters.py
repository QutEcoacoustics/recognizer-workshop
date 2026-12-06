from unittest.mock import Mock

import pytest

from recognizer_workshop.app.services.analysis_counts import (
    get_database_analysis_count,
)
from recognizer_workshop.app.services.baw_filters import (
    format_filter_params_for_display,
    normalize_filter_dict,
)
from recognizer_workshop.ui.panel.components.native.filter_editor import (
    FILTER_MAP,
)


@pytest.mark.parametrize("key", list(FILTER_MAP.values()))
def test_editor_filter_types_are_accepted_by_availability_counts(monkeypatch, key):
    """Ensure every filter offered by the editor can be counted by the service."""
    count_records = Mock(return_value=1)
    monkeypatch.setattr(
        "recognizer_workshop.app.services.analysis_counts.get_record_count",
        count_records,
    )
    client = Mock()
    client.base_url = "https://api.ecosounds.org"
    recording_filter = {key: {"in": [1]}}

    get_database_analysis_count(client, recording_filter)

    count_records.assert_any_call(client, "audio_recordings", recording_filter)


def test_supported_filter_is_normalized_and_formatted():
    """Ensure string IDs normalize for comparison and display alongside integer IDs."""
    recording_filter = {"regions.id": {"in": ["11", 12]}}

    assert normalize_filter_dict(recording_filter) == {
        "regions.id": {"in": [11, 12]}
    }
    assert format_filter_params_for_display(recording_filter) == "Region IDs: 11, 12"
