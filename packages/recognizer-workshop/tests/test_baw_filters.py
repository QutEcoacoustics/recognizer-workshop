from recognizer_workshop.app.services.baw_filters import (
    RECORDING_FILTER_FIELDS,
    format_filter_params_for_display,
    normalize_filter_dict,
)
from recognizer_workshop.ui.panel.components.native.filter_editor import (
    FILTER_MAP,
    KEY_MAP,
)


def test_panel_filter_map_uses_app_supported_filters():
    assert RECORDING_FILTER_FIELDS == {
        "projects.id": "Project IDs",
        "regions.id": "Region IDs",
        "sites.id": "Site IDs",
    }
    assert FILTER_MAP == {
        label: key for key, label in RECORDING_FILTER_FIELDS.items()
    }
    assert KEY_MAP is RECORDING_FILTER_FIELDS


def test_supported_filter_is_normalized_and_formatted():
    recording_filter = {"regions.id": {"in": ["11", 12]}}

    assert normalize_filter_dict(recording_filter) == {
        "regions.id": {"in": [11, 12]}
    }
    assert format_filter_params_for_display(recording_filter) == "Region IDs: 11, 12"
