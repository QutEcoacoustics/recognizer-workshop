from unittest.mock import MagicMock

from recognizer_workshop.ui.panel.components.native.filter_editor import FilterEditor

REGION_FILTER = {"regions.id": {"in": [11, 12]}}


def _make_vm(db_filters=None):
    vm = MagicMock()
    vm.eng.db = object() if db_filters is not None else None
    vm.eng.get_baw_filters.return_value = db_filters
    return vm


def test_constructor_seed_populates_value_without_firing_on_change():
    """Avoid notifying a page before its editor has finished being constructed."""
    changes = []

    editor = FilterEditor(_make_vm([REGION_FILTER]), on_change=changes.append)

    assert editor.value == [REGION_FILTER]
    assert changes == []


def test_seed_from_db_fires_on_change_only_when_it_populates():
    """Refresh counts for a newly seeded filter, but not for repeated seeds."""
    changes = []
    vm = _make_vm(None)
    editor = FilterEditor(vm, on_change=changes.append)
    assert editor.value == []

    vm.eng.db = object()
    vm.eng.get_baw_filters.return_value = [REGION_FILTER]
    editor.seed_from_db()
    assert changes == [[REGION_FILTER]]

    editor.seed_from_db()
    assert changes == [[REGION_FILTER]]


def test_save_fires_on_change_after_on_save():
    """Run change listeners after the save hook has accepted the filter."""
    events = []
    editor = FilterEditor(
        _make_vm(None),
        on_save=lambda f: events.append(("save", f)),
        on_change=lambda f: events.append(("change", f)),
    )
    editor._filter_type_select.value = "regions.id"
    editor._ids_input.value = "11, 12"

    editor._save()

    assert editor.value == [REGION_FILTER]
    assert events == [("save", [REGION_FILTER]), ("change", [REGION_FILTER])]


def test_failed_on_save_does_not_fire_on_change():
    """Do not announce a filter change if persistence rejected the save."""
    changes = []

    def failing_save(_filters):
        raise RuntimeError("persist failed")

    editor = FilterEditor(_make_vm(None), on_save=failing_save, on_change=changes.append)
    editor._filter_type_select.value = "regions.id"
    editor._ids_input.value = "11, 12"

    editor._save()

    assert editor.value == []
    assert changes == []


def test_set_value_fires_on_change_only_when_value_differs():
    """Refresh listeners for real changes, including switching to the wildcard."""
    changes = []
    editor = FilterEditor(_make_vm(None), on_change=changes.append)

    editor.set_value([REGION_FILTER])
    editor.set_value([REGION_FILTER])
    editor.set_value([False])

    assert changes == [[REGION_FILTER], [False]]
