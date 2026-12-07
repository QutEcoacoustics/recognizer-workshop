from __future__ import annotations

from typing import Mapping

# For simplicity we only support filters that use exactly one of these fields. 
# this is because the filter may be reused by the events service, and this just makes it easier to ensure compatibility.
# we also do some normalization to use a 'in' list for all supported fields, and this again makes it simpler to do this. 
RECORDING_FILTER_FIELDS: dict[str, str] = {
    "projects.id": "Project IDs",
    "regions.id": "Region IDs",
    "sites.id": "Site IDs",
}

DEFAULT_FILTER_DISPLAY_LABELS = RECORDING_FILTER_FIELDS


def parse_csv_ints(value: str | None) -> list[int] | None:
    if value is None:
        return None

    text = value.strip()
    if not text:
        return None

    try:
        ids = [int(part.strip()) for part in text.split(",") if part.strip()]
    except ValueError:
        return None

    return ids or None


def normalize_filter_dict(filter_dict: Mapping | None) -> dict[str, dict[str, list[int]]] | None:
    """Normalize a supported recording filter for UI comparison and display.

    Keep only fields declared in ``RECORDING_FILTER_FIELDS`` whose predicate
    contains an ``in`` list, and convert all ID values to integers. This gives
    the filter editor a stable representation even when persisted or externally
    supplied filters contain string IDs or additional fields.
    """
    if not filter_dict:
        return None

    normalized: dict[str, dict[str, list[int]]] = {}
    for key in RECORDING_FILTER_FIELDS:
        payload = filter_dict.get(key)
        if not isinstance(payload, Mapping):
            continue

        in_values = payload.get("in")
        if in_values is None:
            continue

        try:
            ids = [int(item) for item in in_values]
        except (TypeError, ValueError):
            continue

        if ids:
            normalized[key] = {"in": ids}

    return normalized or None


def normalize_first_filter(filters: list[Mapping] | None) -> dict[str, dict[str, list[int]]] | None:
    if not filters:
        return None
    first = filters[0]
    if not isinstance(first, Mapping):
        return None
    return normalize_filter_dict(first)


def format_filter_params_for_display(
    filter_params: Mapping | None,
    fallback_name: str = "Filter",
    *,
    key_labels: Mapping[str, str] | None = None,
    delimiter: str = " + ",
) -> str:
    """Convert filter parameters into a human-readable text summary.

    This helper is intentionally UI-agnostic so it can be shared by Panel views,
    CLI output, and logs.
    """
    normalized = normalize_filter_dict(filter_params)
    if not normalized:
        return fallback_name

    labels = key_labels or DEFAULT_FILTER_DISPLAY_LABELS
    parts: list[str] = []

    for key in RECORDING_FILTER_FIELDS:
        payload = normalized.get(key)
        if not payload:
            continue
        ids = payload.get("in") or []
        ids_str = ", ".join(map(str, ids))
        parts.append(f"{labels.get(key, key)}: {ids_str}")

    return delimiter.join(parts) if parts else fallback_name
