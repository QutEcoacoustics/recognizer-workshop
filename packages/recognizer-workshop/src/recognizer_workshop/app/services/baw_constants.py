"""Embedding models and the BAW analyses that provide their embeddings.

These are facts about each model and each workbench's analysis jobs, so they
live in source code rather than in user settings.
"""

from dataclasses import dataclass
from urllib.parse import urlparse

from baw_helpers.settings import baw_settings

DEFAULT_EMBEDDING_MODEL = "perch_8"

# Keyed by perch-hoplite model preset name, then by workbench name as used in
# baw_settings.domains. A workbench missing from "workbenches" has no analysis
# job for that model.
EMBEDDING_MODELS = {
    "perch_8": {
        # Packaged file in resources/embedding_configs that describes the model.
        "embedding_config": "perch-embeddings_4",
        "result_filename": "embeddings.parquet",
        "workbenches": {
            "ecosounds": {
                "analysis_job_id": 3,
                "analysis_identifier": "perch-embeddings",
                # Provenance 1 is "Perch" version "4" (Perch v1 / perch_8).
                "provenance_id": 1,
                "provenance_version": "4",
            },
        },
    },
}


@dataclass(frozen=True)
class EmbeddingAnalysis:
    """Where one model's embeddings can be found on one workbench."""

    embedding_model: str
    workbench: str
    analysis_job_id: int
    analysis_identifier: str
    provenance_id: int
    provenance_version: str
    result_filename: str

    @property
    def analysis_name(self) -> str:
        # BAW names result folders "{script.analysis_identifier}_{provenance.version}".
        return f"{self.analysis_identifier}_{self.provenance_version}"


def _hostname(url: str) -> str | None:
    # Configured URLs may omit the scheme, e.g. "api.ecosounds.org".
    return urlparse(url if "://" in url else f"https://{url}").hostname


def workbench_for_api_url(api_url: str) -> str:
    """Return the workbench name (e.g. "ecosounds") whose API is at ``api_url``."""
    hostname = _hostname(api_url or "")
    if hostname:
        for workbench, urls in baw_settings.domains.items():
            if isinstance(urls, dict) and _hostname(urls.get("api", "")) == hostname:
                return workbench
    raise ValueError(f"No workbench is configured for API URL {api_url!r}.")


def get_embedding_analysis(
    api_url: str,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> EmbeddingAnalysis:
    """Look up the analysis that provides ``embedding_model`` embeddings on a workbench."""
    if embedding_model not in EMBEDDING_MODELS:
        raise ValueError(f"Unknown embedding model {embedding_model!r}.")
    model = EMBEDDING_MODELS[embedding_model]

    workbench = workbench_for_api_url(api_url)
    if workbench not in model["workbenches"]:
        raise ValueError(
            f"{embedding_model} embeddings are not available on the {workbench} workbench."
        )

    return EmbeddingAnalysis(
        embedding_model=embedding_model,
        workbench=workbench,
        result_filename=model["result_filename"],
        **model["workbenches"][workbench],
    )
