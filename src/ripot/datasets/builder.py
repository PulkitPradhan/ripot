"""Dataset assembly entrypoint converting collected SQLite data to `DatasetSample` lists."""

from __future__ import annotations

from pathlib import Path

from ripot.datasets.schema import DatasetSample
from ripot.evidence.extractor import extract_samples_from_store, weak_label_sample
from ripot.storage.sqlite import SQLiteStore


def build_dataset_from_store(
    store: SQLiteStore,
    *,
    repo_full_name: str | None = None,
    weak_label: bool = False,
) -> list[DatasetSample]:
    """Build dataset samples from an open `SQLiteStore`.

    By default, all samples remain ``unlabelled``. When ``weak_label=True``, a
    separate heuristic pass sets ``provenance.review_status = "weakly_labelled"``
    (never ``"human_verified"``).
    """
    samples = extract_samples_from_store(store, repo_full_name=repo_full_name)
    if weak_label:
        return [weak_label_sample(sample) for sample in samples]
    return samples


def build_dataset_from_sqlite(
    db_path: Path | str,
    *,
    repo_full_name: str | None = None,
    weak_label: bool = False,
) -> list[DatasetSample]:
    """Open `db_path` via `SQLiteStore` and build `DatasetSample` objects."""
    with SQLiteStore(db_path) as store:
        return build_dataset_from_store(
            store,
            repo_full_name=repo_full_name,
            weak_label=weak_label,
        )
