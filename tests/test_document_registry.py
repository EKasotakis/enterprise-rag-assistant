
import hashlib

import pytest

from rag_assistant.config import settings
from rag_assistant.ingestion.document_registry import (
    get_registry_path,
    load_registry,
    save_registry,
    find_duplicate,
)


@pytest.fixture
def isolated_registry(tmp_path, monkeypatch):
    """Use a temporary registry instead of real application data."""

    monkeypatch.setattr(
        settings,
        "UPLOAD_DIR",
        tmp_path / "uploads",
    )

    return get_registry_path()


def test_empty_registry(isolated_registry):
    assert load_registry() == {}


def test_save_and_load_registry(isolated_registry):
    registry = {
        "doc_001": {
            "filename": "report.pdf",
            "file_hash": "abc123",
            "chunk_ids": ["chunk_001"],
        }
    }

    save_registry(registry)

    assert isolated_registry.exists()
    assert load_registry() == registry


def test_find_duplicate(isolated_registry):
    content = b"Example document content"
    file_hash = hashlib.sha256(content).hexdigest()

    registry = {
        "doc_001": {
            "filename": "report.pdf",
            "file_hash": file_hash,
            "chunk_ids": ["chunk_001"],
        }
    }

    assert find_duplicate(registry, file_hash) == "doc_001"


def test_no_duplicate(isolated_registry):
    registry = {
        "doc_001": {
            "filename": "report.pdf",
            "file_hash": "hash_001",
            "chunk_ids": [],
        }
    }

    assert find_duplicate(registry, "different_hash") is None


def test_empty_registry_duplicate_check(isolated_registry):
    assert find_duplicate({}, "some_hash") is None


def test_registry_update(isolated_registry):
    registry = {
        "doc_001": {
            "filename": "report.pdf",
            "file_hash": "hash_001",
            "chunk_ids": [],
        }
    }

    save_registry(registry)

    registry["doc_002"] = {
        "filename": "policy.pdf",
        "file_hash": "hash_002",
        "chunk_ids": ["chunk_002"],
    }

    save_registry(registry)

    loaded = load_registry()

    assert len(loaded) == 2
    assert "doc_001" in loaded
    assert "doc_002" in loaded
