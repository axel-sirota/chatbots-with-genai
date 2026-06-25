"""Light unit test for local file upload indexing (video 6: local-file-upload).

Uploaded files are embedded and indexed LOCALLY (private); the public corpus is untouched. The
embedding model loads locally (no API). Confirms an uploaded fixture is retrievable from the local
index, the public path is independent, and the agent registers both retrieve tools.
"""

from __future__ import annotations

import os

from medassist.agent import graph
from medassist.rag import local_upload

UPLOAD_FIXTURE = os.path.join(os.path.dirname(__file__), "..", "fixtures", "uploads", "patient_note.txt")


def test_uploaded_file_is_indexed_and_retrievable():
    """V6.1/V6.4: an attached file is indexed locally and retrievable; its source is the file name."""
    local_upload.reset_uploads()
    try:
        local_upload.index_upload([UPLOAD_FIXTURE])
        assert local_upload.has_uploads()
        results = local_upload.retrieve_local("how fast is the patient's heart beating", k=2)
        assert len(results) >= 1
        assert results[0]["source"] == "patient_note.txt"
        assert "beats per minute" in results[0]["text"].lower()
    finally:
        local_upload.reset_uploads()


def test_retrieve_local_empty_before_any_upload():
    """V6.4: with nothing uploaded, retrieve_local returns no passages (public path untouched)."""
    local_upload.reset_uploads()
    assert local_upload.retrieve_local("anything") == []


def test_agent_registers_both_retrieve_tools():
    """V6.3: the agent's default tools include both the public retrieve and the private
    retrieve_local."""
    names = [t.__name__ for t in graph.DEFAULT_TOOLS]
    assert "retrieve" in names
    assert "retrieve_local" in names
