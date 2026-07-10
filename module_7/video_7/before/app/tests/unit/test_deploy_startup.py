"""Module 7 video 5 (hardware-and-persistence) unit check: restart-safe index rebuild.

V5.3: a startup smoke proving the app rebuilds/loads the FAISS index when the cached index is absent -
the state a Space is in after a restart wipes its ephemeral filesystem and starts a fresh process -
WITHOUT crashing. The index is built in memory from the corpus, so there is no durable file to lose;
ensure_index_ready just (re)builds it. We point the build at a tiny fixture corpus so the test is
offline and fast (no full-corpus load, no network).

V5.1: a static check that the README declares a realistic CPU-class suggested_hardware tier.
"""

from __future__ import annotations

import os
from unittest.mock import patch

import yaml

from medassist.deploy import startup
from medassist.rag import faiss_store
from medassist.rag import retrieve as retrieve_mod

FIXTURE_CORPUS = os.path.join(os.path.dirname(__file__), "..", "fixtures", "corpus")
_MODULE7_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_ensure_index_ready_rebuilds_on_a_wiped_filesystem():
    """V5.3: with the cache empty (fresh process after a wipe), ensure_index_ready builds the index."""
    # Simulate a fresh process on a wiped filesystem: nothing cached, no durable index file.
    retrieve_mod.set_index(None)
    # Keep the rebuild offline and fast by building from the tiny fixture corpus, not the full corpus.
    fixture_index = faiss_store.build_index(FIXTURE_CORPUS)
    try:
        with patch.object(faiss_store, "build_index", return_value=fixture_index) as built:
            startup.ensure_index_ready()
            # the rebuild actually happened (the index was absent, so get_index built it)
            built.assert_called_once()
        # after startup the index is present and answers a query (it did not crash, it rebuilt)
        results = retrieve_mod.retrieve("normal resting heart rate", k=1)
        assert results, "the rebuilt index must return passages"
        assert "score" in results[0]
    finally:
        retrieve_mod.set_index(None)


def test_ensure_index_ready_is_idempotent_when_already_built():
    """V5.3: when the index is already cached, ensure_index_ready does not rebuild it (no-op)."""
    retrieve_mod.set_index(faiss_store.build_index(FIXTURE_CORPUS))
    try:
        with patch.object(faiss_store, "build_index") as built:
            startup.ensure_index_ready()
            built.assert_not_called()  # already cached -> no rebuild
    finally:
        retrieve_mod.set_index(None)


def test_readme_suggests_a_cpu_class_hardware_tier():
    """V5.1: the README frontmatter sets a realistic CPU-class suggested_hardware (no wasted GPU)."""
    with open(os.path.join(_MODULE7_ROOT, "README.md"), "r", encoding="utf-8") as fh:
        fm = yaml.safe_load(fh.read().split("---", 2)[1])
    assert "suggested_hardware" in fm, "README must declare suggested_hardware"
    assert fm["suggested_hardware"] in ("cpu-basic", "cpu-upgrade"), (
        "MedAssist inference is a remote API call; the tier must be CPU-class, not GPU"
    )
