"""Pytest configuration for the Module 5 unit + eval layers.

Module 5 is the first module whose tests load real PyTorch / transformers models (the PEFT smoke
trains and the isolated specialist inference). Running those in the same process as the inherited
FAISS / sentence-transformers tests can crash with an OpenMP "duplicate runtime" segfault on macOS
when several native math libraries spin up their own thread pools at once.

Setting these environment variables BEFORE any native library imports pins the thread pools to a
single thread and tolerates the duplicate OpenMP runtime, which removes the crash. conftest.py is
imported by pytest before the test modules (and therefore before torch / faiss load), so this is the
right place for it. No model behavior changes; only the native thread setup does.

These are also the offline / no-live-call guards: HF_HUB_OFFLINE keeps the cached base models from
reaching the network, so the unit layer makes no external calls.
"""

from __future__ import annotations

import os

# Pin native math-library thread pools to one thread (avoids the macOS OpenMP duplicate-runtime crash
# when torch + faiss + sentence-transformers all load in one process).
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
# Tolerate a duplicate OpenMP runtime (PyTorch + faiss can each bring one on macOS).
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
# No tokenizer fork-parallelism noise / races.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# Offline: use the cached base models, never the network (no live calls in the unit layer).
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
