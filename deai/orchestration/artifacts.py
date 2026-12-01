"""Shared artifact store for task outputs that other tasks consume (DAG data hand-over).

Keys are :class:`deai.common.tasks.ArtifactRef` keys (lineage keys from the planner). Values are
pickled to ``<directory>/<key>.pkl`` with an atomic rename, so any worker process can load them.
Every load returns a fresh object: consumers can never mutate a producer's value or each other's.
The executor deletes an artifact once all its expected consumers have finished (refcounting from
``TaskGraph.consumer_counts``).
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path


class ArtifactStore:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def path(self, key: str) -> Path:
        return self.directory / f"{key}.pkl"

    def exists(self, key: str) -> bool:
        return self.path(key).exists()

    def put(self, key: str, value) -> int:
        data = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
        tmp = self.path(key).with_suffix(f".tmp{os.getpid()}")
        tmp.write_bytes(data)
        os.replace(tmp, self.path(key))
        return len(data)

    def get(self, key: str):
        with open(self.path(key), "rb") as fh:
            return pickle.load(fh)

    def delete(self, key: str) -> None:
        try:
            self.path(key).unlink()
        except OSError:
            pass
