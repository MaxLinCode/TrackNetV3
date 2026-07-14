import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from predictArgs import _collect_candidate_heatmaps, _sha256_file  # noqa: E402


class RecordingCollector:
    def __init__(self):
        self.frames = {}

    def add(self, frame, heatmap):
        self.frames.setdefault(frame, np.asarray(heatmap).copy())


def test_candidate_heatmaps_follow_frame_indices_and_deduplicate() -> None:
    collector = RecordingCollector()
    indices = np.array([
        [[0, 4], [0, 5]],
        [[0, 5], [0, 6]],
    ])
    heatmaps = np.arange(16, dtype=np.float32).reshape(2, 2, 2, 2)

    _collect_candidate_heatmaps(collector, indices, heatmaps)

    assert sorted(collector.frames) == [4, 5, 6]
    np.testing.assert_array_equal(collector.frames[4], heatmaps[0, 0])
    np.testing.assert_array_equal(collector.frames[5], heatmaps[0, 1])
    np.testing.assert_array_equal(collector.frames[6], heatmaps[1, 1])


def test_candidate_heatmaps_reject_mismatched_indices() -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        _collect_candidate_heatmaps(
            RecordingCollector(),
            np.zeros((1, 2, 2), dtype=np.int32),
            np.zeros((1, 1, 2, 2), dtype=np.float32),
        )


def test_candidate_provenance_hash_requires_a_real_file(tmp_path) -> None:
    model = tmp_path / "model.pt"
    model.write_bytes(b"frozen-model")
    assert _sha256_file(model, "model") == hashlib.sha256(b"frozen-model").hexdigest()
    with pytest.raises(ValueError, match="must be an existing file"):
        _sha256_file(tmp_path / "missing.pt", "model")
