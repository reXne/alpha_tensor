from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class TrainingExample:
    state_features: np.ndarray
    candidate_features: np.ndarray
    policy_target: np.ndarray
    value_target: float


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self._buffer: deque[TrainingExample] = deque(maxlen=capacity)

    def add(self, example: TrainingExample) -> None:
        self._buffer.append(example)

    def extend(self, examples: list[TrainingExample]) -> None:
        self._buffer.extend(examples)

    def sample(self, rng: np.random.Generator, batch_size: int) -> list[TrainingExample]:
        if not self._buffer:
            return []
        size = min(batch_size, len(self._buffer))
        indices = rng.choice(len(self._buffer), size=size, replace=False)
        snapshot = list(self._buffer)
        return [snapshot[int(index)] for index in indices]

    def __len__(self) -> int:
        return len(self._buffer)

