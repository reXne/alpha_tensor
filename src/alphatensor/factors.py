from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RankOneFactor:
    u: np.ndarray
    v: np.ndarray
    w: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "u", np.asarray(self.u, dtype=np.int16).copy())
        object.__setattr__(self, "v", np.asarray(self.v, dtype=np.int16).copy())
        object.__setattr__(self, "w", np.asarray(self.w, dtype=np.int16).copy())

    def to_tensor(self) -> np.ndarray:
        return np.einsum("i,j,k->ijk", self.u, self.v, self.w, optimize=True)

    def feature_vector(self) -> np.ndarray:
        vec = np.concatenate(
            [
                self.u.astype(np.float64),
                self.v.astype(np.float64),
                self.w.astype(np.float64),
                np.array(
                    [
                        np.count_nonzero(self.u) / max(1, self.u.size),
                        np.count_nonzero(self.v) / max(1, self.v.size),
                        np.count_nonzero(self.w) / max(1, self.w.size),
                    ],
                    dtype=np.float64,
                ),
            ]
        )
        scale = max(1.0, float(np.max(np.abs(vec))))
        return vec / scale

    def signature(self) -> bytes:
        marker = np.array([257], dtype=np.int16)
        flat = np.concatenate([self.u, marker, self.v, marker, self.w])
        return flat.tobytes()

    def tensor_signature(self) -> bytes:
        return self.to_tensor().astype(np.int16, copy=False).tobytes()


def format_factor(factor: RankOneFactor) -> str:
    return f"u={factor.u.tolist()} v={factor.v.tolist()} w={factor.w.tolist()}"
