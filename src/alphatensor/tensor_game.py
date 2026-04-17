from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np

from .config import TensorGameConfig
from .factors import RankOneFactor


def matrix_multiplication_tensor(
    rows: int,
    inner: int,
    cols: int,
    modulus: Optional[int] = None,
) -> np.ndarray:
    tensor = np.zeros((rows * inner, inner * cols, rows * cols), dtype=np.int16)
    for i in range(rows):
        for p in range(inner):
            for j in range(cols):
                a_index = i * inner + p
                b_index = p * cols + j
                c_index = i * cols + j
                tensor[a_index, b_index, c_index] = 1
    if modulus is not None:
        tensor %= modulus
    return tensor


@dataclass(frozen=True)
class TensorState:
    tensor: np.ndarray
    action_history: tuple[RankOneFactor, ...]
    step_count: int


class TensorGame:
    def __init__(self, config: TensorGameConfig):
        self.config = config
        self.target_tensor = matrix_multiplication_tensor(
            config.rows,
            config.inner,
            config.cols,
            config.modulus,
        )
        self.dim_u, self.dim_v, self.dim_w = self.target_tensor.shape
        self.encoded_rows = config.encoded_rows
        self.encoded_inner = config.encoded_inner
        self.encoded_cols = config.encoded_cols
        if self.encoded_rows < config.rows or self.encoded_inner < config.inner or self.encoded_cols < config.cols:
            raise ValueError("Encoded dimensions must be at least as large as the game dimensions.")
        self.encoded_dim_u = self.encoded_rows * self.encoded_inner
        self.encoded_dim_v = self.encoded_inner * self.encoded_cols
        self.encoded_dim_w = self.encoded_rows * self.encoded_cols
        self.encoded_tensor_shape = (self.encoded_dim_u, self.encoded_dim_v, self.encoded_dim_w)
        self.max_steps = config.effective_max_steps
        self.initial_l1_norm = float(np.sum(np.abs(self.target_tensor)))
        self.initial_nonzero = int(np.count_nonzero(self.target_tensor))

    def reset(self) -> TensorState:
        return TensorState(
            tensor=self.target_tensor.copy(),
            action_history=(),
            step_count=0,
        )

    def is_zero(self, tensor: np.ndarray) -> bool:
        return bool(np.all(tensor == 0))

    def is_solved(self, state: TensorState) -> bool:
        return self.is_zero(state.tensor)

    def candidate_feature_dim(self) -> int:
        return self.encoded_dim_u + self.encoded_dim_v + self.encoded_dim_w + 7

    def state_feature_dim(self) -> int:
        flat_tensor = int(np.prod(self.encoded_tensor_shape))
        return flat_tensor * (1 + self.config.history_size) + 6

    def encode_state(self, state: TensorState) -> np.ndarray:
        current = self._encode_tensor_to_encoder_shape(state.tensor).astype(np.float64).reshape(-1)
        scale = max(1.0, float(np.max(np.abs(current))))
        history_vectors = []
        history = state.action_history[-self.config.history_size :]
        for factor in history:
            hist = self._encode_factor_tensor(factor).astype(np.float64).reshape(-1)
            hist_scale = max(1.0, float(np.max(np.abs(hist))))
            history_vectors.append(hist / hist_scale)
        while len(history_vectors) < self.config.history_size:
            history_vectors.append(np.zeros_like(current))
        scalars = np.array(
            [
                state.step_count / max(1, self.max_steps),
                np.count_nonzero(state.tensor) / max(1, state.tensor.size),
                np.sum(np.abs(current)) / max(1, state.tensor.size),
                self.config.rows / max(1, self.encoded_rows),
                self.config.inner / max(1, self.encoded_inner),
                self.config.cols / max(1, self.encoded_cols),
            ],
            dtype=np.float64,
        )
        return np.concatenate([current / scale, *history_vectors, scalars])

    def encode_candidates(self, state: TensorState, actions: Iterable[RankOneFactor]) -> np.ndarray:
        features = [self._candidate_features(state, action) for action in actions]
        if not features:
            return np.zeros((0, self.candidate_feature_dim()), dtype=np.float64)
        return np.stack(features, axis=0)

    def step(self, state: TensorState, action: RankOneFactor) -> tuple[TensorState, float, bool]:
        before_l1 = float(np.sum(np.abs(state.tensor)))
        before_nonzero = int(np.count_nonzero(state.tensor))
        next_tensor = self._apply_action(state.tensor, action)
        next_history = tuple((state.action_history + (action,))[-self.config.history_size :])
        next_state = TensorState(
            tensor=next_tensor,
            action_history=next_history,
            step_count=state.step_count + 1,
        )
        done = self.is_zero(next_tensor) or next_state.step_count >= self.max_steps
        after_l1 = float(np.sum(np.abs(next_tensor)))
        after_nonzero = int(np.count_nonzero(next_tensor))
        reward = (
            (before_l1 - after_l1) / max(1.0, self.initial_l1_norm)
            + self.config.reward_nonzero_weight
            * (before_nonzero - after_nonzero)
            / max(1, self.initial_nonzero)
            - self.config.reward_step_penalty
        )
        if self.is_zero(next_tensor):
            reward += self.config.reward_solve_bonus
        return next_state, reward, done

    def sample_actions(
        self,
        state: TensorState,
        num_actions: int,
        rng: np.random.Generator,
        preferred_actions: Optional[Iterable[RankOneFactor]] = None,
    ) -> list[RankOneFactor]:
        candidates: dict[bytes, RankOneFactor] = {}
        preferred_keys: list[bytes] = []

        def add_candidate(action: RankOneFactor) -> None:
            candidates.setdefault(action.tensor_signature(), action)

        for action in preferred_actions or ():
            preferred_keys.append(action.tensor_signature())
            add_candidate(action)

        nonzero_coords = np.argwhere(state.tensor != 0)
        if nonzero_coords.size == 0:
            return list(candidates.values())

        ranked_coords = self._top_nonzero_coords(state, self.config.heuristic_action_anchors)
        for coord in ranked_coords:
            add_candidate(self._entry_factor(state, coord))
            for action in self._structured_actions(state, coord, rng):
                add_candidate(action)

        pool_target = max(num_actions * 3, len(candidates))
        attempts = 0
        max_attempts = max(64, num_actions * 50)
        while len(candidates) < pool_target and attempts < max_attempts:
            coord = ranked_coords[int(rng.integers(len(ranked_coords)))] if ranked_coords else tuple(
                int(x) for x in nonzero_coords[int(rng.integers(len(nonzero_coords)))]
            )
            action = self._guided_random_factor(state, coord, rng)
            if self._action_alignment(state, action) > 0.0:
                add_candidate(action)
            attempts += 1

        scored_candidates = sorted(
            candidates.values(),
            key=lambda action: self.score_action(state, action),
            reverse=True,
        )
        locked = [candidates[key] for key in preferred_keys if key in candidates]
        locked_keys = {action.tensor_signature() for action in locked}
        remainder = [action for action in scored_candidates if action.tensor_signature() not in locked_keys]
        return (locked + remainder)[:num_actions]

    def score_action(self, state: TensorState, action: RankOneFactor) -> float:
        next_tensor = self._apply_action(state.tensor, action)
        before_l1 = float(np.sum(np.abs(state.tensor)))
        after_l1 = float(np.sum(np.abs(next_tensor)))
        before_nonzero = int(np.count_nonzero(state.tensor))
        after_nonzero = int(np.count_nonzero(next_tensor))
        action_density = np.count_nonzero(action.to_tensor())
        solved_bonus = 100.0 if self.is_zero(next_tensor) else 0.0
        return (
            4.0 * (before_l1 - after_l1)
            + 1.5 * (before_nonzero - after_nonzero)
            + 0.5 * self._action_alignment(state, action)
            - 0.05 * action_density
            + solved_bonus
        )

    def greedy_entry_completion(self, state: TensorState) -> list[RankOneFactor]:
        coords = np.argwhere(state.tensor != 0)
        if coords.size == 0:
            return []
        ordered = sorted(
            (tuple(int(x) for x in coord) for coord in coords),
            key=lambda coord: abs(int(state.tensor[coord])),
            reverse=True,
        )
        return [self._entry_factor(state, coord) for coord in ordered]

    def _apply_action(self, tensor: np.ndarray, action: RankOneFactor) -> np.ndarray:
        next_tensor = tensor.astype(np.int32) - action.to_tensor().astype(np.int32)
        if self.config.modulus is not None:
            next_tensor %= self.config.modulus
        return next_tensor.astype(np.int16)

    def _candidate_features(self, state: TensorState, action: RankOneFactor) -> np.ndarray:
        encoded_u, encoded_v, encoded_w = self._encode_factor_vectors(action)
        base = np.concatenate(
            [
                encoded_u.astype(np.float64),
                encoded_v.astype(np.float64),
                encoded_w.astype(np.float64),
                np.array(
                    [
                        np.count_nonzero(action.u) / max(1, self.dim_u),
                        np.count_nonzero(action.v) / max(1, self.dim_v),
                        np.count_nonzero(action.w) / max(1, self.dim_w),
                    ],
                    dtype=np.float64,
                ),
            ]
        )
        scale = max(1.0, float(np.max(np.abs(base))))
        base = base / scale
        next_tensor = self._apply_action(state.tensor, action)
        before_l1 = float(np.sum(np.abs(state.tensor)))
        after_l1 = float(np.sum(np.abs(next_tensor)))
        before_nonzero = int(np.count_nonzero(state.tensor))
        after_nonzero = int(np.count_nonzero(next_tensor))
        extra = np.array(
            [
                (before_l1 - after_l1) / max(1.0, self.initial_l1_norm),
                (before_nonzero - after_nonzero) / max(1, self.initial_nonzero),
                np.count_nonzero(action.to_tensor()) / max(1, state.tensor.size),
                self._action_alignment(state, action) / max(1.0, self.initial_l1_norm),
            ],
            dtype=np.float64,
        )
        return np.concatenate([base, extra])

    def _encode_tensor_to_encoder_shape(self, tensor: np.ndarray) -> np.ndarray:
        encoded = np.zeros(self.encoded_tensor_shape, dtype=np.int16)
        coords = np.argwhere(tensor != 0)
        for actual_u, actual_v, actual_w in coords:
            encoded_u = self._encoded_u_index(int(actual_u))
            encoded_v = self._encoded_v_index(int(actual_v))
            encoded_w = self._encoded_w_index(int(actual_w))
            encoded[encoded_u, encoded_v, encoded_w] = int(tensor[actual_u, actual_v, actual_w])
        return encoded

    def _encode_factor_vectors(self, action: RankOneFactor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        encoded_u = np.zeros(self.encoded_dim_u, dtype=np.int16)
        encoded_v = np.zeros(self.encoded_dim_v, dtype=np.int16)
        encoded_w = np.zeros(self.encoded_dim_w, dtype=np.int16)
        for index, value in enumerate(action.u):
            if value != 0:
                encoded_u[self._encoded_u_index(index)] = int(value)
        for index, value in enumerate(action.v):
            if value != 0:
                encoded_v[self._encoded_v_index(index)] = int(value)
        for index, value in enumerate(action.w):
            if value != 0:
                encoded_w[self._encoded_w_index(index)] = int(value)
        return encoded_u, encoded_v, encoded_w

    def _encode_factor_tensor(self, action: RankOneFactor) -> np.ndarray:
        encoded_u, encoded_v, encoded_w = self._encode_factor_vectors(action)
        return np.einsum("i,j,k->ijk", encoded_u, encoded_v, encoded_w, optimize=True)

    def _encoded_u_index(self, actual_index: int) -> int:
        row = actual_index // self.config.inner
        inner = actual_index % self.config.inner
        return row * self.encoded_inner + inner

    def _encoded_v_index(self, actual_index: int) -> int:
        inner = actual_index // self.config.cols
        col = actual_index % self.config.cols
        return inner * self.encoded_cols + col

    def _encoded_w_index(self, actual_index: int) -> int:
        row = actual_index // self.config.cols
        col = actual_index % self.config.cols
        return row * self.encoded_cols + col

    def _entry_factor(self, state: TensorState, coord: tuple[int, int, int]) -> RankOneFactor:
        a_index, b_index, c_index = coord
        value = int(state.tensor[coord])
        u = np.zeros(self.dim_u, dtype=np.int16)
        v = np.zeros(self.dim_v, dtype=np.int16)
        w = np.zeros(self.dim_w, dtype=np.int16)
        u[a_index] = 1
        v[b_index] = 1
        w[c_index] = value if self.config.modulus is None else value % self.config.modulus
        return RankOneFactor(u, v, w)

    def _top_nonzero_coords(self, state: TensorState, limit: int) -> list[tuple[int, int, int]]:
        coords = np.argwhere(state.tensor != 0)
        if coords.size == 0:
            return []
        scores = np.abs(state.tensor[tuple(coords.T)])
        order = np.argsort(scores)[::-1]
        top = coords[order[: min(limit, len(coords))]]
        return [tuple(int(x) for x in coord) for coord in top]

    def _structured_actions(
        self,
        state: TensorState,
        coord: tuple[int, int, int],
        rng: np.random.Generator,
    ) -> list[RankOneFactor]:
        actions: list[RankOneFactor] = []
        if self.config.modulus is not None:
            for _ in range(self.config.structured_action_samples):
                actions.append(self._guided_random_factor(state, coord, rng))
            return actions

        max_support = max(1, self.config.max_vector_support)
        for support in range(1, max_support + 1):
            for _ in range(self.config.structured_action_samples):
                actions.append(self._coordinate_descent_factor(state, coord, support, rng))
        return actions

    def _coordinate_descent_factor(
        self,
        state: TensorState,
        coord: tuple[int, int, int],
        support_size: int,
        rng: np.random.Generator,
    ) -> RankOneFactor:
        a_index, b_index, c_index = coord
        u_support = self._select_support_indices(self._u_activity(state.tensor, b_index, c_index), a_index, support_size)
        v_support = self._select_support_indices(self._v_activity(state.tensor, a_index, c_index), b_index, support_size)
        w_support = self._select_support_indices(self._w_activity(state.tensor, a_index, b_index), c_index, support_size)

        u = np.zeros(self.dim_u, dtype=np.int16)
        v = np.zeros(self.dim_v, dtype=np.int16)
        w = np.zeros(self.dim_w, dtype=np.int16)
        u[u_support] = 1
        v[v_support] = 1
        w[w_support] = 1

        if state.tensor[coord] < 0:
            w[c_index] = -1

        for _ in range(3):
            for index in u_support:
                residual_slice = state.tensor[index][np.ix_(v_support, w_support)]
                score = np.sum(residual_slice * v[v_support][:, None] * w[w_support][None, :])
                u[index] = self._nonzero_sign(score, rng)
            for index in v_support:
                residual_slice = state.tensor[np.ix_(u_support, [index], w_support)][:, 0, :]
                score = np.sum(residual_slice * u[u_support][:, None] * w[w_support][None, :])
                v[index] = self._nonzero_sign(score, rng)

            denom = max(1, int(np.count_nonzero(u[u_support]) * np.count_nonzero(v[v_support])))
            for index in w_support:
                score = int(np.sum(state.tensor[np.ix_(u_support, v_support, [index])] * u[u_support][:, None, None] * v[v_support][None, :, None]))
                raw = int(np.rint(score / denom))
                w[index] = self._clip_nonzero(raw, rng)

        anchor_value = int(u[a_index]) * int(v[b_index]) * int(w[c_index])
        if anchor_value == 0:
            w[c_index] = self._nonzero_sign(state.tensor[coord], rng)
        elif np.sign(anchor_value) != np.sign(state.tensor[coord]):
            w[w_support] *= -1

        return RankOneFactor(u, v, w)

    def _guided_random_factor(
        self,
        state: TensorState,
        coord: tuple[int, int, int],
        rng: np.random.Generator,
    ) -> RankOneFactor:
        a_index, b_index, c_index = coord
        target_value = int(state.tensor[coord])
        support_u = int(rng.integers(1, self.config.max_vector_support + 1))
        support_v = int(rng.integers(1, self.config.max_vector_support + 1))
        support_w = int(rng.integers(1, self.config.max_vector_support + 1))

        u = self._random_sparse_vector(self.dim_u, support_u, a_index, rng)
        v = self._random_sparse_vector(self.dim_v, support_v, b_index, rng)
        w = self._random_sparse_vector(self.dim_w, support_w, c_index, rng, fill_anchor=False)

        anchor_product = int(u[a_index]) * int(v[b_index])
        w[c_index] = self._solve_anchor_value(target_value, anchor_product)
        return RankOneFactor(u, v, w)

    def _u_activity(self, tensor: np.ndarray, b_index: int, c_index: int) -> np.ndarray:
        return np.sum(np.abs(tensor[:, b_index, :]), axis=1) + np.sum(np.abs(tensor[:, :, c_index]), axis=1)

    def _v_activity(self, tensor: np.ndarray, a_index: int, c_index: int) -> np.ndarray:
        return np.sum(np.abs(tensor[a_index, :, :]), axis=1) + np.sum(np.abs(tensor[:, :, c_index]), axis=0)

    def _w_activity(self, tensor: np.ndarray, a_index: int, b_index: int) -> np.ndarray:
        return np.sum(np.abs(tensor[a_index, :, :]), axis=0) + np.sum(np.abs(tensor[:, b_index, :]), axis=0)

    def _select_support_indices(
        self,
        activity: np.ndarray,
        anchor_index: int,
        support_size: int,
    ) -> np.ndarray:
        support_size = max(1, min(len(activity), support_size))
        order = np.argsort(activity)[::-1]
        chosen = [anchor_index]
        for index in order:
            index = int(index)
            if index not in chosen:
                chosen.append(index)
            if len(chosen) >= support_size:
                break
        return np.array(chosen[:support_size], dtype=np.int64)

    def _nonzero_sign(self, value: float, rng: np.random.Generator) -> int:
        if value > 0:
            return 1
        if value < 0:
            return -1
        return int(rng.choice(np.array([-1, 1], dtype=np.int16)))

    def _clip_nonzero(self, value: int, rng: np.random.Generator) -> int:
        value = int(np.clip(value, -2, 2))
        if value == 0:
            return self._nonzero_sign(0.0, rng)
        return value

    def _action_alignment(self, state: TensorState, action: RankOneFactor) -> float:
        return float(np.sum(state.tensor.astype(np.int32) * action.to_tensor().astype(np.int32)))

    def _random_sparse_vector(
        self,
        dim: int,
        support_size: int,
        anchor_index: int,
        rng: np.random.Generator,
        fill_anchor: bool = True,
    ) -> np.ndarray:
        vector = np.zeros(dim, dtype=np.int16)
        support_size = max(1, min(dim, support_size))
        indices = {anchor_index}
        while len(indices) < support_size:
            indices.add(int(rng.integers(dim)))
        for index in indices:
            if index == anchor_index and not fill_anchor:
                continue
            vector[index] = self._random_nonzero_value(rng)
        if fill_anchor and vector[anchor_index] == 0:
            vector[anchor_index] = self._random_nonzero_value(rng)
        return vector

    def _random_nonzero_value(self, rng: np.random.Generator) -> int:
        if self.config.modulus is None:
            return int(rng.choice(np.array([-1, 1], dtype=np.int16)))
        return int(rng.integers(1, self.config.modulus))

    def _solve_anchor_value(self, target_value: int, anchor_product: int) -> int:
        if self.config.modulus is None:
            if anchor_product == 0:
                raise ValueError("Anchor product cannot be zero.")
            return int(target_value // anchor_product)

        modulus = self.config.modulus
        denominator = anchor_product % modulus
        inverse = pow(int(denominator), -1, modulus)
        return int((target_value % modulus) * inverse) % modulus
