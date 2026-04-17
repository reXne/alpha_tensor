from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import NetworkConfig
from .replay import TrainingExample


def _softmax(logits: np.ndarray) -> np.ndarray:
    logits = np.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0)
    shifted = logits - np.max(logits)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        exp_logits = np.exp(shifted)
    normalizer = np.sum(exp_logits)
    if not np.isfinite(normalizer) or normalizer <= 0.0:
        return np.full_like(exp_logits, 1.0 / max(1, exp_logits.size))
    return exp_logits / normalizer


@dataclass
class TrainingMetrics:
    loss: float
    policy_loss: float
    value_loss: float


class PolicyValueNetwork:
    def __init__(
        self,
        state_dim: int,
        candidate_dim: int,
        config: NetworkConfig,
        rng: np.random.Generator,
    ):
        self.config = config
        hidden = config.hidden_dim
        scale = 0.02
        self.params = {
            "W1": rng.normal(0.0, scale, size=(state_dim, hidden)),
            "b1": np.zeros(hidden, dtype=np.float64),
            "W2": rng.normal(0.0, scale, size=(hidden, hidden)),
            "b2": np.zeros(hidden, dtype=np.float64),
            "Wc": rng.normal(0.0, scale, size=(candidate_dim, hidden)),
            "bc": np.zeros(hidden, dtype=np.float64),
            "Wv": rng.normal(0.0, scale, size=(hidden,)),
            "bv": np.array(0.0, dtype=np.float64),
        }
        self.opt_state = {
            name: {
                "m": np.zeros_like(value, dtype=np.float64),
                "v": np.zeros_like(value, dtype=np.float64),
            }
            for name, value in self.params.items()
        }
        self.step_count = 0

    def predict(self, state_features: np.ndarray, candidate_features: np.ndarray) -> tuple[np.ndarray, float]:
        self._sanitize_state()
        logits, value, _ = self._forward(state_features, candidate_features)
        return _softmax(logits), float(value)

    def train_step(self, example: TrainingExample) -> TrainingMetrics:
        self._sanitize_state()
        logits, value, cache = self._forward(example.state_features, example.candidate_features)
        probs = _softmax(logits)

        policy_loss = -float(
            np.sum(example.policy_target * np.log(probs + 1e-9))
        )
        value_delta = float(value - example.value_target)
        value_loss = 0.5 * (value_delta**2)
        loss = policy_loss + value_loss

        grads = {}
        dlogits = probs - example.policy_target
        scale = 1.0 / np.sqrt(self.config.hidden_dim)

        projected = cache["projected"]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            grads["Wc"] = example.candidate_features.T @ (np.outer(dlogits, cache["h2"]) * scale)
            grads["bc"] = np.sum(np.outer(dlogits, cache["h2"]) * scale, axis=0)

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            dh2 = (dlogits @ projected) * scale
        grads["Wv"] = cache["h2"] * value_delta
        grads["bv"] = np.array(value_delta, dtype=np.float64)
        dh2 += self.params["Wv"] * value_delta

        dz2 = dh2 * (1.0 - cache["h2"] ** 2)
        grads["W2"] = np.outer(cache["h1"], dz2)
        grads["b2"] = dz2

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            dh1 = self.params["W2"] @ dz2
        dz1 = dh1 * (1.0 - cache["h1"] ** 2)
        grads["W1"] = np.outer(example.state_features, dz1)
        grads["b1"] = dz1

        for name in grads:
            if name.startswith("W"):
                grads[name] += self.config.weight_decay * self.params[name]

        self._adam_step(grads)
        return TrainingMetrics(loss=loss, policy_loss=policy_loss, value_loss=value_loss)

    def _forward(
        self,
        state_features: np.ndarray,
        candidate_features: np.ndarray,
    ) -> tuple[np.ndarray, float, dict[str, np.ndarray]]:
        state_features = np.nan_to_num(state_features, nan=0.0, posinf=5.0, neginf=-5.0)
        candidate_features = np.nan_to_num(candidate_features, nan=0.0, posinf=5.0, neginf=-5.0)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            z1 = state_features @ self.params["W1"] + self.params["b1"]
        h1 = np.tanh(z1)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            z2 = h1 @ self.params["W2"] + self.params["b2"]
        h2 = np.tanh(z2)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            projected = candidate_features @ self.params["Wc"] + self.params["bc"]
            logits = projected @ h2 / np.sqrt(self.config.hidden_dim)
            value = h2 @ self.params["Wv"] + self.params["bv"]
        cache = {
            "h1": h1,
            "h2": h2,
            "projected": projected,
        }
        return logits, float(value), cache

    def _adam_step(self, grads: dict[str, np.ndarray]) -> None:
        self.step_count += 1
        lr = self.config.learning_rate
        beta1 = self.config.adam_beta1
        beta2 = self.config.adam_beta2
        eps = self.config.adam_epsilon
        for name, grad in grads.items():
            grad = np.nan_to_num(grad, nan=0.0, posinf=5.0, neginf=-5.0)
            grad = np.clip(grad, -5.0, 5.0)
            state = self.opt_state[name]
            state["m"] = beta1 * state["m"] + (1.0 - beta1) * grad
            state["v"] = beta2 * state["v"] + (1.0 - beta2) * (grad * grad)
            m_hat = state["m"] / (1.0 - beta1**self.step_count)
            v_hat = state["v"] / (1.0 - beta2**self.step_count)
            self.params[name] -= lr * m_hat / (np.sqrt(v_hat) + eps)
        self._sanitize_state()

    def _sanitize_state(self) -> None:
        for name in self.params:
            self.params[name] = np.nan_to_num(self.params[name], nan=0.0, posinf=5.0, neginf=-5.0)
            self.params[name] = np.clip(self.params[name], -5.0, 5.0)
            self.opt_state[name]["m"] = np.nan_to_num(
                self.opt_state[name]["m"], nan=0.0, posinf=5.0, neginf=-5.0
            )
            self.opt_state[name]["m"] = np.clip(self.opt_state[name]["m"], -5.0, 5.0)
            self.opt_state[name]["v"] = np.nan_to_num(
                self.opt_state[name]["v"], nan=0.0, posinf=25.0, neginf=0.0
            )
            self.opt_state[name]["v"] = np.clip(self.opt_state[name]["v"], 0.0, 25.0)
