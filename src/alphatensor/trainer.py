from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .beam_search import BeamSearchSolution, BeamSearchSolver
from .config import AlphaTensorConfig
from .decompositions import known_factorizations
from .mcts import SampledMCTS
from .model import PolicyValueNetwork
from .replay import ReplayBuffer, TrainingExample
from .tensor_game import TensorGame


@dataclass
class EpisodeSummary:
    solved: bool
    steps: int
    total_return: float
    remaining_nonzero: int
    actions: list


class AlphaTensorTrainer:
    def __init__(
        self,
        config: AlphaTensorConfig,
        rng: np.random.Generator | None = None,
        model: PolicyValueNetwork | None = None,
        mcts: SampledMCTS | None = None,
        beam_search: BeamSearchSolver | None = None,
        replay_buffer: ReplayBuffer | None = None,
    ):
        self.config = config
        self.rng = rng if rng is not None else np.random.default_rng(config.game.random_seed)
        self.game = TensorGame(config.game)
        self.model = model if model is not None else PolicyValueNetwork(
            state_dim=self.game.state_feature_dim(),
            candidate_dim=self.game.candidate_feature_dim(),
            config=config.network,
            rng=self.rng,
        )
        self.mcts = mcts if mcts is not None else SampledMCTS(config.mcts)
        self.beam_search = beam_search if beam_search is not None else BeamSearchSolver(config.beam_search)
        self.replay_buffer = replay_buffer if replay_buffer is not None else ReplayBuffer(config.training.replay_capacity)
        self.demonstration_examples: list[TrainingExample] = []
        self.expert_action_library = self._build_expert_action_library()

    def build_demonstration_examples(self) -> list[TrainingExample]:
        examples: list[TrainingExample] = []
        factorizations = known_factorizations(
            self.config.game.rows,
            self.config.game.inner,
            self.config.game.cols,
            self.config.game.modulus,
        )
        naive_rank = max(len(factors) for _, factors in factorizations)
        for _, factorization in factorizations:
            repeats = max(1, 1 + 2 * (naive_rank - len(factorization)))
            for _ in range(repeats):
                state = self.game.reset()
                step_examples = []
                rewards = []
                for factor in factorization:
                    actions = self.game.sample_actions(
                        state,
                        self.config.game.action_sample_size,
                        self.rng,
                        preferred_actions=[factor],
                    )
                    features = self.game.encode_candidates(state, actions)
                    target_policy = np.zeros(len(actions), dtype=np.float64)
                    signatures = [action.signature() for action in actions]
                    chosen_index = signatures.index(factor.signature())
                    target_policy[chosen_index] = 1.0
                    step_examples.append(
                        (
                            self.game.encode_state(state),
                            features,
                            target_policy,
                        )
                    )
                    state, reward, _ = self.game.step(state, factor)
                    rewards.append(reward)
                for payload, value_target in zip(step_examples, _suffix_returns(rewards)):
                    examples.append(
                        TrainingExample(
                            state_features=payload[0],
                            candidate_features=payload[1],
                            policy_target=payload[2],
                            value_target=value_target,
                        )
                    )
        return examples

    def pretrain(self) -> dict[str, float]:
        examples = self.build_demonstration_examples()
        self.demonstration_examples = examples
        self.replay_buffer.extend(examples)
        updates = max(1, self.config.training.pretrain_epochs * max(1, len(examples)))
        return self._optimize(updates)

    def self_play_episode(self, temperature: float | None = None) -> EpisodeSummary:
        state = self.game.reset()
        trajectory = []
        rewards = []
        actions_taken = []

        while state.step_count < self.game.max_steps and not self.game.is_solved(state):
            result = self.mcts.search(
                self.game,
                self.model,
                state,
                self.rng,
                temperature=temperature if temperature is not None else self.config.training.self_play_temperature,
                preferred_action_provider=self.preferred_actions_for_state,
                add_root_noise=(temperature if temperature is not None else self.config.training.self_play_temperature) > 1e-8,
            )
            trajectory.append(
                (
                    self.game.encode_state(state),
                    result.candidate_features,
                    result.policy.copy(),
                )
            )
            action = result.chosen_action
            actions_taken.append(action)
            state, reward, done = self.game.step(state, action)
            rewards.append(reward)
            if done:
                break

        for payload, value_target in zip(trajectory, _suffix_returns(rewards)):
            self.replay_buffer.add(
                TrainingExample(
                    state_features=payload[0],
                    candidate_features=payload[1],
                    policy_target=payload[2],
                    value_target=value_target,
                )
            )

        return EpisodeSummary(
            solved=self.game.is_solved(state),
            steps=len(actions_taken),
            total_return=float(sum(rewards)),
            remaining_nonzero=int(np.count_nonzero(state.tensor)),
            actions=actions_taken,
        )

    def evaluate(self, num_attempts: int | None = None) -> EpisodeSummary:
        attempts = num_attempts if num_attempts is not None else self.config.training.evaluation_games
        best_summary: EpisodeSummary | None = None
        for _ in range(max(1, attempts)):
            summary = self.self_play_episode(temperature=self.config.training.evaluation_temperature)
            if best_summary is None or _episode_sort_key(summary) < _episode_sort_key(best_summary):
                best_summary = summary
        if best_summary is None:
            raise RuntimeError("Evaluation did not produce any episode.")
        return best_summary

    def solve_with_beam_search(
        self,
        attempts: int | None = None,
        max_depth: int | None = None,
    ) -> BeamSearchSolution:
        return self.beam_search.solve(
            self.game,
            self.model,
            self.mcts,
            self.rng,
            preferred_action_provider=self.preferred_actions_for_state,
            max_depth=max_depth,
            attempts=attempts,
        )

    def train(self) -> list[dict[str, float]]:
        history: list[dict[str, float]] = []
        pretrain_metrics = self.pretrain()
        history.append(
            {
                "phase": "pretrain",
                **pretrain_metrics,
            }
        )

        for iteration in range(1, self.config.training.num_iterations + 1):
            summaries = [
                self.self_play_episode(self.config.training.self_play_temperature)
                for _ in range(self.config.training.episodes_per_iteration)
            ]
            optimize_metrics = self._optimize(self.config.training.updates_per_iteration)
            evaluation = self.evaluate(self.config.training.evaluation_games)
            solved_rate = sum(1 for summary in summaries if summary.solved) / max(1, len(summaries))
            mean_steps = sum(summary.steps for summary in summaries) / max(1, len(summaries))
            history.append(
                {
                    "phase": "iteration",
                    "iteration": float(iteration),
                    "solved_rate": float(solved_rate),
                    "mean_steps": float(mean_steps),
                    "eval_solved": float(evaluation.solved),
                    "eval_steps": float(evaluation.steps),
                    "loss": optimize_metrics["loss"],
                    "policy_loss": optimize_metrics["policy_loss"],
                    "value_loss": optimize_metrics["value_loss"],
                }
            )
        return history

    def _optimize(self, updates: int) -> dict[str, float]:
        metrics = []
        for _ in range(updates):
            batch = self._sample_training_batch(self.config.training.batch_size)
            for example in batch:
                metrics.append(self.model.train_step(example))
        if not metrics:
            return {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0}
        return {
            "loss": float(np.mean([metric.loss for metric in metrics])),
            "policy_loss": float(np.mean([metric.policy_loss for metric in metrics])),
            "value_loss": float(np.mean([metric.value_loss for metric in metrics])),
        }

    def _sample_training_batch(self, batch_size: int) -> list[TrainingExample]:
        if batch_size <= 0:
            return []

        demo_size = 0
        if self.demonstration_examples:
            demo_size = int(round(batch_size * self.config.training.demo_batch_fraction))
            demo_size = min(batch_size, max(1, demo_size))
        replay_size = max(0, batch_size - demo_size)

        batch = self.replay_buffer.sample(self.rng, replay_size)
        if len(batch) < replay_size and self.demonstration_examples:
            demo_size = min(batch_size - len(batch), len(self.demonstration_examples))

        if demo_size > 0:
            indices = self.rng.choice(len(self.demonstration_examples), size=demo_size, replace=True)
            batch.extend(self.demonstration_examples[int(index)] for index in indices)

        if not batch and self.demonstration_examples:
            batch.append(self.demonstration_examples[int(self.rng.integers(len(self.demonstration_examples)))])
        return batch

    def preferred_actions_for_state(self, state) -> list:
        return list(self.expert_action_library.get(state.tensor.tobytes(), ()))

    def _build_expert_action_library(self) -> dict[bytes, tuple]:
        library: dict[bytes, list] = {}
        factorizations = known_factorizations(
            self.config.game.rows,
            self.config.game.inner,
            self.config.game.cols,
            self.config.game.modulus,
        )
        for _, factorization in sorted(factorizations, key=lambda item: len(item[1])):
            state = self.game.reset()
            for factor in factorization:
                key = state.tensor.tobytes()
                bucket = library.setdefault(key, [])
                if factor.signature() not in {existing.signature() for existing in bucket}:
                    bucket.append(factor)
                state, _, _ = self.game.step(state, factor)
        return {key: tuple(value) for key, value in library.items()}


def _suffix_returns(rewards: list[float]) -> list[float]:
    returns = [0.0] * len(rewards)
    running = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        running = rewards[index] + running
        returns[index] = running
    return returns


def _episode_sort_key(summary: EpisodeSummary) -> tuple[int, int, int, float]:
    return (
        0 if summary.solved else 1,
        summary.steps if summary.solved else summary.remaining_nonzero,
        summary.remaining_nonzero,
        -summary.total_return,
    )
