from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .config import MCTSConfig
from .factors import RankOneFactor
from .model import PolicyValueNetwork
from .tensor_game import TensorGame, TensorState


@dataclass
class SearchResult:
    policy: np.ndarray
    chosen_index: int
    candidate_actions: list[RankOneFactor]
    candidate_features: np.ndarray
    root_value: float

    @property
    def chosen_action(self) -> RankOneFactor:
        return self.candidate_actions[self.chosen_index]


class SearchNode:
    def __init__(
        self,
        state: TensorState,
        prior: float,
        reward_from_parent: float = 0.0,
    ):
        self.state = state
        self.prior = prior
        self.reward_from_parent = reward_from_parent
        self.visit_count = 0
        self.value_sum = 0.0
        self.candidate_actions: list[RankOneFactor] = []
        self.candidate_features: np.ndarray | None = None
        self.children: list[SearchNode] = []

    def expanded(self) -> bool:
        return bool(self.children)

    def value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count


class SampledMCTS:
    def __init__(self, config: MCTSConfig):
        self.config = config

    def search(
        self,
        game: TensorGame,
        model: PolicyValueNetwork,
        root_state: TensorState,
        rng: np.random.Generator,
        temperature: float | None = None,
        preferred_action_provider: Callable[[TensorState], list[RankOneFactor]] | None = None,
        add_root_noise: bool = True,
    ) -> SearchResult:
        root = SearchNode(root_state, prior=1.0)
        root_value = self._expand(root, game, model, rng, preferred_action_provider)
        if add_root_noise:
            self._add_root_noise(root, rng)

        for _ in range(self.config.num_simulations):
            self._simulate(root, game, model, rng, preferred_action_provider)

        visits = np.array([child.visit_count for child in root.children], dtype=np.float64)
        if np.sum(visits) == 0:
            policy = np.full(len(root.children), 1.0 / max(1, len(root.children)), dtype=np.float64)
        else:
            policy = visits / np.sum(visits)

        chosen_index = self._sample_policy(
            policy,
            rng,
            self.config.temperature if temperature is None else temperature,
        )
        return SearchResult(
            policy=policy,
            chosen_index=chosen_index,
            candidate_actions=root.candidate_actions,
            candidate_features=root.candidate_features if root.candidate_features is not None else np.zeros((0, 0)),
            root_value=root_value,
        )

    def _simulate(
        self,
        root: SearchNode,
        game: TensorGame,
        model: PolicyValueNetwork,
        rng: np.random.Generator,
        preferred_action_provider: Callable[[TensorState], list[RankOneFactor]] | None,
    ) -> None:
        path = [root]
        rewards: list[float] = []
        node = root

        while True:
            if game.is_solved(node.state):
                leaf_value = 0.0
                break
            if node.state.step_count >= game.max_steps:
                leaf_value = 0.0
                break
            if not node.expanded():
                leaf_value = self._expand(node, game, model, rng, preferred_action_provider)
                break
            child = self._select_child(node)
            rewards.append(child.reward_from_parent)
            path.append(child)
            node = child

        values = [0.0] * len(path)
        values[-1] = leaf_value
        for index in range(len(path) - 2, -1, -1):
            values[index] = rewards[index] + self.config.discount * values[index + 1]
        for node, value in zip(path, values):
            node.visit_count += 1
            node.value_sum += value

    def _expand(
        self,
        node: SearchNode,
        game: TensorGame,
        model: PolicyValueNetwork,
        rng: np.random.Generator,
        preferred_action_provider: Callable[[TensorState], list[RankOneFactor]] | None,
    ) -> float:
        if game.is_solved(node.state) or node.state.step_count >= game.max_steps:
            return 0.0

        preferred_actions = preferred_action_provider(node.state) if preferred_action_provider is not None else []
        actions = game.sample_actions(
            node.state,
            game.config.action_sample_size,
            rng,
            preferred_actions=preferred_actions,
        )
        candidate_features = game.encode_candidates(node.state, actions)
        priors, value = model.predict(game.encode_state(node.state), candidate_features)

        node.candidate_actions = actions
        node.candidate_features = candidate_features
        node.children = []
        for action, prior in zip(actions, priors):
            next_state, reward, _ = game.step(node.state, action)
            node.children.append(SearchNode(next_state, float(prior), reward_from_parent=reward))
        return value

    def _select_child(self, node: SearchNode) -> SearchNode:
        exploration_base = np.sqrt(max(1, node.visit_count))
        best_child = node.children[0]
        best_score = -float("inf")
        for child in node.children:
            q_score = child.value()
            u_score = self.config.c_puct * child.prior * exploration_base / (1.0 + child.visit_count)
            score = q_score + u_score
            if score > best_score:
                best_score = score
                best_child = child
        return best_child

    def _add_root_noise(self, root: SearchNode, rng: np.random.Generator) -> None:
        if not root.children:
            return
        alpha = self.config.dirichlet_alpha
        epsilon = self.config.dirichlet_epsilon
        noise = rng.dirichlet([alpha] * len(root.children))
        for child, sample in zip(root.children, noise):
            child.prior = (1.0 - epsilon) * child.prior + epsilon * float(sample)

    def _sample_policy(self, policy: np.ndarray, rng: np.random.Generator, temperature: float) -> int:
        if len(policy) == 1:
            return 0
        if temperature <= 1e-8:
            return int(np.argmax(policy))
        adjusted = np.power(policy + 1e-12, 1.0 / temperature)
        adjusted /= np.sum(adjusted)
        return int(rng.choice(len(policy), p=adjusted))
