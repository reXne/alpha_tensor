from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .config import BeamSearchConfig
from .factors import RankOneFactor
from .mcts import SampledMCTS
from .model import PolicyValueNetwork
from .tensor_game import TensorGame, TensorState


@dataclass
class BeamSearchSolution:
    solved: bool
    actions: list[RankOneFactor]
    steps: int
    remaining_nonzero: int
    total_reward: float
    search_score: float


@dataclass
class BeamState:
    state: TensorState
    actions: tuple[RankOneFactor, ...]
    total_reward: float
    search_score: float


class BeamSearchSolver:
    def __init__(self, config: BeamSearchConfig):
        self.config = config

    def solve(
        self,
        game: TensorGame,
        model: PolicyValueNetwork,
        mcts: SampledMCTS,
        rng: np.random.Generator,
        preferred_action_provider: Callable[[TensorState], list[RankOneFactor]] | None = None,
        max_depth: int | None = None,
        attempts: int | None = None,
    ) -> BeamSearchSolution:
        depth_limit = max_depth if max_depth is not None else self.config.max_depth
        depth_limit = depth_limit if depth_limit is not None else game.max_steps
        search_attempts = attempts if attempts is not None else self.config.restart_attempts

        best_solution: BeamSearchSolution | None = None
        for _ in range(max(1, search_attempts)):
            solution = self._single_attempt(
                game,
                model,
                mcts,
                rng,
                preferred_action_provider,
                depth_limit,
            )
            if best_solution is None or _solution_sort_key(solution) < _solution_sort_key(best_solution):
                best_solution = solution

        if best_solution is None:
            raise RuntimeError("Beam search did not produce any solution candidate.")
        return best_solution

    def _single_attempt(
        self,
        game: TensorGame,
        model: PolicyValueNetwork,
        mcts: SampledMCTS,
        rng: np.random.Generator,
        preferred_action_provider: Callable[[TensorState], list[RankOneFactor]] | None,
        depth_limit: int,
    ) -> BeamSearchSolution:
        start = BeamState(
            state=game.reset(),
            actions=(),
            total_reward=0.0,
            search_score=0.0,
        )
        beam = [start]
        best = start

        for _ in range(depth_limit):
            expanded: dict[bytes, BeamState] = {}
            for candidate in beam:
                if game.is_solved(candidate.state):
                    self._maybe_store_state(expanded, candidate)
                    continue

                completion = self._exact_completion(candidate, game, depth_limit)
                if completion is not None:
                    self._maybe_store_state(expanded, completion)
                    if _beam_state_sort_key(completion, game) < _beam_state_sort_key(best, game):
                        best = completion
                    continue

                for successor in self._expand_state(
                    candidate,
                    game,
                    model,
                    mcts,
                    rng,
                    preferred_action_provider,
                ):
                    self._maybe_store_state(expanded, successor)
                    if _beam_state_sort_key(successor, game) < _beam_state_sort_key(best, game):
                        best = successor

            if not expanded:
                break

            beam = sorted(expanded.values(), key=lambda item: _beam_state_sort_key(item, game))[
                : self.config.beam_width
            ]
            if beam and _beam_state_sort_key(beam[0], game) < _beam_state_sort_key(best, game):
                best = beam[0]
            if beam and game.is_solved(beam[0].state):
                best = beam[0]
                break

        return BeamSearchSolution(
            solved=game.is_solved(best.state),
            actions=list(best.actions),
            steps=len(best.actions),
            remaining_nonzero=int(np.count_nonzero(best.state.tensor)),
            total_reward=best.total_reward,
            search_score=best.search_score,
        )

    def _expand_state(
        self,
        beam_state: BeamState,
        game: TensorGame,
        model: PolicyValueNetwork,
        mcts: SampledMCTS,
        rng: np.random.Generator,
        preferred_action_provider: Callable[[TensorState], list[RankOneFactor]] | None,
    ) -> list[BeamState]:
        result = mcts.search(
            game,
            model,
            beam_state.state,
            rng,
            temperature=0.0,
            preferred_action_provider=preferred_action_provider,
            add_root_noise=False,
        )
        preferred_actions = preferred_action_provider(beam_state.state) if preferred_action_provider is not None else []
        preferred_signatures = {action.signature() for action in preferred_actions}
        ranked_indices = self._rank_candidate_indices(
            game,
            beam_state.state,
            result.policy,
            result.candidate_actions,
            preferred_actions,
        )
        successors = []
        for index in ranked_indices:
            action = result.candidate_actions[index]
            next_state, reward, _ = game.step(beam_state.state, action)
            successors.append(
                BeamState(
                    state=next_state,
                    actions=beam_state.actions + (action,),
                    total_reward=beam_state.total_reward + reward,
                    search_score=beam_state.search_score + self._candidate_priority(
                        game,
                        beam_state.state,
                        result.policy[index],
                        action,
                        action.signature() in preferred_signatures,
                    ),
                )
            )
        return successors

    def _rank_candidate_indices(
        self,
        game: TensorGame,
        state: TensorState,
        policy: np.ndarray,
        actions: list[RankOneFactor],
        preferred_actions: list[RankOneFactor],
    ) -> list[int]:
        preferred_signatures = {action.signature() for action in preferred_actions}
        scores = np.array(
            [
                self._candidate_priority(game, state, prior, action, action.signature() in preferred_signatures)
                for prior, action in zip(policy, actions)
            ],
            dtype=np.float64,
        )
        order = list(np.argsort(scores)[::-1])

        preferred_indices = [index for index, action in enumerate(actions) if action.signature() in preferred_signatures]

        selected: list[int] = []
        seen: set[int] = set()
        for index in preferred_indices + order:
            if index not in seen:
                seen.add(index)
                selected.append(index)
            if len(selected) >= self.config.branching_factor:
                break
        return selected

    def _candidate_priority(
        self,
        game: TensorGame,
        state: TensorState,
        policy: float,
        action: RankOneFactor,
        is_preferred: bool,
    ) -> float:
        heuristic = game.score_action(state, action)
        bonus = self.config.expert_bonus if is_preferred else 0.0
        return (
            self.config.policy_weight * float(np.log(policy + 1e-9))
            + self.config.heuristic_weight * heuristic
            + bonus
        )

    def _maybe_store_state(self, expanded: dict[bytes, BeamState], candidate: BeamState) -> None:
        key = candidate.state.tensor.tobytes()
        current = expanded.get(key)
        if current is None or candidate.search_score > current.search_score:
            expanded[key] = candidate

    def _exact_completion(
        self,
        candidate: BeamState,
        game: TensorGame,
        depth_limit: int,
    ) -> BeamState | None:
        remaining_steps = depth_limit - len(candidate.actions)
        remaining_nonzero = int(np.count_nonzero(candidate.state.tensor))
        if remaining_nonzero == 0:
            return candidate
        if remaining_nonzero > remaining_steps:
            return None

        actions = list(candidate.actions)
        state = candidate.state
        total_reward = candidate.total_reward
        search_score = candidate.search_score
        for action in game.greedy_entry_completion(state):
            state, reward, _ = game.step(state, action)
            actions.append(action)
            total_reward += reward
            search_score += game.score_action(state, action)
        return BeamState(
            state=state,
            actions=tuple(actions),
            total_reward=total_reward,
            search_score=search_score,
        )


def _beam_state_sort_key(item: BeamState, game: TensorGame) -> tuple[int, int, float, int]:
    remaining_nonzero = int(np.count_nonzero(item.state.tensor))
    if game.is_solved(item.state):
        return (0, len(item.actions), remaining_nonzero, -item.search_score)
    return (1, 0, -item.search_score, remaining_nonzero)


def _solution_sort_key(item: BeamSearchSolution) -> tuple[int, int, float, int]:
    if item.solved:
        return (0, item.steps, item.remaining_nonzero, -item.search_score)
    return (1, 0, -item.search_score, item.remaining_nonzero)
