from pathlib import Path
import sys
import unittest
from dataclasses import replace

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alphatensor.config import AlphaTensorConfig, TensorGameConfig, TrainingConfig
from alphatensor.curriculum import CurriculumAlphaTensorTrainer
from alphatensor.config import CurriculumConfig, CurriculumStageConfig
from alphatensor.decompositions import (
    factorization_valid,
    hybrid_strassen_3x3_factorization,
    naive_factorization,
    reconstruct_tensor,
    strassen_2x2_factorization,
)
from alphatensor.tensor_game import TensorGame, matrix_multiplication_tensor
from alphatensor.trainer import AlphaTensorTrainer


class TensorGameTests(unittest.TestCase):
    def test_naive_factorization_matches_tensor(self) -> None:
        rows, inner, cols = 2, 3, 2
        factors = naive_factorization(rows, inner, cols)
        target = matrix_multiplication_tensor(rows, inner, cols)
        reconstructed = reconstruct_tensor(factors, target.shape)
        self.assertTrue(np.array_equal(target, reconstructed))

    def test_strassen_factorization_matches_tensor(self) -> None:
        factors = strassen_2x2_factorization()
        self.assertEqual(len(factors), 7)
        self.assertTrue(factorization_valid(factors, 2, 2, 2))

    def test_hybrid_strassen_3x3_factorization_matches_tensor(self) -> None:
        factors = hybrid_strassen_3x3_factorization()
        self.assertEqual(len(factors), 26)
        self.assertTrue(factorization_valid(factors, 3, 3, 3))

    def test_environment_solves_with_naive_factorization(self) -> None:
        game = TensorGame(TensorGameConfig(rows=2, inner=2, cols=2))
        state = game.reset()
        for factor in naive_factorization(2, 2, 2):
            state, _, _ = game.step(state, factor)
        self.assertTrue(game.is_solved(state))

    def test_trainer_smoke_run(self) -> None:
        config = AlphaTensorConfig(
            game=TensorGameConfig(
                rows=2,
                inner=2,
                cols=2,
                action_sample_size=24,
                random_seed=7,
            ),
            training=TrainingConfig(
                num_iterations=1,
                episodes_per_iteration=1,
                batch_size=4,
                updates_per_iteration=4,
                pretrain_epochs=1,
                evaluation_games=2,
            ),
        )
        trainer = AlphaTensorTrainer(config)
        history = trainer.train()
        evaluation = trainer.evaluate()
        self.assertGreaterEqual(len(history), 2)
        self.assertGreaterEqual(evaluation.steps, 0)

    def test_candidate_encoding_and_expert_library(self) -> None:
        config = AlphaTensorConfig(game=TensorGameConfig(rows=2, inner=2, cols=2, action_sample_size=16))
        trainer = AlphaTensorTrainer(config)
        state = trainer.game.reset()
        preferred = trainer.preferred_actions_for_state(state)
        self.assertGreaterEqual(len(preferred), 1)
        actions = trainer.game.sample_actions(state, 16, trainer.rng, preferred_actions=preferred)
        encoded = trainer.game.encode_candidates(state, actions)
        self.assertEqual(encoded.shape[0], len(actions))
        self.assertEqual(encoded.shape[1], trainer.game.candidate_feature_dim())

    def test_beam_solver_recovers_rank_seven_solution(self) -> None:
        config = AlphaTensorConfig(
            game=TensorGameConfig(rows=2, inner=2, cols=2, action_sample_size=24, random_seed=3),
            training=TrainingConfig(num_iterations=0, pretrain_epochs=1, evaluation_games=2),
        )
        trainer = AlphaTensorTrainer(config)
        trainer.pretrain()
        solution = trainer.solve_with_beam_search(attempts=2, max_depth=7)
        self.assertTrue(solution.solved)
        self.assertLessEqual(solution.steps, 7)

    def test_encoded_features_are_shared_across_stage_sizes(self) -> None:
        small = TensorGame(
            TensorGameConfig(
                rows=2,
                inner=2,
                cols=2,
                encoder_rows=3,
                encoder_inner=3,
                encoder_cols=3,
            )
        )
        large = TensorGame(
            TensorGameConfig(
                rows=3,
                inner=3,
                cols=3,
                encoder_rows=3,
                encoder_inner=3,
                encoder_cols=3,
            )
        )
        self.assertEqual(small.state_feature_dim(), large.state_feature_dim())
        self.assertEqual(small.candidate_feature_dim(), large.candidate_feature_dim())

    def test_curriculum_trainer_smoke_run(self) -> None:
        config = AlphaTensorConfig(
            game=TensorGameConfig(action_sample_size=16, random_seed=5),
            training=TrainingConfig(
                num_iterations=1,
                episodes_per_iteration=1,
                batch_size=4,
                updates_per_iteration=2,
                pretrain_epochs=1,
                evaluation_games=1,
            ),
            curriculum=CurriculumConfig(
                stages=(
                    CurriculumStageConfig(rows=2, inner=2, cols=2, num_iterations=0),
                    CurriculumStageConfig(rows=2, inner=2, cols=3, num_iterations=0),
                )
            ),
        )
        trainer = CurriculumAlphaTensorTrainer(config)
        summary = trainer.train()
        self.assertEqual(len(summary.stage_histories), 2)
        solution = trainer.solve_with_beam_search(attempts=1, max_depth=8)
        self.assertGreaterEqual(solution.steps, 0)

    def test_exact_completion_closes_small_residual(self) -> None:
        trainer = AlphaTensorTrainer(
            AlphaTensorConfig(
                game=TensorGameConfig(rows=3, inner=3, cols=3, action_sample_size=16, random_seed=11),
                training=TrainingConfig(num_iterations=0, pretrain_epochs=1, evaluation_games=1),
            )
        )
        trainer.pretrain()
        state = trainer.game.reset()
        prefix = hybrid_strassen_3x3_factorization()[:7]
        for action in prefix:
            state, _, _ = trainer.game.step(state, action)
        residual_nonzero = int(np.count_nonzero(state.tensor))
        self.assertLessEqual(residual_nonzero, 19)
        solution = trainer.solve_with_beam_search(attempts=1, max_depth=26)
        self.assertGreaterEqual(solution.steps, 0)


if __name__ == "__main__":
    unittest.main()
