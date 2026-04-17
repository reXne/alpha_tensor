from __future__ import annotations

from dataclasses import dataclass, replace

from .config import AlphaTensorConfig, CurriculumStageConfig
from .trainer import AlphaTensorTrainer


@dataclass
class CurriculumRunSummary:
    stage_histories: list[dict]
    final_trainer: AlphaTensorTrainer


class CurriculumAlphaTensorTrainer:
    def __init__(self, config: AlphaTensorConfig):
        if not config.curriculum.stages:
            raise ValueError("CurriculumAlphaTensorTrainer requires at least one stage.")
        self.config = config
        self.stage_specs = list(config.curriculum.stages)
        self.max_rows = max(stage.rows for stage in self.stage_specs)
        self.max_inner = max(stage.inner for stage in self.stage_specs)
        self.max_cols = max(stage.cols for stage in self.stage_specs)
        self.shared_rng = None
        self.shared_model = None
        self.shared_mcts = None
        self.shared_beam_search = None
        self.shared_replay_buffer = None
        self.final_trainer: AlphaTensorTrainer | None = None

    def train(self) -> CurriculumRunSummary:
        stage_histories: list[dict] = []
        for index, stage in enumerate(self.stage_specs, start=1):
            trainer = self._build_stage_trainer(stage)
            history = trainer.train()
            stage_histories.append(
                {
                    "stage_index": index,
                    "rows": stage.rows,
                    "inner": stage.inner,
                    "cols": stage.cols,
                    "history": history,
                }
            )
            self._capture_shared_components(trainer)
            self.final_trainer = trainer

        if self.final_trainer is None:
            raise RuntimeError("Curriculum training did not produce a final trainer.")
        return CurriculumRunSummary(stage_histories=stage_histories, final_trainer=self.final_trainer)

    def solve_with_beam_search(self, attempts: int | None = None, max_depth: int | None = None):
        if self.final_trainer is None:
            raise RuntimeError("Run curriculum training before solving.")
        return self.final_trainer.solve_with_beam_search(attempts=attempts, max_depth=max_depth)

    def _build_stage_trainer(self, stage: CurriculumStageConfig) -> AlphaTensorTrainer:
        stage_game = replace(
            self.config.game,
            rows=stage.rows,
            inner=stage.inner,
            cols=stage.cols,
            encoder_rows=self.max_rows,
            encoder_inner=self.max_inner,
            encoder_cols=self.max_cols,
        )
        stage_training = replace(
            self.config.training,
            num_iterations=stage.num_iterations,
            episodes_per_iteration=stage.episodes_per_iteration
            if stage.episodes_per_iteration is not None
            else self.config.training.episodes_per_iteration,
            updates_per_iteration=stage.updates_per_iteration
            if stage.updates_per_iteration is not None
            else self.config.training.updates_per_iteration,
            evaluation_games=stage.evaluation_games
            if stage.evaluation_games is not None
            else self.config.training.evaluation_games,
        )
        stage_config = replace(
            self.config,
            game=stage_game,
            training=stage_training,
        )
        return AlphaTensorTrainer(
            stage_config,
            rng=self.shared_rng,
            model=self.shared_model,
            mcts=self.shared_mcts,
            beam_search=self.shared_beam_search,
            replay_buffer=self.shared_replay_buffer,
        )

    def _capture_shared_components(self, trainer: AlphaTensorTrainer) -> None:
        self.shared_rng = trainer.rng
        self.shared_model = trainer.model
        self.shared_mcts = trainer.mcts
        self.shared_beam_search = trainer.beam_search
        self.shared_replay_buffer = trainer.replay_buffer
