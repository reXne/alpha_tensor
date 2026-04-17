from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TensorGameConfig:
    rows: int = 2
    inner: int = 2
    cols: int = 2
    modulus: Optional[int] = None
    history_size: int = 4
    action_sample_size: int = 96
    heuristic_action_anchors: int = 8
    structured_action_samples: int = 3
    max_vector_support: int = 2
    max_steps: Optional[int] = None
    encoder_rows: Optional[int] = None
    encoder_inner: Optional[int] = None
    encoder_cols: Optional[int] = None
    reward_step_penalty: float = 0.05
    reward_nonzero_weight: float = 0.1
    reward_solve_bonus: float = 1.0
    random_seed: int = 0

    @property
    def tensor_shape(self) -> tuple[int, int, int]:
        return (self.rows * self.inner, self.inner * self.cols, self.rows * self.cols)

    @property
    def effective_max_steps(self) -> int:
        if self.max_steps is not None:
            return self.max_steps
        return (self.rows * self.inner * self.cols) + 4

    @property
    def encoded_rows(self) -> int:
        return self.encoder_rows if self.encoder_rows is not None else self.rows

    @property
    def encoded_inner(self) -> int:
        return self.encoder_inner if self.encoder_inner is not None else self.inner

    @property
    def encoded_cols(self) -> int:
        return self.encoder_cols if self.encoder_cols is not None else self.cols


@dataclass
class NetworkConfig:
    hidden_dim: int = 96
    learning_rate: float = 0.003
    weight_decay: float = 1e-4
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8


@dataclass
class MCTSConfig:
    num_simulations: int = 32
    c_puct: float = 1.5
    dirichlet_alpha: float = 0.3
    dirichlet_epsilon: float = 0.2
    discount: float = 1.0
    temperature: float = 1.0


@dataclass
class BeamSearchConfig:
    beam_width: int = 6
    branching_factor: int = 6
    max_depth: Optional[int] = None
    policy_weight: float = 0.35
    heuristic_weight: float = 0.65
    expert_bonus: float = 100.0
    restart_attempts: int = 4


@dataclass
class TrainingConfig:
    num_iterations: int = 8
    episodes_per_iteration: int = 4
    replay_capacity: int = 2048
    batch_size: int = 16
    updates_per_iteration: int = 48
    pretrain_epochs: int = 4
    evaluation_games: int = 4
    demo_batch_fraction: float = 0.5
    self_play_temperature: float = 1.0
    evaluation_temperature: float = 0.0


@dataclass
class CurriculumStageConfig:
    rows: int
    inner: int
    cols: int
    num_iterations: int = 1
    episodes_per_iteration: Optional[int] = None
    updates_per_iteration: Optional[int] = None
    evaluation_games: Optional[int] = None


@dataclass
class CurriculumConfig:
    stages: tuple[CurriculumStageConfig, ...] = ()


@dataclass
class AlphaTensorConfig:
    game: TensorGameConfig = field(default_factory=TensorGameConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    mcts: MCTSConfig = field(default_factory=MCTSConfig)
    beam_search: BeamSearchConfig = field(default_factory=BeamSearchConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    curriculum: CurriculumConfig = field(default_factory=CurriculumConfig)
