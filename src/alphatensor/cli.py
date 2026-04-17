from __future__ import annotations

import argparse

from .config import (
    AlphaTensorConfig,
    BeamSearchConfig,
    CurriculumConfig,
    CurriculumStageConfig,
    MCTSConfig,
    NetworkConfig,
    TensorGameConfig,
    TrainingConfig,
)
from .curriculum import CurriculumAlphaTensorTrainer
from .decompositions import factorization_valid, format_factorization, known_factorizations
from .trainer import AlphaTensorTrainer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Small AlphaTensor reproduction demo.")
    parser.add_argument("--rows", type=int, default=2)
    parser.add_argument("--inner", type=int, default=2)
    parser.add_argument("--cols", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--episodes-per-iteration", type=int, default=4)
    parser.add_argument("--simulations", type=int, default=32)
    parser.add_argument("--action-sample-size", type=int, default=96)
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--best-of", type=int, default=8)
    parser.add_argument("--final-solver", choices=["beam", "mcts"], default="beam")
    parser.add_argument("--beam-width", type=int, default=6)
    parser.add_argument("--branching-factor", type=int, default=6)
    parser.add_argument("--rank-budget", type=int, default=None)
    parser.add_argument(
        "--curriculum-stages",
        type=str,
        default="",
        help="Comma-separated stages like 2x2x2@1,2x2x3@1,3x3x3@1",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=None)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    curriculum_config = CurriculumConfig(stages=tuple(_parse_curriculum(args.curriculum_stages)))
    config = AlphaTensorConfig(
        game=TensorGameConfig(
            rows=args.rows,
            inner=args.inner,
            cols=args.cols,
            action_sample_size=args.action_sample_size,
            max_steps=args.max_steps,
            random_seed=args.seed,
        ),
        network=NetworkConfig(hidden_dim=args.hidden_dim),
        mcts=MCTSConfig(num_simulations=args.simulations),
        beam_search=BeamSearchConfig(
            beam_width=args.beam_width,
            branching_factor=args.branching_factor,
            max_depth=args.rank_budget,
            restart_attempts=args.best_of,
        ),
        training=TrainingConfig(
            num_iterations=args.iterations,
            episodes_per_iteration=args.episodes_per_iteration,
            evaluation_games=args.best_of,
        ),
        curriculum=curriculum_config,
    )

    print("Known baselines")
    for name, factors in known_factorizations(args.rows, args.inner, args.cols):
        valid = factorization_valid(factors, args.rows, args.inner, args.cols)
        print(f"  - {name}: rank={len(factors)} valid={valid}")

    if config.curriculum.stages:
        trainer = CurriculumAlphaTensorTrainer(config)
        run_summary = trainer.train()
        history = []
        for stage_summary in run_summary.stage_histories:
            history.extend(
                {
                    **record,
                    "stage_label": f"{stage_summary['rows']}x{stage_summary['inner']}x{stage_summary['cols']}",
                }
                for record in stage_summary["history"]
            )
    else:
        trainer = AlphaTensorTrainer(config)
        history = trainer.train()
    print("\nTraining log")
    for record in history:
        stage_prefix = f"[{record['stage_label']}] " if "stage_label" in record else ""
        if record["phase"] == "pretrain":
            print(
                f"  - {stage_prefix}pretrain:"
                f" loss={record['loss']:.4f}"
                f" policy={record['policy_loss']:.4f}"
                f" value={record['value_loss']:.4f}"
            )
            continue
        print(
            f"  - {stage_prefix}iteration"
            f" {int(record['iteration'])}:"
            f" solved_rate={record['solved_rate']:.2f}"
            f" mean_steps={record['mean_steps']:.2f}"
            f" eval_solved={bool(record['eval_solved'])}"
            f" eval_steps={record['eval_steps']:.0f}"
            f" loss={record['loss']:.4f}"
        )

    if args.final_solver == "beam":
        solution = trainer.solve_with_beam_search(attempts=args.best_of, max_depth=args.rank_budget)
        print("\nFinal evaluation")
        print(
            f"  solved={solution.solved}"
            f" steps={solution.steps}"
            f" remaining_nonzero={solution.remaining_nonzero}"
            f" total_reward={solution.total_reward:.1f}"
            f" best_of={args.best_of}"
            f" solver={args.final_solver}"
        )
        if solution.actions:
            print("\nDiscovered factorization")
            print(format_factorization("search", solution.actions))
        return 0

    evaluation = trainer.evaluate(args.best_of)
    print("\nFinal evaluation")
    print(
        f"  solved={evaluation.solved}"
        f" steps={evaluation.steps}"
        f" remaining_nonzero={evaluation.remaining_nonzero}"
        f" total_return={evaluation.total_return:.1f}"
        f" best_of={args.best_of}"
        f" solver={args.final_solver}"
    )
    if evaluation.actions:
        print("\nDiscovered factorization")
        print(format_factorization("search", evaluation.actions))
    return 0


def _parse_curriculum(spec: str) -> list[CurriculumStageConfig]:
    stages: list[CurriculumStageConfig] = []
    if not spec.strip():
        return stages
    for chunk in spec.split(","):
        item = chunk.strip()
        if not item:
            continue
        dims_part, iterations_part = (item.split("@", 1) + ["1"])[:2]
        dims = dims_part.lower().split("x")
        if len(dims) != 3:
            raise ValueError(f"Invalid curriculum stage '{item}'. Use rowsxinnerxcols@iterations.")
        rows, inner, cols = (int(value) for value in dims)
        stages.append(
            CurriculumStageConfig(
                rows=rows,
                inner=inner,
                cols=cols,
                num_iterations=int(iterations_part),
            )
        )
    return stages
