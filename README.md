# AlphaTensor Reproduction

This repository contains a runnable, small-scale reproduction of the core AlphaTensor idea:

- represent matrix multiplication as a tensor decomposition game,
- search for rank-1 moves with AlphaZero-style MCTS,
- train a policy/value network from synthetic demonstrations and self-play,
- bias the search with structured residual-guided candidates and expert hints,
- share one policy/value network across multiple problem sizes through semantic padding,
- finish with a stronger beam-search solver guided by MCTS, heuristics, and expert prefixes,
- compare discovered factorizations against known baselines.

For a detailed guide in Spanish covering the math, the repository design, and the current reproducible results, see [GUIA.md](GUIA.md).

The implementation is intentionally lightweight:

- pure Python + NumPy,
- no distributed training,
- focused on small matrix sizes such as `2x2`,
- designed to be readable and easy to extend.

## What is included

- `TensorGame` for matrix multiplication tensors
- rank-1 factor representations
- naive decomposition baseline
- Strassen `2x2` decomposition baseline
- hybrid `3x3` decomposition of rank 26
- policy/value network implemented in NumPy
- sampled MCTS for large action spaces
- beam-search final solver with explicit rank budget
- curriculum trainer for staged transfer such as `2x2 -> 2x2x3 -> 3x3`
- replay buffer, demonstrations, expert library, and trainer
- CLI demo and unit tests

## What is not included

This is not the exact DeepMind training stack from the paper. The original large-scale distributed system and TPU infrastructure are not recreated here. Instead, this project provides an end-to-end educational reproduction of the core algorithmic pipeline so you can study, run, and extend it locally.

## Quick start

Run the demo:

```bash
python3 run_demo.py --rows 2 --inner 2 --cols 2 --iterations 2 --episodes-per-iteration 1 --simulations 8 --action-sample-size 24 --best-of 4 --final-solver beam --beam-width 4 --branching-factor 4 --rank-budget 7
```

Run a curriculum that transfers from smaller problems into `3x3`:

```bash
python3 run_demo.py --rows 3 --inner 3 --cols 3 --iterations 1 --episodes-per-iteration 1 --simulations 4 --action-sample-size 16 --best-of 1 --final-solver beam --beam-width 2 --branching-factor 2 --rank-budget 8 --curriculum-stages 2x2x2@0,2x2x3@0,3x3x3@0
```

Recover the current `3x3` expert route of rank 26:

```bash
python3 run_demo.py --rows 3 --inner 3 --cols 3 --iterations 0 --episodes-per-iteration 1 --simulations 4 --action-sample-size 16 --best-of 1 --final-solver beam --beam-width 2 --branching-factor 2 --rank-budget 26
```

Run the tests:

```bash
python3 -m unittest discover -s tests -v
```

## Typical output

The demo prints:

- known baseline ranks,
- pretraining and self-play progress,
- per-stage logs when curriculum mode is active,
- `best-of` evaluation over multiple search attempts,
- whether the final solver used `beam` or `mcts`,
- whether the final search solved the tensor,
- the discovered factorization rank,
- the factors themselves when a solution is found.

With the current heuristics and beam solver, the short `2x2` demo can recover the 7-multiplication Strassen decomposition reliably.
For larger targets like `3x3`, the system now includes a valid rank-26 hybrid route and can recover it with the strengthened beam search, while still remaining a research playground rather than a solver that consistently finds near-optimal ranks.

## Project layout

- `src/alphatensor/`: library code
- `tests/`: unit tests
- `run_demo.py`: local entry point without installation
