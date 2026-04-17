from __future__ import annotations

from typing import Iterable

import numpy as np

from .factors import RankOneFactor, format_factor
from .tensor_game import matrix_multiplication_tensor


def reconstruct_tensor(
    factors: Iterable[RankOneFactor],
    shape: tuple[int, int, int],
    modulus: int | None = None,
) -> np.ndarray:
    tensor = np.zeros(shape, dtype=np.int32)
    for factor in factors:
        tensor += factor.to_tensor().astype(np.int32)
    if modulus is not None:
        tensor %= modulus
    return tensor.astype(np.int16)


def naive_factorization(rows: int, inner: int, cols: int) -> list[RankOneFactor]:
    factors: list[RankOneFactor] = []
    for i in range(rows):
        for p in range(inner):
            for j in range(cols):
                u = np.zeros(rows * inner, dtype=np.int16)
                v = np.zeros(inner * cols, dtype=np.int16)
                w = np.zeros(rows * cols, dtype=np.int16)
                u[i * inner + p] = 1
                v[p * cols + j] = 1
                w[i * cols + j] = 1
                factors.append(RankOneFactor(u, v, w))
    return factors


def strassen_2x2_factorization() -> list[RankOneFactor]:
    return [
        RankOneFactor([1, 0, 0, 1], [1, 0, 0, 1], [1, 0, 0, 1]),
        RankOneFactor([0, 0, 1, 1], [1, 0, 0, 0], [0, 0, 1, -1]),
        RankOneFactor([1, 0, 0, 0], [0, 1, 0, -1], [0, 1, 0, 1]),
        RankOneFactor([0, 0, 0, 1], [-1, 0, 1, 0], [1, 0, 1, 0]),
        RankOneFactor([1, 1, 0, 0], [0, 0, 0, 1], [-1, 1, 0, 0]),
        RankOneFactor([-1, 0, 1, 0], [1, 1, 0, 0], [0, 0, 0, 1]),
        RankOneFactor([0, 1, 0, -1], [0, 0, 1, 1], [1, 0, 0, 0]),
    ]


def embed_factorization(
    factors: Iterable[RankOneFactor],
    *,
    full_rows: int,
    full_inner: int,
    full_cols: int,
    sub_rows: int,
    sub_inner: int,
    sub_cols: int,
    row_offset: int,
    inner_offset: int,
    col_offset: int,
) -> list[RankOneFactor]:
    embedded: list[RankOneFactor] = []
    for factor in factors:
        u = np.zeros(full_rows * full_inner, dtype=np.int16)
        v = np.zeros(full_inner * full_cols, dtype=np.int16)
        w = np.zeros(full_rows * full_cols, dtype=np.int16)

        for sub_u_index, value in enumerate(factor.u):
            if value == 0:
                continue
            row = sub_u_index // sub_inner
            inner = sub_u_index % sub_inner
            full_u_index = (row_offset + row) * full_inner + (inner_offset + inner)
            u[full_u_index] = int(value)

        for sub_v_index, value in enumerate(factor.v):
            if value == 0:
                continue
            inner = sub_v_index // sub_cols
            col = sub_v_index % sub_cols
            full_v_index = (inner_offset + inner) * full_cols + (col_offset + col)
            v[full_v_index] = int(value)

        for sub_w_index, value in enumerate(factor.w):
            if value == 0:
                continue
            row = sub_w_index // sub_cols
            col = sub_w_index % sub_cols
            full_w_index = (row_offset + row) * full_cols + (col_offset + col)
            w[full_w_index] = int(value)

        embedded.append(RankOneFactor(u, v, w))
    return embedded


def hybrid_strassen_3x3_factorization() -> list[RankOneFactor]:
    full_rows, full_inner, full_cols = 3, 3, 3
    factors: list[RankOneFactor] = []

    factors.extend(
        embed_factorization(
            strassen_2x2_factorization(),
            full_rows=full_rows,
            full_inner=full_inner,
            full_cols=full_cols,
            sub_rows=2,
            sub_inner=2,
            sub_cols=2,
            row_offset=0,
            inner_offset=0,
            col_offset=0,
        )
    )

    block_specs = [
        (2, 1, 2, 0, 2, 0),
        (2, 2, 1, 0, 0, 2),
        (2, 1, 1, 0, 2, 2),
        (1, 2, 2, 2, 0, 0),
        (1, 1, 2, 2, 2, 0),
        (1, 2, 1, 2, 0, 2),
        (1, 1, 1, 2, 2, 2),
    ]
    for sub_rows, sub_inner, sub_cols, row_offset, inner_offset, col_offset in block_specs:
        factors.extend(
            embed_factorization(
                naive_factorization(sub_rows, sub_inner, sub_cols),
                full_rows=full_rows,
                full_inner=full_inner,
                full_cols=full_cols,
                sub_rows=sub_rows,
                sub_inner=sub_inner,
                sub_cols=sub_cols,
                row_offset=row_offset,
                inner_offset=inner_offset,
                col_offset=col_offset,
            )
        )
    return factors


def known_factorizations(
    rows: int,
    inner: int,
    cols: int,
    modulus: int | None = None,
) -> list[tuple[str, list[RankOneFactor]]]:
    decompositions = [("naive", naive_factorization(rows, inner, cols))]
    if rows == inner == cols == 2 and modulus is None:
        decompositions.append(("strassen", strassen_2x2_factorization()))
    if rows == inner == cols == 3 and modulus is None:
        decompositions.append(("hybrid_strassen_3x3", hybrid_strassen_3x3_factorization()))
    return decompositions


def factorization_valid(
    factors: Iterable[RankOneFactor],
    rows: int,
    inner: int,
    cols: int,
    modulus: int | None = None,
) -> bool:
    target = matrix_multiplication_tensor(rows, inner, cols, modulus)
    reconstructed = reconstruct_tensor(factors, target.shape, modulus)
    return bool(np.array_equal(target, reconstructed))


def format_factorization(name: str, factors: Iterable[RankOneFactor]) -> str:
    lines = [f"{name} rank={len(list(factors))}"]
    for index, factor in enumerate(factors, start=1):
        lines.append(f"  {index:02d}: {format_factor(factor)}")
    return "\n".join(lines)
