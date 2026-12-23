"""Воспроизводимость стохастических проверок: генератор с фиксированным seed.

Seed берётся из configs/config.yaml и передаётся в Монте-Карло проверки
(например, оценку покрытия доверительного интервала в ПЗ-1): одинаковый
seed — одинаковые «случайные» числа, результат воспроизводим на любом
машине и в CI.
"""

from __future__ import annotations

import numpy as np


def make_rng(seed: int) -> np.random.Generator:
    """Создать генератор numpy с фиксированным seed (PCG64)."""
    if seed < 0:
        msg = f"seed должен быть неотрицательным, получено {seed}"
        raise ValueError(msg)
    return np.random.default_rng(seed)
