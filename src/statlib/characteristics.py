"""Выборочные характеристики (кейс ПЗ-1, раздел «Характеристики»).

Характеристики из кейса: среднее, медиана, мода, размах (peak-to-peak),
стандартное отклонение (исправленное, ddof=1 — как в np.std(..., ddof=1)
кейса) и интерквантильный размах. Мода — наименьшее из наиболее частых
значений (совпадает с pandas.mode и scipy.stats.mode).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import stats


def sample_characteristics(data: Sequence[float]) -> dict[str, Any]:
    """Посчитать выборочные характеристики по данным.

    Возвращает словарь: mean (среднее), median (медиана), mode и mode_count
    (мода и её частота), range (размах = max − min), std (исправленное
    стандартное отклонение, ddof=1), iqr (интерквантильный размах Q3 − Q1,
    линейная интерполяция квантилей — как в numpy по умолчанию).
    """
    if len(data) == 0:
        msg = "выборка пуста: характеристики не считаются"
        raise ValueError(msg)
    values = np.asarray(data, dtype=float)
    if not np.all(np.isfinite(values)):
        bad = values[~np.isfinite(values)][:3].tolist()
        msg = f"выборка содержит нечисловые/неконечные значения: {bad}"
        raise ValueError(msg)

    mode_result = stats.mode(values, keepdims=False)
    q1, q3 = np.quantile(values, [0.25, 0.75])  # линейная интерполяция
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "mode": float(mode_result.mode),
        "mode_count": int(mode_result.count),
        "range": float(values.max() - values.min()),
        "std": float(values.std(ddof=1)),
        "iqr": float(q3 - q1),
    }
