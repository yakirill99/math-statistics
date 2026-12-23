"""Доверительные интервалы для среднего нормальной выборки (кейс ПЗ-1, §3.5).

Доверительным интервалом параметра θ с уровнем доверия p называют интервал,
который покрывает неизвестный параметр с заданной надёжностью: P(L ≤ θ ≤ U) = p.
Для среднего нормальной выборки реализованы оба случая кейса:

  известная дисперсия:   x̄ ± z_{1−(1−p)/2} · σ/√n,
  неизвестная дисперсия: x̄ ± t_{1−(1−p)/2, n−1} · s/√n,

где z_α и t_α — квантили стандартного нормального и распределения Стьюдента.
Квантиль двусторонний: уровень (1−p)/2 отрезается с каждой стороны.
"""

from __future__ import annotations

import math

from scipy import stats


def _validate_common(n: int, confidence: float) -> None:
    if n < 1:
        msg = f"размер выборки n должен быть >= 1, получено {n}"
        raise ValueError(msg)
    if not 0.0 < confidence < 1.0:
        msg = f"уровень доверия p должен быть в (0; 1), получено {confidence}"
        raise ValueError(msg)


def z_quantile(confidence: float) -> float:
    """Двусторонний квантиль z_{1−(1−p)/2} стандартного нормального распределения.

    Например, для p = 0.95 это z_{0.975} ≈ 1.96: с каждой стороны интервала
    отрезается по 2.5% вероятности.
    """
    _validate_common(1, confidence)
    return float(stats.norm.ppf(1 - (1 - confidence) / 2))


def mean_interval_known_sigma(
    mean: float, sigma: float, n: int, confidence: float
) -> tuple[float, float]:
    """ДИ для среднего μ при известной дисперсии: x̄ ± z_{1−(1−p)/2}·σ/√n.

    Именно этот случай — в задании ПЗ-1: дана σ² (дисперсия), а не выборка,
    поэтому стандартное отклонение σ известно точно и квантиль берётся
    нормальный, без поправок Стьюдента. Возвращает (нижняя, верхняя) границы.
    """
    _validate_common(n, confidence)
    if sigma <= 0:
        msg = f"sigma должна быть > 0, получено {sigma}"
        raise ValueError(msg)
    half = z_quantile(confidence) * sigma / math.sqrt(n)
    return (mean - half, mean + half)


def mean_interval_unknown_sigma(
    mean: float, s: float, n: int, confidence: float
) -> tuple[float, float]:
    """ДИ для среднего μ при неизвестной дисперсии: x̄ ± t_{1−(1−p)/2, n−1}·s/√n.

    σ заменяется выборочным стандартным отклонением s, а нормальный квантиль —
    квантилем Стьюдента с n−1 степенями свободы: при малых n интервал честно
    шире (неопределённость оценки σ), при больших n почти совпадает с z-интервалом.
    """
    _validate_common(n, confidence)
    if s <= 0:
        msg = f"s должна быть > 0, получено {s}"
        raise ValueError(msg)
    half = float(stats.t.ppf(1 - (1 - confidence) / 2, df=n - 1)) * s / math.sqrt(n)
    return (mean - half, mean + half)
