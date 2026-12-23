"""A/B тест двух долей: размер выборки, z-тест, доверительные интервалы (ПЗ-2).

Учебные реализации формул кейса «Сравнительная аналитика»:
- размер эффекта Коэна h и требуемый размер группы (нормальное приближение,
  двусторонний тест, ratio = n2/n1);
- двухдолевой z-тест с объединённой дисперсией (формула §45 кейса);
- доверительный интервал доли в нормальном приближении.

Все функции сверяются со statsmodels в тестах (расхождение ~0) — statsmodels
выступает авторитетной проверкой, как шаблон кейса в ПЗ-1.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from scipy.stats import norm


def _validate_proportions(*values: float) -> None:
    for p in values:
        if not 0.0 <= p <= 1.0:
            msg = f"доля должна быть в [0; 1], получено {p}"
            raise ValueError(msg)


def cohen_h_proportions(p1: float, p2: float) -> float:
    """Размер эффекта Коэна h = 2·(arcsin√p1 − arcsin√p2) для двух долей.

    Совпадает с statsmodels.stats.proportion.proportion_effectsize.
    """
    _validate_proportions(p1, p2)
    return 2.0 * (math.asin(math.sqrt(p1)) - math.asin(math.sqrt(p2)))


def required_sample_two_proportions(
    effect_size: float, alpha: float, power: float, ratio: float = 1.0
) -> float:
    """Минимальный размер ПЕРВОЙ группы (нормальное приближение, двусторонний тест).

    Закрытая форма, соответствующая statsmodels NormalIndPower.solve_power:
    эффективное число наблюдений в формуле мощности n_eff = n1·ratio/(1+ratio),
    поэтому n1 = (z_{1−α/2} + z_{power})²/h² · (1+ratio)/ratio.

    :param effect_size: размер эффекта Коэна h (знак не важен — берём модуль);
    :param ratio: отношение размеров групп n2/n1.
    """
    if effect_size == 0:
        msg = "effect_size = 0: разницы долей нет, размер выборки не определён"
        raise ValueError(msg)
    if not 0.0 < alpha < 1.0 or not 0.0 < power < 1.0:
        msg = f"alpha и power должны быть в (0; 1), получено alpha={alpha}, power={power}"
        raise ValueError(msg)
    if ratio <= 0:
        msg = f"ratio должен быть > 0, получено {ratio}"
        raise ValueError(msg)
    h = abs(effect_size)
    z_alpha = norm.ppf(1 - alpha / 2)
    z_power = norm.ppf(power)
    return (z_alpha + z_power) ** 2 / h**2 * (1 + ratio) / ratio


def two_proportion_ztest(successes: Sequence[int], nobs: Sequence[int]) -> tuple[float, float]:
    """Двусторонний z-тест равенства двух долей с объединённой дисперсией.

    Формула из кейса (§45):  Z = (p̂1 − p̂2) / √(P(1−P)(1/n1 + 1/n2)),
    P = (x1 + x2)/(n1 + n2); p-value = 2·(1 − Φ(|Z|)).

    Соглашение о знаке как в statsmodels.proportions_ztest:
    z > 0 означает, что доля ПЕРВОЙ группы больше.
    """
    if len(successes) != 2 or len(nobs) != 2:
        msg = "ожидаются ровно две группы: successes=[x1, x2], nobs=[n1, n2]"
        raise ValueError(msg)
    x1, x2 = (int(s) for s in successes)
    n1, n2 = (int(n) for n in nobs)
    if not 0 <= x1 <= n1 or not 0 <= x2 <= n2:
        msg = f"число успехов должно быть в [0; n]: {successes} при nobs={nobs}"
        raise ValueError(msg)
    if n1 <= 0 or n2 <= 0:
        msg = f"размеры групп должны быть > 0: nobs={nobs}"
        raise ValueError(msg)
    p1, p2 = x1 / n1, x2 / n2
    pooled = (x1 + x2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0:
        msg = "нулевая стандартная ошибка: обе доли 0 или 1 — тест не определён"
        raise ValueError(msg)
    z = (p1 - p2) / se
    pvalue = 2 * norm.sf(abs(z))
    return z, float(pvalue)


def proportion_confint_normal(
    successes: int, nobs: int, alpha: float = 0.05
) -> tuple[float, float]:
    """Доверительный интервал доли в нормальном приближении (метод 'normal').

    p̂ ± z_{1−α/2}·√(p̂(1−p̂)/n) — совпадает с statsmodels proportion_confint(method='normal').
    """
    if nobs <= 0:
        msg = f"размер группы должен быть > 0, получено {nobs}"
        raise ValueError(msg)
    if not 0 <= successes <= nobs:
        msg = f"число успехов должно быть в [0; n]: {successes} при n={nobs}"
        raise ValueError(msg)
    if not 0.0 < alpha < 1.0:
        msg = f"alpha должна быть в (0; 1), получено {alpha}"
        raise ValueError(msg)
    phat = successes / nobs
    half = norm.ppf(1 - alpha / 2) * math.sqrt(phat * (1 - phat) / nobs)
    return phat - half, phat + half


def intervals_overlap(first: tuple[float, float], second: tuple[float, float]) -> bool:
    """Пересекаются ли два замкнутых интервала [a1, b1] и [a2, b2]."""
    a1, b1 = sorted(first)
    a2, b2 = sorted(second)
    return a1 <= b2 and a2 <= b1
