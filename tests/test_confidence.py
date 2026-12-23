"""Тесты доверительных интервалов statlib.confidence.

Каждый тест фиксирует свойство формулы (§3.5 кейса ПЗ-1): двусторонний
квантиль, симметрия интервала вокруг среднего, ширина против уровня доверия
и размера выборки, разница z- и t-интервалов, валидации. Числа условия в
тестах не хардкодятся — их свойства проверяются на синтетических данных.
"""

import math

import pytest
from scipy import stats

from statlib.confidence import (
    mean_interval_known_sigma,
    mean_interval_unknown_sigma,
    z_quantile,
)

# ------------------------------------------------------------------ квантили


def test_z_quantile_matches_scipy_definition() -> None:
    """z_(1-(1-p)/2): для p=0.95 это квантиль 0.975 стандартного нормального."""
    assert z_quantile(0.95) == pytest.approx(stats.norm.ppf(0.975))
    assert z_quantile(0.90) == pytest.approx(stats.norm.ppf(0.95))
    # 95%: примерно 1.96 — «два сигмы» из правила трёх сигм кейса
    assert z_quantile(0.95) == pytest.approx(1.959964, abs=1e-5)


def test_z_quantile_grows_with_confidence() -> None:
    """Чем выше надёжность, тем дальше квантиль от нуля (шире интервал)."""
    assert z_quantile(0.90) < z_quantile(0.95) < z_quantile(0.99)


# --------------------------------------------------------------- z-интервал


def test_known_sigma_interval_is_symmetric_and_contains_mean() -> None:
    lo, hi = mean_interval_known_sigma(mean=10.0, sigma=2.0, n=100, confidence=0.95)
    assert lo < 10.0 < hi
    assert (10.0 - lo) == pytest.approx(hi - 10.0)


def test_known_sigma_matches_hand_computation() -> None:
    """Ручной расчёт: x̄=50, σ=3, n=500, p=0.95.

    se = 3/√500 = 0.13416407865...; полуширина = 1.95996398454...·se = 0.2629...
    Проверяем структуру формулы: полуширина = z·σ/√n — на синтетических числах.
    """
    mean, sigma, n, p = 5.0, 4.0, 100, 0.95
    lo, hi = mean_interval_known_sigma(mean, sigma, n, p)
    expected_half = stats.norm.ppf(0.975) * sigma / math.sqrt(n)
    assert (hi - lo) == pytest.approx(2 * expected_half)
    assert lo == pytest.approx(mean - expected_half)
    assert hi == pytest.approx(mean + expected_half)


def test_interval_width_grows_with_confidence() -> None:
    args = (3.0, 2.0, 50)
    lo90, hi90 = mean_interval_known_sigma(*args, 0.90)
    lo99, hi99 = mean_interval_known_sigma(*args, 0.99)
    assert (hi99 - lo99) > (hi90 - lo90)


def test_interval_width_shrinks_with_n() -> None:
    """ЗБЧ: при росте n оценка точнее — интервал сужается как 1/√n."""
    lo_small, hi_small = mean_interval_known_sigma(3.0, 2.0, 25, 0.95)
    lo_big, hi_big = mean_interval_known_sigma(3.0, 2.0, 2500, 0.95)
    width_ratio = (hi_big - lo_big) / (hi_small - lo_small)
    assert width_ratio == pytest.approx(math.sqrt(25 / 2500), rel=1e-9)


# --------------------------------------------------------------- t-интервал


def test_unknown_sigma_interval_is_wider_for_small_samples() -> None:
    """При неизвестной σ квантиль Стьюдента толще нормального: интервал шире."""
    args = (10.0, 3.0, 9)
    z_lo, z_hi = mean_interval_known_sigma(*args, 0.95)
    t_lo, t_hi = mean_interval_unknown_sigma(*args, 0.95)
    assert (t_hi - t_lo) > (z_hi - z_lo)


def test_unknown_sigma_converges_to_z_for_large_n() -> None:
    """t_{0.975, df} -> z_{0.975} при росте df: интервалы почти совпадают."""
    z_lo, z_hi = mean_interval_known_sigma(10.0, 3.0, 5000, 0.95)
    t_lo, t_hi = mean_interval_unknown_sigma(10.0, 3.0, 5000, 0.95)
    assert (t_hi - t_lo) == pytest.approx(z_hi - z_lo, rel=1e-3)


def test_t_interval_uses_n_minus_one_degrees() -> None:
    """Проверка прямой: полуширина = t_{1-(1-p)/2, n-1}·s/√n — дословно формула."""
    mean, s, n, p = 0.0, 2.0, 16, 0.90
    lo, hi = mean_interval_unknown_sigma(mean, s, n, p)
    expected_half = stats.t.ppf(0.95, df=n - 1) * s / math.sqrt(n)
    assert (hi - lo) == pytest.approx(2 * expected_half)


# --------------------------------------------------------------- валидации


def test_validation_errors_are_clear() -> None:
    with pytest.raises(ValueError, match="n должен быть >= 1"):
        mean_interval_known_sigma(0.0, 1.0, 0, 0.95)
    with pytest.raises(ValueError, match="sigma должна быть > 0"):
        mean_interval_known_sigma(0.0, 0.0, 10, 0.95)
    with pytest.raises(ValueError, match="s должна быть > 0"):
        mean_interval_unknown_sigma(0.0, -1.0, 10, 0.95)
    with pytest.raises(ValueError, match="уровень доверия"):
        mean_interval_known_sigma(0.0, 1.0, 10, 1.0)
    with pytest.raises(ValueError, match="уровень доверия"):
        z_quantile(0.0)
