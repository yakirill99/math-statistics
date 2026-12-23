"""Тесты выборочных характеристик statlib.characteristics.

Ручной расчёт на маленькой выборке [1, 2, 2, 3, 10]:
  mean = 3.6; median = 2; mode = 2 (частота 2); range = 10 − 1 = 9;
  исправленное std = sqrt(53.2/4) ≈ 3.646917; Q1 = 2, Q3 = 3, IQR = 1
  (линейная интерполяция numpy: h = (n−1)·p попадает в целые индексы).
"""

import math

import pytest

from statlib.characteristics import sample_characteristics

SAMPLE = [1, 2, 2, 3, 10]


def test_mean_and_median() -> None:
    char = sample_characteristics(SAMPLE)
    assert char["mean"] == pytest.approx(18 / 5)
    assert char["median"] == pytest.approx(2.0)


def test_mode_and_its_count() -> None:
    char = sample_characteristics(SAMPLE)
    assert char["mode"] == pytest.approx(2.0)
    assert char["mode_count"] == 2


def test_range_std_and_iqr() -> None:
    char = sample_characteristics(SAMPLE)
    assert char["range"] == pytest.approx(9.0)
    deviations = [v - 3.6 for v in SAMPLE]
    expected_std = math.sqrt(sum(d * d for d in deviations) / (len(SAMPLE) - 1))
    assert char["std"] == pytest.approx(expected_std)
    assert char["iqr"] == pytest.approx(1.0)


def test_even_length_median_interpolates() -> None:
    """Медиана чётной выборки — среднее двух центральных значений."""
    char = sample_characteristics([1.0, 2.0, 3.0, 4.0])
    assert char["median"] == pytest.approx(2.5)


def test_single_value_sample() -> None:
    """Вырожденная выборка из одного элемента: std по ddof=1 не определена?"""
    # ddof=1 при n=1 даёт деление на ноль в numpy -> NaN. Библиотека честно
    # возвращает результат с NaN в std — такое поведение фиксируем тестом.
    char = sample_characteristics([5.0])
    assert char["mean"] == pytest.approx(5.0)
    assert math.isnan(char["std"])


def test_empty_sample_raises() -> None:
    with pytest.raises(ValueError, match="выборка пуста"):
        sample_characteristics([])


def test_nonfinite_values_raise() -> None:
    with pytest.raises(ValueError, match="нечисловые"):
        sample_characteristics([1.0, float("nan"), 3.0])
