"""Тесты конфига ПЗ-1 и сквозного прогона решения.

Числа условия здесь не хардкодятся: тесты читают configs/pz1.yaml и
проверяют СТРУКТУРУ (ключи, типы, диапазоны) и СВОЙСТВА решения
(симметрия интервала, попадание μ, формат ответа, воспроизведение
контрольного примера кейса, Монте-Карло покрытие с фиксированным seed).
"""

from pathlib import Path

import numpy as np
import pytest
from pz1_confidence_interval.run import cross_checks, solve_task

from statlib.confidence import mean_interval_known_sigma
from statlib.utils.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def _pz1_config() -> dict:
    return load_config(REPO_ROOT / "configs" / "pz1.yaml")


def test_pz1_config_structure() -> None:
    """Структура конфига: какие бы данные ни подставили, ключи и диапазоны стабильны."""
    cfg = _pz1_config()

    task = cfg["task"]
    assert float(task["mu"]) == float(task["mu"])  # число, не строка/None
    assert float(task["sigma2"]) > 0, "task.sigma2: число условия должно быть > 0"
    assert float(task["sigma"]) > 0, "task.sigma: σ для формулы должна быть > 0"
    assert int(task["n"]) >= 1, "task.n: размер выборки должен быть >= 1"
    assert 0.0 < float(task["p"]) < 1.0, "task.p: уровень доверия в (0; 1)"
    assert int(task["digits"]) >= 1

    te = cfg["template_example"]
    assert set(te) >= {"mu", "sigma", "n", "p", "expected"}
    assert "," in str(te["expected"]), "expected: формат 'нижнее,верхнее'"

    mc = cfg["monte_carlo"]
    assert int(mc["replications"]) >= 1000
    assert int(mc["seed"]) >= 0

    assert isinstance(cfg["demo_sample"], list) and len(cfg["demo_sample"]) >= 2


def test_solution_properties() -> None:
    """Сквозной прогон: σ берётся из конфига (конвенция курса); интервал
    симметричен, содержит μ и округляется до digits."""
    cfg = _pz1_config()
    solution = solve_task(cfg)

    assert solution["sigma"] == pytest.approx(float(cfg["task"]["sigma"]))
    assert solution["lower"] < solution["mu"] < solution["upper"]
    half = (solution["upper"] - solution["lower"]) / 2
    assert solution["mu"] - solution["lower"] == pytest.approx(half)
    assert solution["upper"] - solution["mu"] == pytest.approx(half)

    # независимый пересчёт границ той же формулой из statlib
    lo, hi = mean_interval_known_sigma(
        solution["mu"], solution["sigma"], solution["n"], solution["p"]
    )
    assert solution["lower"] == pytest.approx(lo)
    assert solution["upper"] == pytest.approx(hi)

    # ответ-строка: два числа с фиксированным числом знаков, через запятую
    digits = solution["digits"]
    parts = solution["answer"].split(",")
    assert len(parts) == 2
    for part in parts:
        assert part == f"{float(part):.{digits}f}"


def test_template_example_reproduces_case_output() -> None:
    """Контрольный пример кейса: наша формула воспроизводит вывод исполненной ячейки."""
    cfg = _pz1_config()
    solution = solve_task(cfg)
    checks = cross_checks(cfg, solution)
    assert checks["template_agree"], (
        f"контрольный пример кейса не воспроизведён: {checks['template_answer']} "
        f"!= {checks['template_expected']}"
    )
    assert solution["answer"] != checks["template_expected"]  # задача ≠ пример


def test_monte_carlo_coverage_is_deterministic_and_correct() -> None:
    """Монте-Карло с фиксированным seed: покрытие ≈ p и детерминировано."""
    cfg = _pz1_config()
    solution = solve_task(cfg)
    checks_1 = cross_checks(cfg, solution)
    checks_2 = cross_checks(cfg, solution)
    assert checks_1["coverage"] == checks_2["coverage"]  # детерминированность
    assert abs(checks_1["coverage"] - checks_1["coverage_expected"]) < 0.01


def test_interval_scales_with_sigma() -> None:
    """Если в конфиге удвоить σ (конвенция курса), полуширина вырастет вдвое."""
    cfg = _pz1_config()
    solution = solve_task(cfg)
    half_original = (solution["upper"] - solution["lower"]) / 2

    cfg_scaled = {
        "task": {**cfg["task"], "sigma": float(cfg["task"]["sigma"]) * 2},
        "template_example": cfg["template_example"],
        "monte_carlo": {"replications": 1000, "seed": 1},
        "demo_sample": cfg["demo_sample"],
    }
    solution_scaled = solve_task(cfg_scaled)
    half_scaled = (solution_scaled["upper"] - solution_scaled["lower"]) / 2
    assert half_scaled == pytest.approx(2 * half_original)  # σ выросла вдвое


def test_demo_sample_characteristics_match_case_cells() -> None:
    """Характеристики демо-выборки считаются; значения воспроизводят кейс
    (среднее 103.225 и мода 111 зафиксированы в исполненных ячейках кейса —
    сверка с ними в ноутбуке; здесь проверяем согласованность нашей функции)."""
    from statlib.characteristics import sample_characteristics

    cfg = _pz1_config()
    char = sample_characteristics(cfg["demo_sample"])
    data = np.asarray(cfg["demo_sample"], dtype=float)
    assert char["mean"] == pytest.approx(float(data.mean()))
    assert char["mode_count"] <= len(data)
    assert char["range"] == pytest.approx(float(data.max() - data.min()))
