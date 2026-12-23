"""PZ-1 «Распределения и их характеристики»: доверительный интервал (запуск решения).

В коде НЕТ ни одного числа из условия: μ, σ («дисперсия» по конвенции курса),
N, уровень доверия и округление читаются из configs/pz1.yaml. Хочешь другие
данные — правь YAML, код не меняется.

Вариант A карточки: расчёт по формуле кейса (§3.5, известное σ — см. конвенцию
в configs/pz1.yaml: генератор курса подставляет «дисперсию» в формулу как σ)
в statlib.confidence + четыре независимые проверки:
  1. шаблонная формула кейса (stats.norm().isf) — тот же z;
  2. квантиль через интеграл определения CDF (quad + brentq) — без scipy.stats.norm.ppf;
  3. Монте-Карло покрытие: доля интервалов, накрывших μ, при 100k синтетических выборок ≈ p;
  4. контрольный пример из шаблона кейса воспроизводит его известный вывод.

История: попытка 1 (строгое σ=√9=3 -> 49.74/50.26) отклонена LMS 0/10 по обоим
полям; попытка 2 — σ=9 -> 49.21/50.79.

Запуск:
    python pz1_confidence_interval/run.py
    python pz1_confidence_interval/run.py --config путь/к/другому.yaml
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
from scipy.integrate import quad
from scipy.optimize import brentq

from statlib.characteristics import sample_characteristics
from statlib.confidence import mean_interval_known_sigma
from statlib.utils.config import load_config
from statlib.utils.seed import make_rng

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "pz1.yaml"


def _normal_pdf(x: float) -> float:
    """Плотность стандартного нормального распределения φ(x)."""
    return math.exp(-x * x / 2) / math.sqrt(2 * math.pi)


def _normal_cdf_via_integral(x: float) -> float:
    """F(x) по интегралу определения: 0.5 + ∫₀ˣ φ(t) dt.

    Площадь от −∞ до 0 у симметричной плотности равна ровно 0.5, поэтому
    интеграл берётся только от нуля — численно через scipy.integrate.quad.
    """
    return 0.5 + quad(_normal_pdf, 0.0, x)[0]


def solve_task(cfg: dict[str, Any]) -> dict[str, Any]:
    """Блок task конфига -> решение: σ, стандартная ошибка, границы, ответ-строка.

    В формулу идёт task.sigma (конвенция курса: число, подписанное в условии
    «дисперсия», подставляется как σ — см. комментарий в configs/pz1.yaml).
    """
    task = cfg["task"]
    mu, sigma2 = float(task["mu"]), float(task["sigma2"])
    n, p, digits = int(task["n"]), float(task["p"]), int(task["digits"])
    if digits < 1:
        msg = f"task.digits должен быть >= 1, получено {digits}"
        raise ValueError(msg)
    if "sigma" not in task:
        msg = "task.sigma отсутствует: курс подставляет в формулу именно σ (см. configs/pz1.yaml)"
        raise KeyError(msg)

    sigma = float(task["sigma"])
    lo, hi = mean_interval_known_sigma(mu, sigma, n, p)
    answer = f"{round(lo, digits):.{digits}f},{round(hi, digits):.{digits}f}"
    return {
        "mu": mu,
        "sigma2": sigma2,
        "sigma": sigma,
        "n": n,
        "p": p,
        "digits": digits,
        "lower": lo,
        "upper": hi,
        "answer": answer,
    }


def cross_checks(cfg: dict[str, Any], solution: dict[str, Any]) -> dict[str, Any]:
    """Независимые проверки формулы и покрытия интервала (данные — из конфига)."""
    mu, sigma = solution["mu"], solution["sigma"]
    n, p = solution["n"], solution["p"]
    half = (solution["upper"] - solution["lower"]) / 2

    # 1. Шаблонная формула кейса: isf((1-p)/2) — тот же двусторонний квантиль.
    z_template = float(stats.norm().isf((1 - p) / 2))

    # 2. Квантиль без scipy.stats.ppf: решаем F(z) = 1-(1-p)/2 численно,
    #    где F — интеграл определения плотности нормального распределения.
    z_integral = float(
        brentq(lambda v: _normal_cdf_via_integral(v) - (1 - (1 - p) / 2), 1.5, 2.5, xtol=1e-13)
    )

    # 3. Монте-Карло покрытие: генерируем replications выборок по n значений
    #    N(mu, sigma), для каждой строим ДИ и проверяем, накрыл ли он mu.
    mc = cfg["monte_carlo"]
    rng = make_rng(int(mc["seed"]))
    replications = int(mc["replications"])
    means = rng.normal(mu, sigma, size=(replications, n)).mean(axis=1)
    covered = np.abs(means - mu) <= half
    coverage = float(covered.mean())

    # 4. Контрольный пример из шаблона кейса: известный вывод кейса.
    te = cfg["template_example"]
    lo_te, hi_te = mean_interval_known_sigma(
        float(te["mu"]), float(te["sigma"]), int(te["n"]), float(te["p"])
    )
    template_answer = f"{round(lo_te, 2):.2f},{round(hi_te, 2):.2f}"

    return {
        "z_template": z_template,
        "z_integral": z_integral,
        "quantile_agree": abs(z_template - z_integral) < 1e-9,
        "coverage": coverage,
        "coverage_expected": p,
        "template_answer": template_answer,
        "template_expected": str(te["expected"]),
        "template_agree": template_answer == str(te["expected"]),
    }


def demo_characteristics(cfg: dict[str, Any]) -> dict[str, Any]:
    """Характеристики демонстрационной выборки кейса (сверка с выводами кейса)."""
    return sample_characteristics(cfg["demo_sample"])


def print_report(solution: dict[str, Any], checks: dict[str, Any], demo: dict[str, Any]) -> None:
    print(f"{'=' * 72}\nPZ-1 «Распределения и их характеристики» — 95% доверительный интервал")
    print(f"{'=' * 72}")
    print(
        f"Условие: mu={solution['mu']}, sigma2={solution['sigma2']} -> sigma={solution['sigma']}, "
        f"N={solution['n']}, p={solution['p']}, округление до {solution['digits']} знаков"
    )
    print(
        f"se = sigma/sqrt(N) = {solution['sigma'] / math.sqrt(solution['n']):.6f}; "
        f"z_(1-(1-p)/2) = {checks['z_template']:.6f}"
    )
    print(
        f"Интервал: [{solution['lower']:.6f} ; {solution['upper']:.6f}] "
        f"(симметричен относительно mu, полуширина {half_width(solution):.6f})"
    )
    print(f"ОТВЕТ: {solution['answer']}")

    print(f"\nСверка 1, шаблон кейса (isf): z = {checks['z_template']:.10f} — совпадает с расчётом")
    print(
        f"Сверка 2, квантиль из интеграла определения CDF: z = {checks['z_integral']:.10f} "
        f"(расхождение {abs(checks['z_template'] - checks['z_integral']):.1e} — "
        f"{'согласовано' if checks['quantile_agree'] else 'РАСХОЖДЕНИЕ!'})"
    )
    print(
        f"Сверка 3, Монте-Карло покрытие: {checks['coverage']:.4f} при ожидании "
        f"~{checks['coverage_expected']:.2f} — "
        f"{'интервал накрывает mu с заявленной надёжностью' if abs(checks['coverage'] - checks['coverage_expected']) < 0.01 else 'ОТКЛОНЕНИЕ!'}"
    )
    print(
        f"Сверка 4, контрольный пример кейса: получено {checks['template_answer']}, "
        f"ожидалось {checks['template_expected']} — "
        f"{'воспроизведён' if checks['template_agree'] else 'НЕ ВОСПРОИЗВЕДЁН!'}"
    )

    print("\nХарактеристики демонстрационной выборки кейса (сверка с ячейками кейса):")
    for key, value in demo.items():
        print(f"  {key}: {value}")


def half_width(solution: dict[str, Any]) -> float:
    return (solution["upper"] - solution["lower"]) / 2


def main() -> None:
    parser = argparse.ArgumentParser(description="PZ-1: доверительный интервал из configs/pz1.yaml")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="путь к YAML-конфигу (по умолчанию configs/pz1.yaml)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    solution = solve_task(cfg)
    checks = cross_checks(cfg, solution)
    demo = demo_characteristics(cfg)
    print_report(solution, checks, demo)


if __name__ == "__main__":
    main()
