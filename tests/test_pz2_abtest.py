"""Тесты ПЗ-2: statlib.abtest и сквозной пайплайн A/B теста.

Числа условия не хардкодятся: тесты читают configs/pz2.yaml и проверяют
СТРУКТУРУ и СВОЙСТВА решения. Авторитетная сверка — statsmodels (он и в кейсе)
и независимые формулы (закрытая форма размера выборки, Welch t на 0/1).
"""

import math
from pathlib import Path

import pytest
from pz2_ab_test.run import cross_checks, solve_task

from statlib.abtest import (
    cohen_h_proportions,
    intervals_overlap,
    proportion_confint_normal,
    required_sample_two_proportions,
    two_proportion_ztest,
)
from statlib.utils.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]

sm_api = pytest.importorskip("statsmodels.stats.api")
sm_proportion = pytest.importorskip("statsmodels.stats.proportion")


@pytest.fixture(scope="module")
def pz2_config() -> dict:
    return load_config(REPO_ROOT / "configs" / "pz2.yaml")


@pytest.fixture(scope="module")
def pz2_solution(pz2_config) -> dict:
    return solve_task(pz2_config)


# ---------- unit-тесты библиотечных функций ----------


def test_cohen_h_matches_statsmodels() -> None:
    """h для двух долей совпадает со statsmodels.proportion_effectsize точно."""
    for p1, p2 in ((0.13, 0.15), (0.5, 0.2), (0.0, 0.5), (0.3, 0.3)):
        expected = sm_proportion.proportion_effectsize(p1, p2)
        assert cohen_h_proportions(p1, p2) == pytest.approx(expected, abs=1e-12)


def test_required_sample_matches_solve_power() -> None:
    """Закрытая форма согласована с численным solve_power (brentq, rel 1e-4)."""
    for effect in (cohen_h_proportions(0.13, 0.15), cohen_h_proportions(0.1, 0.13), 0.2):
        for ratio in (1.0, 2.0):
            sm_n = sm_api.NormalIndPower().solve_power(effect, power=0.8, alpha=0.05, ratio=ratio)
            ours = required_sample_two_proportions(effect, alpha=0.05, power=0.8, ratio=ratio)
            assert ours == pytest.approx(sm_n, rel=1e-4)


def test_required_sample_grows_when_effect_shrinks() -> None:
    """Чем меньше эффект, тем больше нужна выборка; при h→0 функция не взрывается."""
    n_big = required_sample_two_proportions(cohen_h_proportions(0.13, 0.15), 0.05, 0.8)
    n_small = required_sample_two_proportions(cohen_h_proportions(0.13, 0.2), 0.05, 0.8)
    assert n_big > n_small > 0
    with pytest.raises(ValueError, match="effect_size"):
        required_sample_two_proportions(0.0, 0.05, 0.8)


def test_ztest_matches_statsmodels_and_sign_convention() -> None:
    """z-тест с объединённой дисперсией = statsmodels; знак: больше доля первой группы."""
    cases = [([95, 110], [1000, 1000]), ([55, 60], [4720, 4720]), ([3, 8], [100, 100])]
    for successes, nobs in cases:
        z_ours, p_ours = two_proportion_ztest(successes, nobs)
        z_sm, p_sm = sm_proportion.proportions_ztest(successes, nobs=nobs)
        assert z_ours == pytest.approx(float(z_sm), abs=1e-10)
        assert p_ours == pytest.approx(float(p_sm), abs=1e-12)
    z, _ = two_proportion_ztest([120, 100], [1000, 1000])
    assert z > 0  # доля первой группы выше → положительная статистика
    with pytest.raises(ValueError, match="нулевая стандартная ошибка"):
        two_proportion_ztest([0, 0], [100, 100])  # обе доли 0 — тест не определён


def test_ztest_validates_inputs() -> None:
    with pytest.raises(ValueError):
        two_proportion_ztest([5], [10])
    with pytest.raises(ValueError):
        two_proportion_ztest([5, 5], [10, 0])
    with pytest.raises(ValueError):
        two_proportion_ztest([11, 5], [10, 10])


def test_confint_matches_statsmodels_normal_method() -> None:
    """Доля ДИ в нормальном приближении = proportion_confint(method='normal')."""
    for x, n in ((560, 4720), (0, 100), (100, 100)):
        ours = proportion_confint_normal(x, n, alpha=0.05)
        theirs = sm_proportion.proportion_confint(x, n, alpha=0.05, method="normal")
        assert ours[0] == pytest.approx(float(theirs[0]), abs=1e-12)
        assert ours[1] == pytest.approx(float(theirs[1]), abs=1e-12)


def test_intervals_overlap() -> None:
    assert intervals_overlap((0.0, 1.0), (0.5, 2.0))
    assert intervals_overlap((1.0, 2.0), (2.0, 3.0))  # касание — пересечение
    assert intervals_overlap((2.0, 1.0), (1.5, 3.0))  # порядок краёв не важен
    assert not intervals_overlap((0.0, 1.0), (1.1, 2.0))
    assert not intervals_overlap((2.0, 1.0), (0.0, 0.5))


# ---------- сквозной пайплайн ----------


def test_pz2_config_structure(pz2_config) -> None:
    """Структура конфига: какие бы данные ни подставили, ключи и диапазоны стабильны."""
    task, data, sampling, cleaning = (
        pz2_config["task"],
        pz2_config["data"],
        pz2_config["sampling"],
        pz2_config["cleaning"],
    )
    assert 0.0 < float(task["baseline_cr"]) < float(task["target_cr"]) < 1.0
    assert 0.0 < float(task["alpha"]) < 0.5
    assert 0.0 < float(task["power"]) < 1.0
    assert 0.0 < float(task["ci_level"]) < 1.0
    assert 0.0 < float(task["decision_alpha"]) < 1.0
    assert int(task["digits"]) >= 1
    assert int(sampling["random_state"]) >= 0
    assert cleaning["dedup_mode"] in ("remove_all", "keep_first")
    for key in ("user_id", "group", "landing_page", "converted"):
        assert isinstance(data[key], str) and data[key]


def test_pipeline_answers_are_consistent(pz2_solution) -> None:
    """Свойства ответов: целые размеры, ДИ содержат оценки конверсий, решение согласовано."""
    s = pz2_solution
    assert s["required_n"] == math.ceil(s["required_n_float"])
    assert s["sanity"]["size_control"] == s["required_n"]
    assert s["sanity"]["size_treatment"] == s["required_n"]
    assert s["sanity"]["nulls"] == s["sanity"]["duplicate_sessions"] == 0
    assert s["sanity"]["mismatches"] == 0
    for cr, ci in ((s["cr_control"], s["ci_control"]), (s["cr_treatment"], s["ci_treatment"])):
        assert ci[0] <= cr <= ci[1]
    assert 0.0 < s["p_value"] < 1.0
    assert s["p_value_str"] == f"{s['p_value']:.{3}f}"
    assert s["decision"] == ("Отвергаем" if s["p_value"] < s["alpha_decision"] else "Принимаем")


def test_pipeline_is_deterministic(pz2_config) -> None:
    """Фиксированный seed сэмплирования: повторный прогон даёт те же ответы."""
    s1 = solve_task(pz2_config)
    s2 = solve_task(pz2_config)
    for key in ("required_n", "p_value_str", "z_stat", "ci_overlap", "decision"):
        assert s1[key] == s2[key]


def test_cross_checks_all_agree(pz2_config, pz2_solution) -> None:
    """Все четыре независимые сверки сошлись — как в ПЗ-1."""
    checks = cross_checks(pz2_config, pz2_solution)
    assert checks["statsmodels_agree"]
    assert checks["power_closed_agree"]
    assert checks["welch_close"]
    assert checks["qualitative_stable"]
    assert checks["ci_diff_statsmodels"] < 1e-12


def test_raw_data_matches_case_narrative(pz2_solution) -> None:
    """Сырые данные соответствуют повествованию кейса (задания 1-2 LMS)."""
    raw = pz2_solution["cleaned"]["raw"]
    assert raw["rows"] > raw["users"]  # есть повторные пользователи
    assert raw["mismatch_treatment_old"] > 0  # подглядывания есть
    assert raw["mismatch_control_new"] > 0
    cleaned = pz2_solution["cleaned"]
    assert cleaned["df_clean"]["user_id"].nunique() == len(cleaned["df_clean"])


def test_pipeline_scales_with_effect(pz2_config) -> None:
    """Сближение конверсий к baseline (эффект меньше) увеличивает размер группы."""
    import copy

    cfg = copy.deepcopy(pz2_config)
    cfg["task"]["target_cr"] = float(cfg["task"]["target_cr"]) - 0.005  # эффект 0.015 < 0.02
    n_bigger = solve_task(cfg)["required_n"]
    n_base = pz2_solution_required(pz2_config)
    assert n_bigger > n_base


def pz2_solution_required(cfg: dict) -> int:
    """Размер группы для базового конфига (без повторного чтения CSV дважды)."""
    return solve_task(cfg)["required_n"]
