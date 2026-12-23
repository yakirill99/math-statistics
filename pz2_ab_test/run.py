"""PZ-2 «Сравнительная аналитика»: анализ A/B теста (запуск решения).

В коде НЕТ ни одного числа из условия: базовая и целевая конверсии, alpha,
мощность, уровень ДИ, порог решения, seed сэмплирования и путь к данным
читаются из configs/pz2.yaml. Хочешь другие данные — правь YAML, код не меняется.

Вариант A карточки: воспроизведение пайплайна кейса («Сравнительная_аналитика.ipynb»)
в нашей библиотеке statlib.abtest + четыре независимые сверки:
  1. собственные формулы vs statsmodels (effectsize, solve_power, ztest, confint);
  2. закрытая формула размера выборки vs численный solve_power;
  3. Welch t-тест на бинарных 0/1 vs z-тест долей (нормальное приближение работает);
  4. устойчивость качественных выводов к альтернативной чистке дублей
     (drop_duplicates вместо удаления всех сеансов).

Ответы для LMS (5 заданий):
  1. required_n на группу (ceil от solve_power);
  2. сеансы целевой группы со старым дизайном (crosstab сырых данных);
  3. p-value z-теста на финальной выборке (округление как печатает кейс);
  4. пересекаются ли доверительные интервалы сегментов (Да/Нет);
  5. отвергаем или принимаем нулевую гипотезу (p vs decision_alpha).

Запуск:
    python pz2_ab_test/run.py
    python pz2_ab_test/run.py --config путь/к/другому.yaml
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import pandas as pd
from scipy import stats

from statlib.utils.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]

_ANSWER_LABELS = {
    "required_n": "Задание 1 (размер каждой группы)",
    "mismatch_treatment_old": "Задание 2 (целевая × старый дизайн)",
    "p_value": "Задание 3 (p-value)",
    "ci_overlap": "Задание 4 (ДИ пересекаются)",
    "decision": "Задание 5 (решение по H0)",
}


def _load_dataframe(cfg: dict[str, Any]) -> pd.DataFrame:
    """Датасет кейса по пути из конфига (относительному корню репозитория)."""
    path = Path(cfg["data"]["path"])
    if not path.is_absolute():
        path = REPO_ROOT / path
    return pd.read_csv(path)


def _is_mismatch(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.Series:
    """Строка-«подглядывание»: группа не согласована со страницей, которую видели."""
    d = cfg["data"]
    treatment_new = (df[d["group"]] == d["treatment_label"]) & (
        df[d["landing_page"]] == d["new_page"]
    )
    control_old = (df[d["group"]] == d["control_label"]) & (df[d["landing_page"]] == d["old_page"])
    return ~(treatment_new | control_old)


def _clean(df: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    """Чистка кейса по порядку заданий: подглядывания → повторные пользователи.

    «Удалить их из данных» (MD 30 кейса) = убрать ВСЕ записи повторных
    пользователей; dedup_mode=keep_first — альтернатива для сверки устойчивости.
    """
    d = cfg["data"]
    mismatches = _is_mismatch(df, cfg)
    raw = {
        "rows": int(len(df)),
        "users": int(df[d["user_id"]].nunique()),
        "mismatch_treatment_old": int(
            (
                (df[d["group"]] == d["treatment_label"]) & (df[d["landing_page"]] == d["old_page"])
            ).sum()
        ),
        "mismatch_control_new": int(
            (
                (df[d["group"]] == d["control_label"]) & (df[d["landing_page"]] == d["new_page"])
            ).sum()
        ),
    }
    df_no_mm = df[~mismatches].copy()

    session_counts = df_no_mm[d["user_id"]].value_counts()
    multi = session_counts[session_counts > 1]
    if cfg["cleaning"]["dedup_mode"] == "remove_all":
        df_clean = df_no_mm[~df_no_mm[d["user_id"]].isin(multi.index)]
    elif cfg["cleaning"]["dedup_mode"] == "keep_first":
        df_clean = df_no_mm.drop_duplicates(subset=d["user_id"], keep="first")
    else:
        msg = (
            f"cleaning.dedup_mode: remove_all|keep_first, получено {cfg['cleaning']['dedup_mode']}"
        )
        raise ValueError(msg)

    return {
        "raw": raw,
        "multi_users": int(len(multi)),
        "multi_rows": int(multi.sum()),
        "df_clean": df_clean.reset_index(drop=True),
        "df_no_mismatch": df_no_mm.reset_index(drop=True),
    }


def solve_task(cfg: dict[str, Any]) -> dict[str, Any]:
    """Конфиг кейса → пайплайн A/B теста: чистка, размер выборки, сегменты, z-тест, решение."""
    task = cfg["task"]
    d = cfg["data"]
    for key in ("baseline_cr", "target_cr"):
        if not 0.0 < float(task[key]) < 1.0:
            msg = f"task.{key} должен быть в (0; 1), получено {task[key]}"
            raise ValueError(msg)
    if not 0.0 < float(task["alpha"]) < 0.5 or not 0.0 < float(task["power"]) < 1.0:
        msg = "task.alpha должен быть в (0; 0.5), task.power — в (0; 1)"
        raise ValueError(msg)
    if int(task["digits"]) < 1:
        msg = f"task.digits должен быть >= 1, получено {task['digits']}"
        raise ValueError(msg)

    df = _load_dataframe(cfg)
    cleaned = _clean(df, cfg)
    df_clean = cleaned["df_clean"]

    # 1. Размер выборки: effect size → solve_power → ceil (sample(n=...) требует int).
    from statlib.abtest import (
        cohen_h_proportions,
        intervals_overlap,
        proportion_confint_normal,
        required_sample_two_proportions,
        two_proportion_ztest,
    )

    effect = cohen_h_proportions(float(task["baseline_cr"]), float(task["target_cr"]))
    required_n_float = required_sample_two_proportions(
        effect, float(task["alpha"]), float(task["power"]), ratio=1.0
    )
    required_n = math.ceil(required_n_float)

    # 2. Выборка кейса: по required_n из каждой группы, seed из конфига.
    control_sample = df_clean[df_clean[d["group"]] == d["control_label"]].sample(
        n=required_n, random_state=int(cfg["sampling"]["random_state"])
    )
    treatment_sample = df_clean[df_clean[d["group"]] == d["treatment_label"]].sample(
        n=required_n, random_state=int(cfg["sampling"]["random_state"])
    )
    ab_test = pd.concat([control_sample, treatment_sample], axis=0)
    ab_test.reset_index(drop=True, inplace=True)
    ab_test_grouped = (  # 0/1-массивы сегментов — для сверки Welch t vs z-тест
        ab_test.groupby(d["group"])[d["converted"]].agg(list)
    )

    # Санити-проверки задания кейса (MD 34): пустых нет, дублей нет, подглядываний нет.
    sanity = {
        "nulls": int(ab_test.isna().sum().sum()),
        "duplicate_sessions": int(ab_test[d["user_id"]].duplicated().sum()),
        "duplicate_users": int(ab_test[d["user_id"]].duplicated().sum()),
        "mismatches": int(_is_mismatch(ab_test, cfg).sum()),
        "size_control": int(len(control_sample)),
        "size_treatment": int(len(treatment_sample)),
    }

    # 3. Конверсии сегментов + ДИ долей.
    control = ab_test[ab_test[d["group"]] == d["control_label"]][d["converted"]]
    treatment = ab_test[ab_test[d["group"]] == d["treatment_label"]][d["converted"]]
    x1, n1 = int(control.sum()), int(control.count())
    x2, n2 = int(treatment.sum()), int(treatment.count())
    ci1 = proportion_confint_normal(x1, n1, 1 - float(task["ci_level"]))
    ci2 = proportion_confint_normal(x2, n2, 1 - float(task["ci_level"]))

    # 4. z-тест долей и решение по H0.
    z_stat, p_value = two_proportion_ztest([x1, x2], [n1, n2])
    alpha_decision = float(task["decision_alpha"])
    reject = bool(p_value < alpha_decision)
    digits = int(task["digits"])

    return {
        "cleaned": cleaned,
        "sanity": sanity,
        "ab_test_arrays": dict(ab_test_grouped),
        "effect_size": effect,
        "required_n_float": required_n_float,
        "required_n": required_n,
        "n_control": n1,
        "n_treatment": n2,
        "successes_control": x1,
        "successes_treatment": x2,
        "cr_control": x1 / n1,
        "cr_treatment": x2 / n2,
        "ci_control": ci1,
        "ci_treatment": ci2,
        "z_stat": z_stat,
        "p_value": p_value,
        "p_value_rounded": float(f"{p_value:.{digits}f}"),
        "p_value_str": f"{p_value:.{digits}f}",
        "ci_overlap": intervals_overlap(ci1, ci2),
        "decision": "Отвергаем" if reject else "Принимаем",
        "alpha_decision": alpha_decision,
        "ci_level": float(task["ci_level"]),
    }


def cross_checks(cfg: dict[str, Any], solution: dict[str, Any]) -> dict[str, Any]:
    """Четыре независимые сверки решения (все должны сойтись)."""
    task = cfg["task"]
    d = cfg["data"]

    # 1. Формулы vs statsmodels: effectsize, ztest, confint — расхождение ~0.
    import statsmodels.stats.api as sms
    from statsmodels.stats.proportion import proportion_confint as sm_confint
    from statsmodels.stats.proportion import proportions_ztest as sm_ztest

    h_sm = sms.proportion_effectsize(float(task["baseline_cr"]), float(task["target_cr"]))
    z_sm, p_sm = sm_ztest(
        [solution["successes_control"], solution["successes_treatment"]],
        nobs=[solution["n_control"], solution["n_treatment"]],
    )
    ci_sm_1 = sm_confint(
        solution["successes_control"],
        solution["n_control"],
        alpha=1 - float(task["ci_level"]),
        method="normal",
    )
    ci_sm_2 = sm_confint(
        solution["successes_treatment"],
        solution["n_treatment"],
        alpha=1 - float(task["ci_level"]),
        method="normal",
    )

    # 2. Закрытая формула размера выборки vs численный solve_power.
    n_sm = sms.NormalIndPower().solve_power(
        solution["effect_size"], power=float(task["power"]), alpha=float(task["alpha"]), ratio=1.0
    )

    # 3. Welch t-тест на тех же 0/1-массивах ab_test: при большой выборке
    #    p-значение близко к z-тесту (нормальное приближение работает).
    t_res = stats.ttest_ind(
        solution["ab_test_arrays"][d["control_label"]],
        solution["ab_test_arrays"][d["treatment_label"]],
        equal_var=False,
    )
    t_stat, t_pvalue = float(t_res.statistic), float(t_res.pvalue)

    # 4. Устойчивость качественных выводов к альтернативной чистке дублей.
    cfg_alt = dict(cfg)
    cfg_alt["cleaning"] = {**cfg["cleaning"], "dedup_mode": "keep_first"}
    solution_alt = solve_task(cfg_alt)

    return {
        "effect_diff_statsmodels": abs(solution["effect_size"] - h_sm),
        "z_diff_statsmodels": abs(solution["z_stat"] - z_sm),
        "p_diff_statsmodels": abs(solution["p_value"] - p_sm),
        "ci_diff_statsmodels": max(
            abs(solution["ci_control"][0] - ci_sm_1[0]),
            abs(solution["ci_control"][1] - ci_sm_1[1]),
            abs(solution["ci_treatment"][0] - ci_sm_2[0]),
            abs(solution["ci_treatment"][1] - ci_sm_2[1]),
        ),
        "statsmodels_agree": abs(solution["z_stat"] - z_sm) < 1e-9
        and abs(solution["p_value"] - p_sm) < 1e-12
        and abs(solution["effect_size"] - h_sm) < 1e-9
        and abs(solution["ci_control"][0] - ci_sm_1[0]) < 1e-12,
        "required_n_statsmodels": n_sm,
        "required_n_diff": abs(solution["required_n_float"] - n_sm),
        # solve_power решает уравнение мощности численно (brentq) — сверяем относительный
        # допуск, а не машинный нуль: закрытая форма совпадает с точностью ~2e-6 отн.
        "power_closed_agree": abs(solution["required_n_float"] - n_sm) / n_sm < 1e-4,
        "welch_t_stat": float(t_stat),
        "welch_t_pvalue": float(t_pvalue),
        "welch_close": abs(solution["p_value"] - float(t_pvalue)) < 0.05,
        "alt_dedup_p": solution_alt["p_value"],
        "alt_dedup_overlap": solution_alt["ci_overlap"],
        "alt_dedup_decision": solution_alt["decision"],
        "qualitative_stable": (
            solution_alt["ci_overlap"] == solution["ci_overlap"]
            and solution_alt["decision"] == solution["decision"]
            and solution_alt["p_value"] > 0.05
            and solution["p_value"] > 0.05
        ),
    }


def print_report(solution: dict[str, Any], checks: dict[str, Any]) -> None:
    """Полный отчёт прогона + ответы для LMS в формате заданий."""
    raw = solution["cleaned"]["raw"]
    cleaned = solution["cleaned"]
    print(f"{'=' * 72}\nPZ-2 «Сравнительная аналитика» — анализ A/B теста")
    print(f"{'=' * 72}")
    print(
        "Условие: базовая и целевая конверсии, alpha, power, уровень ДИ, порог решения, "
        "seed сэмплирования и путь к данным — в configs/pz2.yaml"
    )
    print(
        f"Данные: {raw['rows']} сеансов, {raw['users']} пользователей; "
        f"подглядывания: treatment×old = {raw['mismatch_treatment_old']}, "
        f"control×new = {raw['mismatch_control_new']}"
    )
    print(
        f"Чистка: подглядывания удалены → {len(cleaned['df_no_mismatch'])} строк; "
        f"повторных пользователей {cleaned['multi_users']} ({cleaned['multi_rows']} записей) "
        f"→ {len(cleaned['df_clean'])} строк"
    )
    print(
        f"Размер эффекта h = {solution['effect_size']:.10f}; required_n (float) = "
        f"{solution['required_n_float']:.6f} → ceil = {solution['required_n']} на группу"
    )
    print(f"Санити ab_test: {solution['sanity']}")
    print(
        f"Конверсии: control {solution['cr_control']:.4f} "
        f"(ДИ [{solution['ci_control'][0]:.4f}; {solution['ci_control'][1]:.4f}]), "
        f"treatment {solution['cr_treatment']:.4f} "
        f"(ДИ [{solution['ci_treatment'][0]:.4f}; {solution['ci_treatment'][1]:.4f}])"
    )
    print(f"z-статистика = {solution['z_stat']:.6f}; p-value = {solution['p_value']:.6f}")
    print(f"ДИ пересекаются: {solution['ci_overlap']}; решение: {solution['decision']} H0")
    print(
        f"\nСверки: statsmodels сходится: {checks['statsmodels_agree']} "
        f"(Δz={checks['z_diff_statsmodels']:.1e}, Δp={checks['p_diff_statsmodels']:.1e}); "
        f"закрытая формула n: {checks['power_closed_agree']} "
        f"(Δ={checks['required_n_diff']:.1e}); Welch t близок: {checks['welch_close']} "
        f"(p_t={checks['welch_t_pvalue']:.4f}); устойчивость чистки: {checks['qualitative_stable']} "
        f"(alt p={checks['alt_dedup_p']:.4f}, {checks['alt_dedup_decision']})"
    )
    print("\nОТВЕТЫ ДЛЯ LMS:")
    answers = {
        "required_n": solution["required_n"],
        "mismatch_treatment_old": solution["cleaned"]["raw"]["mismatch_treatment_old"],
        "p_value": solution["p_value_str"],
        "ci_overlap": "Да" if solution["ci_overlap"] else "Нет",
        "decision": solution["decision"],
    }
    for key, label in _ANSWER_LABELS.items():
        print(f"  {label}: {answers[key]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ПЗ-2: анализ A/B теста из configs/pz2.yaml")
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "pz2.yaml"))
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    solution = solve_task(cfg)
    checks = cross_checks(cfg, solution)
    print_report(solution, checks)


if __name__ == "__main__":
    main()
