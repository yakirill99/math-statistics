# math-statistics

Учебный репозиторий курса по **теории вероятностей и математической статистике**.

Работа ведётся по DevOps-методологии: каждое практическое занятие — отдельная ветка, pull request,
автоматические проверки (CI) и тег с версией. Правила — в [docs/methodology.md](docs/methodology.md).

[![CI](https://github.com/yakirill99/math-statistics/actions/workflows/ci.yml/badge.svg)](https://github.com/yakirill99/math-statistics/actions/workflows/ci.yml)

## Структура

| Путь | Назначение |
|---|---|
| `src/statlib/` | Общая библиотека: `confidence/` — доверительные интервалы, `characteristics/` — выборочные характеристики, `utils/` — утилиты |
| `pzXX_*/` | Папки практических занятий: карточка задания, ноутбуки, отчёт |
| `configs/` | Числа условий и гиперпараметры (YAML) — единственный источник данных |
| `experiments/` | Журнал прогонов: параметры, метрики, заметки |
| `docs/` | Методология работы и шаблоны документов |

## Быстрый старт

```bash
git clone https://github.com/yakirill99/math-statistics.git
cd math-statistics

python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e ".[dev]"
pre-commit install
```

Проверка окружения (те же проверки, что и в CI):

```bash
make lint   # ruff + black
make test   # pytest с покрытием
```

Ноутбуки запускаются через `jupyter lab` из активированного окружения.
Перед коммитом вывод ячеек автоматически вычищается хуком `nbstripout`.

## Статус занятий

| № | Задание | Статус | PR | Тег |
|---|---|---|---|---|
| pz1 | [Доверительный интервал («Распределения и их характеристики»)](pz1_confidence_interval/README.md) | ✅ принято (вариант A; попытка 1 отклонена, попытка 2: 49.21/50.79) | [#1](https://github.com/yakirill99/math-statistics/pull/1), [#2](https://github.com/yakirill99/math-statistics/pull/2) | v0.1.1 |
| pz2 | [Сравнительная аналитика (A/B тест)](pz2_ab_test/README.md) | 🚧 решение готово — ответы: 4720 / 1965 / 0.875 / Да / Принимаем | #4 | v0.2.0 |

Статусы: ⏳ не начато → 🚧 в работе → 🔍 на ревью → ✅ принято (тег vX.Y.0).
