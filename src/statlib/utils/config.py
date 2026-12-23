"""Загрузка YAML-конфигураций: числа условий занятий живут вне кода."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Прочитать YAML-файл в словарь.

    Используется safe_load: файл конфига — данные, а не исполняемый код.
    Ожидается словарь верхнего уровня; всё остальное — ошибка конфига.
    """
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        msg = f"Ожидался YAML-словарь, получено {type(cfg).__name__} ({path})"
        raise ValueError(msg)
    return cfg
