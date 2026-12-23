"""Общая настройка тестов: корень репозитория в sys.path.

Тесты конфига импортируют конвейер задания (pz1_confidence_interval.run)
как namespace-пакет — для этого корень репозитория должен быть на sys.path
(тот же паттерн, что и в ноутбуках курса).
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
