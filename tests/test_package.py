"""Проверка сборки пакета: statlib импортируется и публикует версию."""

import statlib


def test_import_and_version() -> None:
    assert statlib.__version__ == "0.1.0"
