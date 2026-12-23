.PHONY: setup hooks lint format test clean

setup:            ## создать .venv и установить всё нужное
	python3 -m venv .venv
	.venv/bin/pip install -U pip
	.venv/bin/pip install -e ".[dev]"
	$(MAKE) hooks

hooks:            ## включить pre-commit хуки
	.venv/bin/pre-commit install

lint:             ## те же проверки, что в CI
	.venv/bin/ruff check .
	.venv/bin/black --check .

format:           ## автоисправление стиля
	.venv/bin/ruff check --fix .
	.venv/bin/black .

test:             ## тесты с покрытием
	.venv/bin/pytest -v --cov=statlib --cov-report=term-missing

clean:            ## удалить кэши
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov
