.PHONY: install lint fmt typecheck test test-cov all

install:
	uv sync

lint:
	uv run ruff check src tests

fmt:
	uv run ruff format src tests

typecheck:
	uv run mypy

test: lint typecheck
	uv run pytest -m "not slow"

test-cov:
	uv run pytest -m "not slow" --cov=skua.generate --cov=skua.qc --cov=skua.db --cov=skua.storage --cov-report=term-missing --cov-fail-under=80

all: install test
