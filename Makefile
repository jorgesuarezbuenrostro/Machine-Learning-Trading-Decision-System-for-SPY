.PHONY: install lint test clean verify-a

install:
	git init --quiet || true
	uv sync
	uv run pre-commit install

lint:
	uv run ruff check src/ tests/ scripts/
	uv run ruff format --check src/ tests/ scripts/

test:
	uv run pytest tests/

clean:
	uv run python -c "\
import shutil, pathlib; \
[shutil.rmtree(str(p), ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]; \
[shutil.rmtree(str(p), ignore_errors=True) for p in pathlib.Path('.').rglob('.pytest_cache')]; \
[shutil.rmtree(str(p), ignore_errors=True) for p in pathlib.Path('.').rglob('.ruff_cache')]; \
[shutil.rmtree(str(p), ignore_errors=True) for p in pathlib.Path('.').rglob('.mypy_cache')]; \
"

verify-a:
	uv run python scripts/verify_phase.py --phase A
