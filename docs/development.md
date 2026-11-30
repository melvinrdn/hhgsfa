# Development

```bash
git clone https://github.com/melvinrdn/hhgsfa
cd hhgsfa
uv sync --group dev --extra numba
uv run pytest
uvx ruff check . && uvx ruff format .
uv run --group docs sphinx-build -W docs docs/_build/html
```
