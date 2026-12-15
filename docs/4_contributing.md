---
icon: lucide/hammer
tags:
  - Development
  - Guide
---

# Contributing

## Developing with VS Code

The repository includes VS Code workspace settings, tasks, and launch configurations to simplify the development workflow.

### Set up the workspace

1. Install [Python 3.11 or newer](https://www.python.org/) and [uv](https://docs.astral.sh/uv/).
2. Open the repository root folder in VS Code.
3. Install the recommended extensions when prompted: Python, Python Debugger, Ruff, and ty.
4. Open the Command Palette, select **Tasks: Run Task**, and run **Setup project**.

   This runs `uv sync` to create or update the project environment and install all dependencies, then installs the pre-commit hooks. The workspace is configured to use the project's `.venv` environment.

If VS Code does not select the environment automatically, use **Python: Select Interpreter** and choose the interpreter inside `.venv`.

### Run and debug the application

Press **F5** and select **Run Spectral Film LUT** to start the application with the debugger attached. Application output is displayed in the integrated terminal.

Use **Ctrl+F5** to run the application without debugging.

By default, the application uses production logging settings: INFO-and-higher records are written to a rotating log file, without terminal output.

To enable development logging, set the `APP_ENV` environment variable to `development`. This enables DEBUG-level logging to both the log file and the integrated terminal.

The VS Code launch configuration sets this variable automatically when using F5 or Ctrl+F5.

To enable development logging when launching the application manually:

```bash
APP_ENV=development uv run python -m spectral_film_lut
```

Log files are stored in `~/.spectral_film_lut/logs/`.

### Code formatting and linting

Python files are automatically formatted with Ruff when saved. The editor also displays a 100-character line-length guide.

Ruff provides linting, formatting, and import sorting. Its configuration is defined in `pyproject.toml`.

### Run tests and checks

Use **Tasks: Run Task** to run any of the configured tasks:

- **Run tests** runs the full test suite with `uv run pytest`.
- **Run Ruff** checks the project with `uv run ruff check .`.
- **Run ty** type-checks the project with `uv run ty check`.
- **Serve documentation** generates API reference pages with `uv run docs/ref-gen.py`,
  then runs `uv run zensical serve` to preview the docs locally.

Tests can also be run from VS Code's Testing view. Python test discovery is configured to use pytest and the `tests` directory.

### Pre-commit hooks

Pre-commit hooks are installed as part of the workspace setup and run automatically before each commit.

They check code formatting and linting, run static type checking with ty, and execute the component tests.

To run the hooks manually:

```bash
uv run pre-commit run --all-files
```
