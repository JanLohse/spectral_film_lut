"""Configure rotating application logs for normal and development runs.

Normal mode writes INFO-and-higher records to a file only. Setting
``APP_ENV=development`` enables DEBUG-and-higher records in both the file and
the terminal for this application. Third-party loggers remain at INFO unless
they set their own levels.
"""

import logging
import logging.handlers
import os
import sys
from pathlib import Path

LOG_DIRECTORY_NAME = ".spectral_film_lut"
LOG_FILE_NAME = "application.log"


def setup_logging() -> None:
    """Configure application and root loggers according to ``APP_ENV``.

    The rotating log file is written to
    ``~/.spectral_film_lut/logs/application.log``. It is limited to 5 MB and
    keeps five backups. Existing root handlers are cleared before the new
    handlers are installed.

    In development mode, application DEBUG records go to the log file and
    stdout. Root and third-party loggers remain at INFO to avoid verbose
    dependency debug output. In normal mode, application and root loggers are
    both limited to INFO-and-higher records, and there is no terminal handler.

    Raises:
        OSError: If the log directory or file cannot be created or opened.

    """
    development = os.getenv("APP_ENV", "production") == "development"

    log_dir = Path.home() / LOG_DIRECTORY_NAME / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    # Prevent duplicate handlers
    root_logger.handlers.clear()

    # File handler
    file_handler = logging.handlers.RotatingFileHandler(
        log_dir / LOG_FILE_NAME,
        maxBytes=5 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )

    file_handler.setLevel(logging.DEBUG if development else logging.INFO)
    file_handler.setFormatter(formatter)

    root_logger.addHandler(file_handler)

    # Terminal handler (development only)
    if development:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.DEBUG)
        console_handler.setFormatter(formatter)

        root_logger.addHandler(console_handler)

    app_logger = logging.getLogger("spectral_film_lut")
    app_logger.setLevel(logging.DEBUG if development else logging.INFO)
    app_logger.propagate = True

    logging.info(
        "Application logging initialized (%s)", "development" if development else "production"
    )
