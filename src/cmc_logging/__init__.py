"""
cmc_logging

New logger configured via the yaml file logging_config.yaml in this package

Idea:
    - info replaces all prints (in parallel modules like pylmps only on master)
    - error goes to stderr (all ranks)
    - debug goes to a file per rank

Basis concept from:
https://github.com/mCodingLLC/VideosSampleCode/tree/master/videos/135_modern_logging

RS 2026
"""

import logging
import logging.config
from pathlib import Path
import ruamel.yaml as ryaml


class InfoOnlyFilter(logging.Filter):
    """Pass INFO only -- WARNING and above go to stderr instead."""

    def filter(self, record):
        return record.levelno == logging.INFO


class DebugOnlyFilter(logging.Filter):
    """Pass DEBUG only -- INFO and above go to stdout/stderr."""

    def filter(self, record):
        return record.levelno == logging.DEBUG


class LazyFileHandler(logging.Handler):
    """Creates the log file only when the first DEBUG record is emitted."""

    def __init__(self, filename, level=logging.DEBUG, mode="a", encoding="utf-8"):
        super().__init__(level)
        self.filename = filename
        self.mode = mode
        self.encoding = encoding
        self._handler = None
        self.addFilter(DebugOnlyFilter())

    def _get_handler(self):
        if self._handler is None:
            self._handler = logging.FileHandler(self.filename, self.mode, self.encoding)
            self._handler.setFormatter(self.formatter)
        return self._handler

    def emit(self, record):
        self._get_handler().emit(record)

    def close(self):
        if self._handler is not None:
            self._handler.close()
        super().close()


def _setup():
    config_path = Path(__file__).parent / "logging_config.yaml"
    if config_path.exists():
        with open(config_path) as f:
            yaml = ryaml.YAML(typ="safe")
            logging.config.dictConfig(yaml.load(f))
        # Add mpi_rank to log records, defaulting to 0 if not set by pylmps
        old_factory = logging.getLogRecordFactory()

        def record_factory(*args, **kwargs):
            record = old_factory(*args, **kwargs)
            record.mpi_rank = 0
            return record

        logging.setLogRecordFactory(record_factory)
    else:
        print("WARNING: logging_config.yaml not found, using basicConfig")
        logging.basicConfig(level=logging.INFO, format="%(levelname)-8s | %(name)s | %(message)s")


_setup()  # runs once on first import
