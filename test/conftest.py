import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def pytest_configure(config):
    """Scensim issue 237: a test of how fast code runs in seconds is marked `perf`; `just test`
    leaves it out (-m "not perf") and `just perf` runs it, on an idle host."""
    config.addinivalue_line("markers", "perf: a wall-clock speed check; `just perf` runs it, on an "
                                       "idle host (scensim issue 237)")
