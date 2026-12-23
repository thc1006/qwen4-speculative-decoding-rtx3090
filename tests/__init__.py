"""The test package. A serial `python3 -m unittest discover -s tests -t .` calls load_tests here: it finds
the modules as discover would and hands them to tests/gate_suite.py, which records results, checks the
environment at module boundaries and varies the order only when its variables ask for it."""
import os


def load_tests(loader, standard_tests, pattern):
    from tests import gate_suite
    here = os.path.dirname(os.path.abspath(__file__))
    found = loader.discover(start_dir=here, pattern=pattern or "test*.py",
                            top_level_dir=os.path.dirname(here))
    standard_tests.addTests(gate_suite.wrap(found))
    return standard_tests
