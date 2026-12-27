"""Run the native test suite with a per-test traceback if a worker stops responding."""

import faulthandler
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TimedResult(unittest.TextTestResult):
    def startTest(self, test):
        super().startTest(test)
        faulthandler.dump_traceback_later(90, exit=True)

    def stopTest(self, test):
        faulthandler.cancel_dump_traceback_later()
        super().stopTest(test)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    faulthandler.enable()
    loader = unittest.defaultTestLoader
    tests = (
        loader.loadTestsFromNames(sys.argv[1:]) if len(sys.argv) > 1 else loader.discover(str(ROOT))
    )
    result = unittest.TextTestRunner(verbosity=2, resultclass=TimedResult).run(tests)
    sys.exit(0 if result.wasSuccessful() else 1)
