import subprocess
import sys
from pathlib import Path

import pytest

MESSAGE = "FutureWarning: J-UBIK will require Python >= 3.12 from 2027-03-01"


@pytest.mark.parametrize("minor, warns", [(11, True), (12, False)])
def test_import_warns_on_python_older_than_3_12(minor, warns):
    # Fake the version in a fresh interpreter; -W error stops the import at the
    # warning, so nothing else runs under the fake version.
    code = (
        "import collections, sys;"
        "sys.version_info = collections.namedtuple("
        f"'V', 'major minor micro releaselevel serial')(3, {minor}, 0, 'final', 0);"
        "import jubik"
    )
    result = subprocess.run(
        [sys.executable, "-W", "error::FutureWarning", "-c", code],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[1],  # this checkout's jubik
    )
    # The check runs first in jubik/__init__.py; a faked 3.12 import may fail later
    # in third-party code, which does not matter here.
    assert (f"{MESSAGE}; this is Python 3.{minor}" in result.stderr) == warns
