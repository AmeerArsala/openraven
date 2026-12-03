import os

import pytest

from openraven.data.generate import GeneratedSource


@pytest.fixture(scope="session")
def src():
    return GeneratedSource()


@pytest.fixture(scope="session")
def real_data():
    path = os.environ.get("OPENRAVEN_DATA")
    if not path:
        pytest.skip("set OPENRAVEN_DATA to an A-I-RAVEN directory to run the tests on real data")
    from openraven.data.airaven import RavenDir

    return RavenDir(path)
