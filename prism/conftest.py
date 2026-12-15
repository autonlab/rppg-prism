import logging
import zlib

import numpy as np
import pytest


@pytest.hookimpl(tryfirst=True, hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo):
    # Execute all other hooks to obtain the report object
    outcome = yield
    report = outcome.get_result()

    # We only look at actual failing test calls, not setup/teardown
    if report.when == "call" and report.failed:
        caplog = item.funcargs.get("caplog")
        if caplog:
            print(
                "\n".join(
                    f"{record.levelname}: {record.message}"
                    for record in caplog.records
                )
            )


@pytest.fixture
def rand(
    caplog: pytest.LogCaptureFixture,
    request: pytest.FixtureRequest,
) -> np.random.RandomState:
    """Return a deterministic random generator for reproducible tests."""
    caplog.set_level(logging.DEBUG)
    seed = zlib.crc32(request.node.nodeid.encode("utf-8"))
    logging.debug("Using random seed: %d", seed)
    return np.random.RandomState(seed)
