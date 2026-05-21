from __future__ import annotations

import pytest

from tests.fixtures.synthetic_event import BrancherFixture, make_brancher_fixture


@pytest.fixture(scope="session")
def brancher_fixture() -> BrancherFixture:
    return make_brancher_fixture()
