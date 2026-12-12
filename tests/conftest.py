from pathlib import Path

import pytest

from materials_mcp.server import import_structure
from materials_mcp.store import Store


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path)


@pytest.fixture
def sid(store):
    return import_structure(store, Path(__file__).parents[1] / "examples/al-fcc.json", "json")[
        "structure_id"
    ]


@pytest.fixture
def crystal(store, sid):
    return store.load(sid)[0]
