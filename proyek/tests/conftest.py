import pytest
from fastapi.testclient import TestClient

from app import create_app
from predict import load_predictor


@pytest.fixture(params=["stabil", "kandidat"], scope="session")
def predictor(request):
    return load_predictor(request.param)


@pytest.fixture
def log_path(tmp_path):
    return tmp_path / "log.jsonl"


@pytest.fixture(params=["stabil", "kandidat"])
def client(request, log_path):
    with TestClient(create_app(version=request.param, log_path=log_path)) as c:
        yield c
