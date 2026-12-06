import os
import pytest
from scripts.run import local_environment, ROOT
local_environment()
os.environ["PAYMENT_TEST_LOGS"] = str(ROOT/".work/test-logs")


@pytest.fixture
def ledger(tmp_path,monkeypatch):
    from src import database as db, engine
    monkeypatch.setattr(engine,"active",lambda: "fixture")
    monkeypatch.setattr(db,"DB",tmp_path/"test.sqlite3")
    db.initialize()
    db.seed("fixture")
    return db

