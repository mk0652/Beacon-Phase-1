import os, sys, tempfile
from pathlib import Path
d = tempfile.mkdtemp()
os.environ.update(DATABASE_URL=os.getenv("TEST_DATABASE_URL") or f"sqlite:///{d}/t.db", JWT_SECRET="x" * 40, BEACON_AGENTS="off")
os.environ.setdefault("DEMO_DIR", str(Path(__file__).resolve().parent.parent / "demo_data"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest
from fastapi.testclient import TestClient
from backend.main import app
from helpers import H, get, wait


@pytest.fixture(scope="session")
def c():
    with TestClient(app, headers=H) as c:
        assert c.get("/api/auth/status").json()["needs_setup"]
        assert c.post("/api/auth/setup", json={"email": "a@example.com", "name": "Ana", "password": "long-enough-1"}).status_code == 200
        yield c


@pytest.fixture(scope="session")
def w(c):
    b = c.post("/api/brands", json={"name": "Brand A"}).json()["id"]
    w = c.post("/api/workflows", json={"name": "Test", "brand_id": b}).json()["id"]
    g = get(c, w)
    r = c.put(f"/api/workflows/{w}/config/setup", json={"rev": g["rev"], "value": {"market": "US", "objective": "Plan the budget", "value_per_unit": 390, "kbqs": [{"id": "1", "text": "Do calls work?", "channels": ["calls"]}]}})
    assert r.status_code == 200, r.text
    assert c.put(f"/api/workflows/{w}/config/setup", json={"rev": g["rev"], "value": {"market": "UK"}}).status_code == 409
    assert c.post(f"/api/workflows/{w}/approve/setup", json={"approve": True}).status_code == 200
    assert c.post(f"/api/workflows/{w}/demo").json()["added"] == 11
    assert wait(c, w, c.post(f"/api/workflows/{w}/build"))["status"] == "done"
    return w
