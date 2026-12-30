import time

H = {"x-beacon": "1"}


def wait(c, w, r, secs=100):
    assert r.status_code == 200, r.text
    j = r.json()["job"]
    for _ in range(secs * 10):
        q = c.get(f"/api/workflows/{w}/jobs/{j}").json()
        if q["status"] in ("done", "failed"):
            return q
        time.sleep(0.1)
    raise AssertionError("job did not finish")


def get(c, w, p=""):
    r = c.get(f"/api/workflows/{w}{p}"); assert r.status_code == 200, r.text
    return r.json()
