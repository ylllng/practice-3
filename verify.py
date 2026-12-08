"""Приёмочная проверка запущенного прототипа."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

BASE = "http://127.0.0.1:18003"
ROOT = Path(__file__).resolve().parent


def read(path, payload=None):
    body = None if payload is None else json.dumps(payload).encode()
    request = Request(BASE + path, data=body, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=4) as response:
        return response.status, response.read().decode()


with TemporaryDirectory() as directory:
    shutil.copy(ROOT / "app.py", directory)
    process = subprocess.Popen([sys.executable, "app.py", "--port", "18003"], cwd=directory)
    try:
        for attempt in range(30):
            try:
                _, response = read("/api/forecast")
                break
            except URLError:
                if process.poll() is not None or attempt == 29:
                    raise
                time.sleep(0.2)
        initial = json.loads(response)
        assert initial["events"] == 180
        assert sum(row["fact"] is not None for row in initial["rows"]) == 180
        assert sum(row["validation"] is not None for row in initial["rows"]) == 30
        assert sum(row["forecast"] is not None for row in initial["rows"]) == 14
        assert len(json.loads(read("/api/catalog")[1])) == 3
        assert "Факт и прогноз" in read("/")[1]
        event = {"event_id": "verification", "timestamp": "2025-06-29T14:00:00Z", "rate": 102}
        assert read("/api/fx", event)[0] == 201
        assert read("/api/fx", event)[0] == 200
        try:
            read("/api/fx", dict(event, rate=103))
        except HTTPError as error:
            assert error.code == 400
        else:
            raise AssertionError("Conflicting payload accepted")
        after = json.loads(read("/api/forecast")[1])
        assert after["fx"] == 102 and after["events"] == 181
        assert after["rows"][-1]["forecast"] != initial["rows"][-1]["forecast"]
        assert after["mae"] == initial["mae"]
        print("PASS: batch=180; holdout=30; forecast=14; catalog=3; event insert, replay, conflict and forecast refresh")
        print({key: initial[key] for key in ("mae", "baseline_mae", "wape", "fx", "issue_date")})
        print("Before/after:", initial["rows"][-1]["forecast"], after["rows"][-1]["forecast"])
    finally:
        process.terminate()
        process.wait(timeout=5)
