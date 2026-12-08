"""Локальный прототип прогнозирования, Python 3.11+."""
import argparse
import csv
import html
import json
import math
import random
import sqlite3
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
START = date(2025, 1, 1)
CATALOG = [
    ("sales_daily", "Продажи", "Руководитель аналитики продаж", "date → revenue", "orders → sales_daily"),
    ("fx_events", "Внешние факторы", "Руководитель казначейства", "event_id → timestamp, rate", "FX feed → fx_events"),
    ("revenue_forecast", "Финансовое планирование", "Руководитель FP&A", "forecast_run, date → forecast", "sales_daily + fx_events → модель"),
]


def connect():
    db = sqlite3.connect(ROOT / "demo.sqlite")
    db.execute("PRAGMA journal_mode=WAL")
    return db


def demo():
    rng = random.Random(42)
    rows = []
    events = []
    for i in range(180):
        day = START + timedelta(days=i)
        fx = 92 + 4 * math.sin(i / 13) + rng.gauss(0, 0.5)
        revenue = 1350 + 2.4 * i + 28 * (fx - 92) + (150 if day.weekday() < 5 else -170)
        rows.append((day.isoformat(), round(revenue + rng.gauss(0, 43), 2)))
        events.append((f"demo-{i}", day.isoformat() + "T12:00:00Z", round(fx, 4)))
    with (ROOT / "history.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("date", "revenue"))
        writer.writerows(rows)
    with (ROOT / "history.csv").open(newline="") as file:
        with closing(connect()) as db, db:
            db.executemany(
                "INSERT OR REPLACE INTO sales_daily VALUES (?, ?)",
                [(row["date"], float(row["revenue"])) for row in csv.DictReader(file)],
            )
    for event_id, timestamp, rate in events:
        ingest({"event_id": event_id, "timestamp": timestamp, "rate": rate})


def ingest(event):
    event_id = event["event_id"]
    if not isinstance(event_id, str) or not 1 <= len(event_id) <= 128:
        raise ValueError("event_id must be a string of 1–128 characters")
    at = datetime.fromisoformat(event["timestamp"])
    if at.utcoffset() is None:
        raise ValueError("timestamp requires timezone")
    timestamp = at.astimezone(timezone.utc).isoformat(timespec="microseconds")
    rate = float(event["rate"])
    if not math.isfinite(rate) or not 0 < rate <= 1000:
        raise ValueError("rate must be in (0, 1000]")
    with closing(connect()) as db, db:
        count = db.execute("INSERT OR IGNORE INTO fx_events VALUES (?, ?, ?)",
                           (event_id, timestamp, rate)).rowcount
        if not count:
            stored = db.execute("SELECT timestamp, rate FROM fx_events WHERE event_id = ?",
                                (event_id,)).fetchone()
            if stored != (timestamp, rate):
                raise ValueError("event_id already contains a different payload")
    return bool(count)


def features(index, rate):
    day = START + timedelta(days=index)
    return [1, index / 100, float(day.weekday() < 5), (rate - 92) / 5]


def dot(left, right):
    return sum(a * b for a, b in zip(left, right))


def fit(samples):
    # Градиентный спуск по среднему квадрату ошибки.
    weights = [1350, 0, 0, 0]
    for _ in range(1500):
        residuals = [(x, dot(weights, x) - y) for x, y in samples]
        weights = [w - 0.15 * sum(x[j] * err for x, err in residuals) / len(samples)
                   for j, w in enumerate(weights)]
    return weights


def calculate():
    with closing(connect()) as db:
        db.execute("BEGIN")
        sales = db.execute("SELECT date, revenue FROM sales_daily ORDER BY date").fetchall()
        events = db.execute("SELECT timestamp, rate FROM fx_events ORDER BY timestamp, event_id").fetchall()
    rates = {timestamp[:10]: rate for timestamp, rate in events}
    known_rate = 92.0
    samples = []
    for day, value in sales:
        index = (date.fromisoformat(day) - START).days
        # Для дня D доступны только события с датой раньше D.
        samples.append((features(index, known_rate), value))
        known_rate = rates.get(day, known_rate)
    cutoff = len(sales) - 30
    horizon = 14
    actual, predicted, baseline = [], [], []
    # Последовательная проверка: параметры фиксированы, лаги обновляются по мере поступления факта.
    weights = fit(samples[:cutoff])
    for i in range(cutoff, len(sales)):
        actual.append(sales[i][1])
        predicted.append(dot(weights, samples[i][0]))
        baseline.append(sales[i - 7][1])
    last_date = date.fromisoformat(sales[-1][0])
    issue_date = last_date + timedelta(days=1)
    known_rate = next(rate for timestamp, rate in reversed(events) if timestamp[:10] < issue_date.isoformat())
    weights = fit(samples)
    days = [last_date + timedelta(days=i) for i in range(1, horizon + 1)]
    future = [dot(weights, features((day - START).days, known_rate)) for day in days]
    mae = lambda values: sum(abs(a - b) for a, b in zip(actual, values)) / len(actual)
    return {
        "mae": round(mae(predicted), 2), "baseline_mae": round(mae(baseline), 2),
        "wape": round(100 * mae(predicted) * len(actual) / sum(actual), 2),
        "fx": known_rate, "events": len(events), "issue_date": issue_date.isoformat(),
        "rows": [
            {"date": day, "fact": value, "validation": round(predicted[i - cutoff], 2) if i >= cutoff else None,
             "forecast": None} for i, (day, value) in enumerate(sales)
        ] + [
            {"date": day.isoformat(), "fact": None, "validation": None, "forecast": round(value, 2)}
            for day, value in zip(days, future)
        ],
    }


def chart(result):
    rows = result["rows"][-74:]
    points = [v for row in rows for key, v in row.items() if key != "date" and v is not None]
    lower = 100 * math.floor(min(points) / 100)
    upper = 100 * math.ceil(max(points) / 100)
    x = lambda i: 66 + 790 * i / (len(rows) - 1)
    y = lambda v: 290 - 245 * (v - lower) / (upper - lower)
    parts = ['<svg viewBox="0 0 890 335" role="img" aria-label="График дневной выручки">']
    for value in range(lower, upper + 1, 200):
        yy = y(value)
        parts.append(f'<path d="M66 {yy:.1f} H856" stroke="#dce4ea"/><text x="57" y="{yy+4:.1f}" text-anchor="end">{value}</text>')
    for i in [0, 15, 30, 45, 60, 73]:
        parts.append(f'<text x="{x(i):.1f}" y="315" text-anchor="middle">{rows[i]["date"][5:]}</text>')
    for key, color, dash in [("fact", "#173c60", "none"), ("validation", "#9a4914", "5 5"), ("forecast", "#08755b", "9 4")]:
        coords = " ".join(f"{x(i):.1f},{y(row[key]):.1f}" for i, row in enumerate(rows) if row[key] is not None)
        parts.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.5" stroke-dasharray="{dash}"/>')
    return "".join(parts) + "</svg>"


def page(result):
    table = "".join(f'<tr><td>{r["date"]}</td><td>{r["forecast"]:,.2f}</td></tr>'
                    for r in result["rows"] if r["forecast"] is not None)
    catalog = "".join("<tr>" + "".join(f"<td>{html.escape(v)}</td>" for v in row) + "</tr>" for row in CATALOG)
    return f"""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Прогноз выручки</title><style>
*{{box-sizing:border-box}}body{{background:#f2f6f8;color:#172c3b;font:16px system-ui;margin:0}}
main{{max-width:1000px;margin:auto;padding:32px 18px}}article{{background:white;border:1px solid #dce4ea;border-radius:12px;padding:18px;margin:16px 0;overflow:auto}}
h1{{font-size:clamp(26px,5vw,42px);margin:8px 0}}h2{{margin-top:0}}svg{{display:block;width:100%;min-width:460px}}svg text{{font-size:13px;fill:#334a5c}}
table{{width:100%;border-collapse:collapse}}td,th{{padding:8px;text-align:left;border-bottom:1px solid #e4eaf0}}a{{color:#08545f}}
.legend span{{margin-right:20px;display:inline-block}}.fact{{color:#173c60}}.validation{{color:#9a4914}}.forecast{{color:#08755b}}
</style><main><header><p>Практическая работа № 3</p><h1>Прогноз дневной выручки</h1><p>Синтетические данные · тыс. ₽ · горизонт 14 дней</p></header>
<article><h2>Факт и прогноз</h2><p>MAE модели <b>{result["mae"]}</b> · MAE сезонной базы <b>{result["baseline_mae"]}</b> · WAPE <b>{result["wape"]}%</b></p>
<p class="legend"><span class="fact">Факт</span><span class="validation">Проверка на истории</span><span class="forecast">Прогноз на 14 дней</span></p>{chart(result)}
<p>Курс для сценария {result["fx"]:.2f} ₽ за USD. Принято событий курса {result["events"]}. <a href="/api/forecast">Данные графика в JSON</a></p></article>
<article><h2>Прогноз по дням</h2><table><thead><tr><th>Дата</th><th>Выручка, тыс. ₽</th></tr></thead><tbody>{table}</tbody></table></article>
<article><h2>Каталог данных</h2><table><thead><tr><th>Продукт</th><th>Домен</th><th>Владелец</th><th>Поля</th><th>Происхождение</th></tr></thead><tbody>{catalog}</tbody></table></article></main></html>"""


class Handler(BaseHTTPRequestHandler):
    def send(self, body, mime="application/json", status=200):
        data = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            self.send(page(calculate()), "text/html")
        elif self.path == "/api/forecast":
            self.send(json.dumps(calculate()))
        elif self.path == "/api/catalog":
            self.send(json.dumps([dict(zip(("product", "domain", "owner", "schema", "lineage"), item))
                                  for item in CATALOG], ensure_ascii=False))
        else:
            self.send('{"error":"not found"}', status=404)

    def do_POST(self):
        if self.path != "/api/fx":
            self.send('{"error":"not found"}', status=404)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 1 <= length <= 4096:
                raise ValueError("body size must be 1–4096 bytes")
            event = json.loads(self.rfile.read(length))
            inserted = ingest(event)
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            self.send(json.dumps({"error": str(exc)}), status=400)
            return
        self.send(json.dumps({"inserted": inserted}), status=201 if inserted else 200)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    with closing(connect()) as db, db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS sales_daily (date TEXT PRIMARY KEY, revenue REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS fx_events (event_id TEXT PRIMARY KEY, timestamp TEXT NOT NULL, rate REAL NOT NULL);
        """)
        empty = not db.execute("SELECT 1 FROM sales_daily LIMIT 1").fetchone()
    generated = db_has_demo_events()
    if empty or not generated:
        demo()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def db_has_demo_events():
    with closing(connect()) as db:
        return db.execute("SELECT 1 FROM fx_events WHERE event_id = 'demo-179'").fetchone() is not None


if __name__ == "__main__":
    main()
