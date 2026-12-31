"""History in SQLite: one narrow table, so a new series needs no schema change."""

import sqlite3
import threading
import time


class Store:
    def __init__(self, path, retention_days=14.0):
        self.retention_s = retention_days * 86400
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.execute("CREATE TABLE IF NOT EXISTS samples (source TEXT, metric TEXT, ts INTEGER, value REAL,"
                         " PRIMARY KEY (source, metric, ts)) WITHOUT ROWID")
        self._db.execute("CREATE INDEX IF NOT EXISTS samples_metric_ts ON samples (metric, ts)")
        self._db.commit()

    def add(self, ts, rows):
        """rows: [(source, metric, value)]; None values are not stored."""
        with self._lock, self._db:
            self._db.executemany("INSERT OR REPLACE INTO samples VALUES (?, ?, ?, ?)",
                                 [(s, m, int(ts), v) for s, m, v in rows if v is not None])

    def history(self, metric, range_s, points=300, now=None):
        """{source: [[ts, average], ...]} for one metric, bucketed to at most about `points` per source."""
        now = int(time.time() if now is None else now)
        step = max(1, int(range_s // points))
        with self._lock:
            rows = self._db.execute(
                "SELECT source, (ts / ?) * ?, AVG(value) FROM samples"
                " WHERE metric = ? AND ts >= ?"
                " GROUP BY 1, 2 ORDER BY 1, 2", (step, step, metric, now - int(range_s))).fetchall()
        series = {}
        for source, ts, avg in rows:
            series.setdefault(source, []).append([ts, round(avg, 3)])
        return {"step": step, "now": now, "series": series}

    def prune(self, now=None):
        now = time.time() if now is None else now
        with self._lock, self._db:
            self._db.execute("DELETE FROM samples WHERE ts < ?", (int(now - self.retention_s),))

    def close(self):
        with self._lock:
            self._db.close()
