from __future__ import annotations
import sqlite3
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
import time
from .config import DB_PATH


SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS students (
  student_id TEXT PRIMARY KEY,
  name TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS embeddings (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  student_id TEXT NOT NULL,
  vector BLOB NOT NULL,
  FOREIGN KEY(student_id) REFERENCES students(student_id)
);
CREATE TABLE IF NOT EXISTS attendance (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  student_id TEXT NOT NULL,
  timestamp TEXT NOT NULL,
  date TEXT NOT NULL,
  UNIQUE(student_id, date),
  FOREIGN KEY(student_id) REFERENCES students(student_id)
);
"""


class Database:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        self.conn = sqlite3.connect(self.db_path, timeout=15.0, check_same_thread=False)
        self.conn.execute("PRAGMA foreign_keys=ON;")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def _retry(self, fn, *args, **kwargs):
        retries = 5
        delay = 0.2
        for i in range(retries):
            try:
                return fn(*args, **kwargs)
            except sqlite3.OperationalError as e:
                # Handle database is locked
                if "locked" in str(e).lower() and i < retries - 1:
                    time.sleep(delay)
                    delay *= 1.5
                    continue
                raise

    def add_student(self, student_id: str, name: str) -> None:
        self._retry(
            self.conn.execute,
            "INSERT OR IGNORE INTO students(student_id, name) VALUES(?, ?)", (student_id, name)
        )
        self.conn.commit()

    def add_embedding(self, student_id: str, vector: np.ndarray) -> None:
        blob = vector.astype("float32").tobytes()
        self._retry(
            self.conn.execute,
            "INSERT INTO embeddings(student_id, vector) VALUES(?, ?)", (student_id, blob)
        )
        self.conn.commit()

    def get_all_embeddings(self) -> Tuple[List[str], np.ndarray]:
        cur = self.conn.cursor()
        cur.execute("SELECT student_id, vector FROM embeddings")
        rows = cur.fetchall()
        student_ids: List[str] = []
        vectors: List[np.ndarray] = []
        for sid, blob in rows:
            vec = np.frombuffer(blob, dtype=np.float32)
            student_ids.append(sid)
            vectors.append(vec)
        if len(vectors) == 0:
            return [], np.zeros((0, 512), dtype=np.float32)
        return student_ids, np.stack(vectors, axis=0)

    def get_student_name(self, student_id: str) -> Optional[str]:
        cur = self.conn.cursor()
        cur.execute("SELECT name FROM students WHERE student_id=?", (student_id,))
        row = cur.fetchone()
        return row[0] if row else None

    def mark_attendance(self, student_id: str, timestamp: str, date: str) -> bool:
        try:
            self._retry(
                self.conn.execute,
                "INSERT INTO attendance(student_id, timestamp, date) VALUES(?, ?, ?)",
                (student_id, timestamp, date),
            )
            self.conn.commit()
            return True
        except sqlite3.IntegrityError:
            return False  # duplicate for the same date

    def close(self) -> None:
        self.conn.close()
