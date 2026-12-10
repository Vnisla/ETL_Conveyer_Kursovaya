"""Дисковое промежуточное хранилище SQLite для многоэтапной обработки."""
from __future__ import annotations

import os
import shutil
import sqlite3
from pathlib import Path


def quote_identifier(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


class SQLiteStore:
    def __init__(self, database_path: str | Path, cache_mb: int = 256):
        self.path = Path(database_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        # SQLite использует этот каталог для файлов временной сортировки.
        # Переменная задаётся до первого подключения к базе.
        os.environ["SQLITE_TMPDIR"] = str(self.path.parent)
        self.connection = sqlite3.connect(str(self.path), timeout=60)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=NORMAL")
        self.connection.execute("PRAGMA temp_store=FILE")
        self.connection.execute(f"PRAGMA cache_size={-int(cache_mb * 1024)}")
        self.connection.execute("PRAGMA mmap_size=268435456")  # до 256 МиБ mmap
        self.connection.execute("PRAGMA wal_autocheckpoint=1000")
        self.connection.execute("PRAGMA journal_size_limit=67108864")  # 64 МиБ
        self.connection.execute("PRAGMA cache_spill=ON")
        self.connection.execute("PRAGMA foreign_keys=OFF")
        self.columns = []

    def create_raw_table(self, columns):
        if not columns:
            raise ValueError("В исходном файле не найдены столбцы.")
        if len(set(columns)) != len(columns):
            raise ValueError("Имена столбцов должны быть уникальными.")
        self.columns = list(columns)
        definitions = ", ".join(f"{quote_identifier(c)} TEXT" for c in self.columns)
        self.connection.execute(f"CREATE TABLE raw_data ({definitions})")
        self.connection.commit()

    def insert_frame(self, frame):
        if list(frame.columns) != self.columns:
            raise ValueError("Структура столбцов изменилась в процессе чтения.")
        placeholders = ",".join("?" for _ in self.columns)
        names = ",".join(quote_identifier(c) for c in self.columns)
        sql = f"INSERT INTO raw_data ({names}) VALUES ({placeholders})"
        rows = []
        for row in frame.itertuples(index=False, name=None):
            cleaned = []
            for value in row:
                if value is None:
                    cleaned.append(None)
                else:
                    text = str(value)
                    cleaned.append(None if text.strip() == "" else text)
            rows.append(tuple(cleaned))
        self.connection.executemany(sql, rows)

    def commit(self):
        self.connection.commit()

    def count(self, table="raw_data"):
        return int(self.connection.execute(
            f"SELECT COUNT(*) FROM {quote_identifier(table)}"
        ).fetchone()[0])

    def diagnostics(self):
        """Параметры БД, полезные при разборе SQLITE_FULL."""
        connection = self.connection
        page_size = int(connection.execute("PRAGMA page_size").fetchone()[0])
        page_count = int(connection.execute("PRAGMA page_count").fetchone()[0])
        max_page_count = int(connection.execute("PRAGMA max_page_count").fetchone()[0])
        freelist_count = int(connection.execute("PRAGMA freelist_count").fetchone()[0])
        try:
            free_temp_gb = round(shutil.disk_usage(self.path.parent).free / (1024 ** 3), 2)
        except OSError:
            free_temp_gb = None
        return {
            "database_size_gb": round(page_size * page_count / (1024 ** 3), 2),
            "page_size_bytes": page_size,
            "page_count": page_count,
            "max_page_count": max_page_count,
            "freelist_pages": freelist_count,
            "free_space_temp_drive_gb": free_temp_gb,
            "sqlite_temp_dir": str(self.path.parent),
        }

    def close(self):
        try:
            self.connection.commit()
            try:
                self.connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            except sqlite3.DatabaseError:
                # При уже возникшей SQLITE_FULL закрытие всё равно должно пройти.
                pass
        finally:
            self.connection.close()
