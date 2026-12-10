"""Глобальная точная и приближённая дедупликация с дисковым хранением.

Для ускорения широкая таблица не сортируется по всем текстовым столбцам.
Вместо этого вычисляются 256-битные BLAKE2b-отпечатки строки и ключа,
а SQLite строит компактный индекс (отпечаток ключа, первое измерение).
"""
from __future__ import annotations

import hashlib
import itertools
import math
from collections import defaultdict, deque
from .sqlite_store import quote_identifier

# Поля, которые нельзя усреднять как непрерывные измерения.
IDENTIFIER_COLUMNS = {
    "tin", "reg_number", "oktmo", "region_code", "year", "id", "identifier",
    "kind", "category",
}


def _as_float(value):
    if value is None:
        return None
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _matches(left, right, eps):
    for a, b in zip(left, right):
        if a is None and b is None:
            continue
        if a is None or b is None or abs(a - b) > eps:
            return False
    return True


def _grid_cell(values, eps, dimensions):
    result = []
    for value in values[:dimensions]:
        result.append(None if value is None else math.floor(value / eps))
    return tuple(result)


def _neighbor_cells(cell):
    """Ячейки, в которых может находиться точка на расстоянии <= eps."""
    choices = []
    for bucket in cell:
        if bucket is None:
            choices.append((None,))
        else:
            choices.append((bucket - 1, bucket, bucket + 1))
    return itertools.product(*choices)


def _create_table_as_select_without_large_wal(connection, sql):
    """Выполняет крупное копирование таблицы без WAL размером с результат."""
    connection.commit()
    connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    connection.execute("PRAGMA journal_mode=DELETE").fetchone()
    connection.execute(sql)
    connection.commit()
    connection.execute("PRAGMA journal_mode=WAL").fetchone()


def deduplicate_on_disk(connection, columns, numeric_columns, eps=0.001,
                        batch_size=5000, progress_every=1_000_000):
    """Удаляет точные дубликаты, затем объединяет близкие числовые записи.

    Память ограничена активной группой epsilon-кластеров и выходной пачкой.
    Точные дубликаты распознаются по 256-битному отпечатку всей строки.
    """
    if eps < 0:
        raise ValueError("Параметр eps не может быть отрицательным.")
    if batch_size <= 0 or progress_every <= 0:
        raise ValueError("batch_size и progress_every должны быть положительными.")

    before = int(connection.execute("SELECT COUNT(*) FROM clean_data").fetchone()[0])
    if before == 0:
        raise ValueError("Таблица clean_data пуста.")

    measurements = [
        c for c in numeric_columns
        if c in columns and c.lower() not in IDENTIFIER_COLUMNS
    ]
    key_columns = [c for c in columns if c not in measurements]
    qcols = ", ".join(quote_identifier(c) for c in columns)

    # Внутренние имена выбираются так, чтобы не конфликтовать с входными полями.
    fingerprint_col, key_hash_col, sort_value_col = (
        "_etl_fingerprint", "_etl_key_hash", "_etl_sort_value"
    )
    counter = 0
    while {fingerprint_col, key_hash_col, sort_value_col}.intersection(columns):
        counter += 1
        fingerprint_col = f"_etl{counter}_fingerprint"
        key_hash_col = f"_etl{counter}_key_hash"
        sort_value_col = f"_etl{counter}_sort_value"

    connection.execute("DROP TABLE IF EXISTS exact_data")
    connection.execute("DROP TABLE IF EXISTS fuzzy_data")

    key_indices = {columns.index(c) for c in key_columns}

    def pair_hash(*values):
        """Один проход по значениям считает отпечаток строки и её ключа."""
        row_digest = hashlib.blake2b(digest_size=32)
        key_digest = hashlib.blake2b(digest_size=32)
        prefix = b"ETL-FINGERPRINT-v1\x00"
        row_digest.update(prefix)
        key_digest.update(prefix)
        for index, value in enumerate(values):
            if value is None:
                token = b"\x00"
            else:
                encoded = str(value).encode("utf-8")
                token = b"\x01" + len(encoded).to_bytes(8, "big") + encoded
            row_digest.update(token)
            if index in key_indices:
                key_digest.update(token)
        return row_digest.digest() + key_digest.digest()

    connection.create_function("etl_fingerprints", -1, pair_hash, deterministic=True)
    connection.create_function("etl_finite_real", 1, _as_float, deterministic=True)

    # Виртуальный столбец ключа извлекается из одного 512-битного значения.
    # Это позволяет вычислить обе подписи за один вызов Python UDF на строку.
    exact_defs = [
        f"{quote_identifier(fingerprint_col)} BLOB NOT NULL PRIMARY KEY",
        f"{quote_identifier(key_hash_col)} BLOB GENERATED ALWAYS AS "
        f"(substr({quote_identifier(fingerprint_col)}, 33, 32)) VIRTUAL",
        f"{quote_identifier(sort_value_col)} REAL",
    ]
    exact_defs.extend(f"{quote_identifier(c)} TEXT" for c in columns)
    connection.execute(f"CREATE TABLE exact_data ({', '.join(exact_defs)})")

    sort_expr = f"etl_finite_real({quote_identifier(measurements[0])})" if measurements else "NULL"
    insert_columns = ", ".join(
        [quote_identifier(fingerprint_col), quote_identifier(sort_value_col)]
        + [quote_identifier(c) for c in columns]
    )
    select_exprs = ", ".join([f"etl_fingerprints({qcols})", sort_expr, qcols])

    print(f"  Точная дедупликация: просмотр {before:,} строк блоками по 100 000...", flush=True)
    # Короткие транзакции не позволяют WAL-файлу вырасти до размера всей БД.
    min_rowid, max_rowid, rowid_count = connection.execute(
        "SELECT MIN(rowid), MAX(rowid), COUNT(*) FROM clean_data"
    ).fetchone()
    last_rowid = int(min_rowid) - 1
    processed_rows = 0
    exact_count = 0
    hash_batch_size = 100_000
    contiguous_rowids = int(max_rowid) - int(min_rowid) + 1 == int(rowid_count)
    while last_rowid < int(max_rowid):
        if contiguous_rowids:
            boundary = min(last_rowid + hash_batch_size, int(max_rowid))
        else:
            boundary = connection.execute(
                "SELECT MAX(rowid) FROM ("
                " SELECT rowid FROM clean_data WHERE rowid > ? ORDER BY rowid LIMIT ?"
                ")",
                (last_rowid, hash_batch_size),
            ).fetchone()[0]
        if boundary is None:
            break
        connection.execute(
            f"INSERT OR IGNORE INTO exact_data ({insert_columns}) "
            f"SELECT {select_exprs} FROM clean_data WHERE rowid > ? AND rowid <= ?",
            (last_rowid, boundary),
        )
        exact_count += int(connection.execute("SELECT changes()").fetchone()[0])
        connection.commit()
        # Переносим завершённые страницы из WAL в основную БД; WAL затем
        # переиспользуется следующими блоками, а не растёт без ограничения.
        connection.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
        previous_processed = processed_rows
        if contiguous_rowids:
            processed_rows += int(boundary) - last_rowid
        else:
            processed_rows += int(connection.execute(
                "SELECT COUNT(*) FROM clean_data WHERE rowid > ? AND rowid <= ?",
                (last_rowid, boundary),
            ).fetchone()[0])
        last_rowid = int(boundary)
        if (processed_rows // progress_every > previous_processed // progress_every
                or processed_rows >= before):
            print(f"    Хеширование: {processed_rows:,}/{before:,} строк", flush=True)

    exact_removed = before - exact_count
    print(f"  Уникальных строк после точной проверки: {exact_count:,}; удалено: {exact_removed:,}", flush=True)

    if not measurements or eps == 0:
        _create_table_as_select_without_large_wal(
            connection,
            f"CREATE TABLE fuzzy_data AS SELECT {qcols} FROM exact_data",
        )
        return {
            "rows_before": before,
            "exact_duplicates_removed": exact_removed,
            "fuzzy_duplicates_merged": 0,
            "rows_after": exact_count,
            "measurement_columns": measurements,
            "key_columns": key_columns,
            "method": "blake2b_exact_hash; fuzzy_disabled" if eps == 0 else "blake2b_exact_hash; exact_only_no_measurement_columns",
            "epsilon": eps,
        }

    index_name = "idx_exact_key_sort"
    print("  Построение компактного индекса для порядка обработки...", flush=True)
    connection.commit()
    connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    connection.execute("PRAGMA journal_mode=DELETE").fetchone()
    connection.execute(
        f"CREATE INDEX {quote_identifier(index_name)} ON exact_data "
        f"({quote_identifier(key_hash_col)}, {quote_identifier(sort_value_col)})"
    )
    connection.commit()
    connection.execute("PRAGMA journal_mode=WAL").fetchone()

    select_sql = qcols
    output_defs = ", ".join(f"{quote_identifier(c)} TEXT" for c in columns)
    connection.execute(f"CREATE TABLE fuzzy_data ({output_defs})")
    connection.commit()
    connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    connection.execute("PRAGMA journal_mode=DELETE").fetchone()
    insert_sql = (
        f"INSERT INTO fuzzy_data ({select_sql}) "
        f"VALUES ({','.join('?' for _ in columns)})"
    )

    # Индекс исключает сортировку по всем исходным текстовым полям.
    cursor = connection.execute(
        f"SELECT {select_sql}, {quote_identifier(key_hash_col)}, "
        f"{quote_identifier(sort_value_col)} FROM exact_data "
        f"INDEXED BY {quote_identifier(index_name)} "
        f"ORDER BY {quote_identifier(key_hash_col)}, {quote_identifier(sort_value_col)}"
    )

    measurement_indices = [columns.index(c) for c in measurements]
    grid_dimensions = min(4, len(measurements))  # не более 3^4 = 81 соседних ячеек
    current_key_hash = None
    active_queue = deque()
    active_by_cell = defaultdict(dict)
    next_cluster_id = 0
    output_batch = []
    fuzzy_removed = 0
    rows_out = 0
    rows_scanned = 0
    rows_since_commit = 0
    commit_every = 100_000

    def emit_cluster(cluster):
        row = list(cluster["row"])
        for index, total, count in zip(measurement_indices, cluster["sums"], cluster["counts"]):
            row[index] = None if count == 0 else format(total / count, ".15g")
        return tuple(row)

    def write_output_batch():
        nonlocal rows_since_commit
        if not output_batch:
            return
        batch_rows = len(output_batch)
        connection.executemany(insert_sql, output_batch)
        output_batch.clear()
        rows_since_commit += batch_rows
        if rows_since_commit >= commit_every:
            connection.commit()
            rows_since_commit = 0

    def finalize_cluster(cluster):
        nonlocal fuzzy_removed, rows_out
        output_batch.append(emit_cluster(cluster))
        rows_out += 1
        fuzzy_removed += cluster["members"] - 1
        if len(output_batch) >= batch_size:
            write_output_batch()

    def remove_from_grid(cluster):
        bucket = active_by_cell.get(cluster["cell"])
        if bucket is not None:
            bucket.pop(cluster["cluster_id"], None)
            if not bucket:
                active_by_cell.pop(cluster["cell"], None)

    def flush_active():
        while active_queue:
            finalize_cluster(active_queue.popleft())
        active_by_cell.clear()

    def expire_old(first_value):
        # Первая координата отсортирована индексом. Кластеры дальше eps уже
        # не могут совпасть с текущей записью и сразу записываются на диск.
        while active_queue:
            cluster = active_queue[0]
            old_first = cluster["representative"][0]
            if first_value is None:
                expired = old_first is not None
            else:
                expired = old_first is None or old_first < first_value - eps
            if not expired:
                break
            old_cluster = active_queue.popleft()
            remove_from_grid(old_cluster)
            finalize_cluster(old_cluster)

    for raw_row in cursor:
        row = tuple(raw_row[:len(columns)])
        key_hash = raw_row[len(columns)]
        if current_key_hash is None:
            current_key_hash = key_hash
        elif key_hash != current_key_hash:
            flush_active()
            current_key_hash = key_hash

        values = [_as_float(row[i]) for i in measurement_indices]
        first_value = values[0]
        expire_old(first_value)
        cell = _grid_cell(values, eps, grid_dimensions)

        matched = None
        # Сохраняем исходную семантику: при нескольких совпадениях выбирается
        # первый созданный активный кластер.
        best_id = None
        for neighbor in _neighbor_cells(cell):
            for cluster_id, cluster in active_by_cell.get(neighbor, {}).items():
                if (best_id is None or cluster_id < best_id) and _matches(
                    cluster["representative"], values, eps
                ):
                    best_id = cluster_id
                    matched = cluster

        if matched is None:
            cluster = {
                "cluster_id": next_cluster_id,
                "cell": cell,
                "row": row,
                "representative": values,
                "sums": [0.0 if value is None else value for value in values],
                "counts": [0 if value is None else 1 for value in values],
                "members": 1,
            }
            next_cluster_id += 1
            active_queue.append(cluster)
            active_by_cell[cell][cluster["cluster_id"]] = cluster
        else:
            matched["members"] += 1
            for i, value in enumerate(values):
                if value is not None:
                    matched["sums"][i] += value
                    matched["counts"][i] += 1

        rows_scanned += 1
        if rows_scanned % progress_every == 0:
            print(f"    Приближённая дедупликация: обработано {rows_scanned:,}/{exact_count:,}", flush=True)

    flush_active()
    write_output_batch()
    connection.commit()
    connection.execute("PRAGMA journal_mode=WAL").fetchone()

    return {
        "rows_before": before,
        "exact_duplicates_removed": exact_removed,
        "fuzzy_duplicates_merged": fuzzy_removed,
        "rows_after": rows_out,
        "measurement_columns": measurements,
        "key_columns": key_columns,
        "method": "blake2b_exact_hash; indexed_key_hash_sort; epsilon_grid_greedy",
        "epsilon": eps,
        "grid_dimensions": grid_dimensions,
        "progress_rows_scanned": rows_scanned,
    }
