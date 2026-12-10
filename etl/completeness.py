"""Глобальный анализ и обработка пропусков на дисковом наборе данных."""
from __future__ import annotations

from .sqlite_store import quote_identifier

# Поля, для которых статистическое заполнение не имеет надёжного смысла.
# Идентификаторы и коды нельзя заменять медианой; координаты не заполняем
# независимо друг от друга, чтобы не создавать искусственные точки.
NO_IMPUTE_COLUMNS = {
    "tin", "reg_number", "region_code", "oktmo", "lat", "lon",
}
# Числовые по представлению, но категориальные по смыслу поля.
MODE_COLUMNS = {"kind", "category"}


def _median(connection, column, count):
    """Точная медиана за одну сортировку, а не две независимые сортировки."""
    if count <= 0:
        return None
    q = quote_identifier(column)
    first_rank = (count - 1) // 2 + 1
    second_rank = count // 2 + 1
    row = connection.execute(
        f"WITH ranked AS ("
        f" SELECT CAST({q} AS REAL) AS value, "
        f" ROW_NUMBER() OVER (ORDER BY CAST({q} AS REAL)) AS rn "
        f" FROM raw_data WHERE {q} IS NOT NULL"
        f") SELECT AVG(value) FROM ranked WHERE rn IN (?, ?)",
        (first_rank, second_rank),
    ).fetchone()
    return None if row is None or row[0] is None else float(row[0])


def _mode(connection, column):
    q = quote_identifier(column)
    row = connection.execute(
        f"SELECT {q}, COUNT(*) AS frequency FROM raw_data "
        f"WHERE {q} IS NOT NULL GROUP BY {q} ORDER BY frequency DESC, {q} LIMIT 1"
    ).fetchone()
    return row[0] if row else None


def process_completeness(
    connection,
    columns,
    total_rows,
    numeric_columns,
    threshold=0.70,
    protected_columns=None,
):
    if not 0 < threshold <= 1:
        raise ValueError("Порог пропусков должен быть больше 0 и не больше 1.")
    protected = set(protected_columns or [])
    unknown = protected.difference(columns)
    if unknown:
        raise ValueError(f"Защищённые столбцы отсутствуют: {sorted(unknown)}")

    missing_counts = {}
    removed = []
    fill_values = {}
    filled_columns = []
    column_report = []

    # Все доли пропусков считаются одним проходом по raw_data.
    # Раньше выполнялся отдельный полный COUNT для каждого столбца.
    missing_expressions = ", ".join(
        f"SUM(CASE WHEN {quote_identifier(column)} IS NULL THEN 1 ELSE 0 END)"
        for column in columns
    )
    missing_row = connection.execute(
        f"SELECT {missing_expressions} FROM raw_data"
    ).fetchone()
    missing_counts = {
        column: int(missing_row[index] or 0)
        for index, column in enumerate(columns)
    }

    for column in columns:
        missing = missing_counts[column]
        percentage = (missing / total_rows * 100) if total_rows else 0.0

        if percentage > threshold * 100 and column not in protected:
            removed.append(column)
            decision = "remove"
            fill_values[column] = None
        elif 0 < percentage < 30:
            if column.lower() in NO_IMPUTE_COLUMNS:
                fill_values[column] = None
                decision = "preserve_missing_no_safe_imputation"
            else:
                nonmissing = total_rows - missing
                if column.lower() in MODE_COLUMNS or column not in numeric_columns:
                    fill_values[column] = _mode(connection, column)
                    method = "mode"
                else:
                    value = _median(connection, column, nonmissing)
                    fill_values[column] = None if value is None else format(value, ".15g")
                    method = "median"
                if fill_values[column] is not None:
                    filled_columns.append(column)
                    decision = f"fill_{method}"
                else:
                    decision = "leave_unfilled_no_statistic"
        else:
            fill_values[column] = None
            decision = "preserve"

        column_report.append({
            "column": column,
            "missing_count": missing,
            "missing_percent": round(percentage, 4),
            "decision": decision,
            "protected": column in protected,
        })

    kept_columns = [c for c in columns if c not in removed]
    if not kept_columns:
        raise ValueError("После проверки полноты не осталось столбцов. Измените порог или защитите необходимые поля через --exclude.")
    select_parts = []
    params = []
    for column in kept_columns:
        q = quote_identifier(column)
        value = fill_values.get(column)
        if value is not None:
            select_parts.append(f"COALESCE({q}, ?) AS {q}")
            params.append(value)
        else:
            select_parts.append(q)

    connection.execute("DROP TABLE IF EXISTS clean_data")
    # Большой CTAS не раздувает WAL до размера новой таблицы.
    connection.commit()
    connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    connection.execute("PRAGMA journal_mode=DELETE").fetchone()
    connection.execute(
        "CREATE TABLE clean_data AS SELECT " + ", ".join(select_parts) + " FROM raw_data",
        params,
    )
    connection.commit()
    connection.execute("PRAGMA journal_mode=WAL").fetchone()

    return {
        "threshold": threshold,
        "rows_before": total_rows,
        "columns_before": len(columns),
        "columns_after": len(kept_columns),
        "removed_columns": removed,
        "filled_columns": filled_columns,
        "missing_count_method": "single_table_scan_all_columns",
        "median_method": "exact_window_rank_one_sort",
        "total_filled_cells": sum(missing_counts[c] for c in filled_columns),
        "protected_columns": sorted(protected),
        "column_details": column_report,
    }, kept_columns
