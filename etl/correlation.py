"""Потоковый расчёт парных корреляций Пирсона и отбор признаков."""
from __future__ import annotations

import numpy as np
import pandas as pd
from .sqlite_store import quote_identifier
from .deduplication import IDENTIFIER_COLUMNS


def _pairwise_statistics(connection, table, columns, numeric_columns, chunk_size=50_000):
    candidates = [
        c for c in numeric_columns
        if c in columns and c.lower() not in IDENTIFIER_COLUMNS
    ]
    # Для каждой пары храним n, средние, суммы квадратов отклонений и ковариацию.
    # Обновление по формуле Chan/Welford устойчивее простого вычитания больших сумм.
    stats = {(a, b): np.zeros(6, dtype=np.float64)
             for i, a in enumerate(candidates) for b in candidates[i + 1:]}

    select = ", ".join(quote_identifier(c) for c in candidates)
    if not candidates:
        return candidates, stats
    cursor = connection.execute(f"SELECT {select} FROM {quote_identifier(table)}")
    while True:
        rows = cursor.fetchmany(chunk_size)
        if not rows:
            break
        frame = pd.DataFrame.from_records(rows, columns=candidates)
        matrix = frame.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        matrix[~np.isfinite(matrix)] = np.nan

        for i, a in enumerate(candidates):
            x = matrix[:, i]
            for j in range(i + 1, len(candidates)):
                b = candidates[j]
                y = matrix[:, j]
                mask = np.isfinite(x) & np.isfinite(y)
                if not mask.any():
                    continue
                xv = x[mask]
                yv = y[mask]
                nb = float(len(xv))
                mean_xb = float(xv.mean())
                mean_yb = float(yv.mean())
                m2_xb = float(np.sum((xv - mean_xb) ** 2))
                m2_yb = float(np.sum((yv - mean_yb) ** 2))
                cov_b = float(np.sum((xv - mean_xb) * (yv - mean_yb)))

                acc = stats[(a, b)]
                na, mean_xa, mean_ya, m2_xa, m2_ya, cov_a = acc
                if na == 0:
                    stats[(a, b)] = np.array(
                        [nb, mean_xb, mean_yb, m2_xb, m2_yb, cov_b],
                        dtype=np.float64,
                    )
                    continue
                n = na + nb
                dx = mean_xb - mean_xa
                dy = mean_yb - mean_ya
                factor = na * nb / n
                stats[(a, b)] = np.array([
                    n,
                    mean_xa + dx * nb / n,
                    mean_ya + dy * nb / n,
                    m2_xa + m2_xb + dx * dx * factor,
                    m2_ya + m2_yb + dy * dy * factor,
                    cov_a + cov_b + dx * dy * factor,
                ], dtype=np.float64)

    return candidates, stats

def _correlation(acc):
    n, _mean_x, _mean_y, m2_x, m2_y, covariance = acc
    if n < 2 or m2_x <= 0 or m2_y <= 0:
        return np.nan
    value = covariance / np.sqrt(m2_x * m2_y)
    return float(np.clip(value, -1.0, 1.0))

def remove_correlated_features_on_disk(
    connection,
    table,
    columns,
    numeric_columns,
    target=None,
    exclude=None,
    threshold=0.95,
):
    if not 0 <= threshold <= 1:
        raise ValueError("Порог корреляции должен находиться в диапазоне [0; 1].")
    exclude = set(exclude or [])
    if target is None and columns:
        target = columns[-1]
    if target is not None and target not in columns:
        raise KeyError(f"Целевой столбец '{target}' отсутствует.")

    candidates, pair_stats = _pairwise_statistics(
        connection, table, columns, numeric_columns
    )
    features = [c for c in candidates if c != target and c not in exclude]
    removed = []

    # Корреляции между оставшимися признаками неизменны; после удаления
    # пересчитываются средние абсолютные корреляции на текущем подмножестве.
    while len(features) > 1:
        matrix = {}
        high_pairs = []
        for i, a in enumerate(features):
            for b in features[i + 1:]:
                key = (a, b) if (a, b) in pair_stats else (b, a)
                value = _correlation(pair_stats[key])
                matrix[(a, b)] = value
                if np.isfinite(value) and abs(value) >= threshold:
                    high_pairs.append((a, b, value))
        if not high_pairs:
            break

        average = {}
        for feature in features:
            values = []
            for (a, b), value in matrix.items():
                if feature in (a, b) and np.isfinite(value):
                    values.append(abs(value))
            average[feature] = float(np.mean(values)) if values else 0.0

        a, b, value = high_pairs[0]
        if average[a] > average[b]:
            drop, paired = a, b
        else:
            drop, paired = b, a
        removed.append({
            "column": drop,
            "paired_with": paired,
            "correlation": value,
            "average_absolute_correlation": average[drop],
            "reason": "Удалён признак с большей средней абсолютной корреляцией",
        })
        features.remove(drop)

    drop_columns = [item["column"] for item in removed]
    kept = [c for c in columns if c not in drop_columns]
    connection.execute("DROP TABLE IF EXISTS final_data")
    if not drop_columns:
        # Если ничего не удалено, переименование экономит полный повторный проход
        # и не создаёт вторую копию многогигабайтной таблицы.
        connection.execute(
            f"ALTER TABLE {quote_identifier(table)} RENAME TO final_data"
        )
    else:
        select = ", ".join(quote_identifier(c) for c in kept)
        connection.commit()
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        connection.execute("PRAGMA journal_mode=DELETE").fetchone()
        connection.execute(
            f"CREATE TABLE final_data AS SELECT {select} FROM {quote_identifier(table)}"
        )
        connection.commit()
        connection.execute("PRAGMA journal_mode=WAL").fetchone()
    connection.commit()
    return removed, kept, {
        "target": target,
        "threshold": threshold,
        "numeric_features_considered": candidates,
        "excluded_features": sorted(exclude),
        "removed_count": len(removed),
    }
