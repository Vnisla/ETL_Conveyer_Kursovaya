"""Потоковый экспорт Parquet, CSV.GZ и JSON-отчёта."""
from __future__ import annotations

import gzip
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
from .downcasting import downcast_chunk


def export_stream(
    connection,
    table,
    columns,
    output_dir,
    input_path,
    type_map,
    category_columns,
    date_columns,
    chunksize,
    report,
    write_parquet=True,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(input_path).stem
    parquet_path = output_dir / f"{stem}_processed.parquet"
    csv_path = output_dir / f"{stem}_processed.csv.gz"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    report_path = output_dir / f"report_{timestamp}.json"

    input_resolved = Path(input_path).resolve()
    if parquet_path.resolve() == input_resolved or csv_path.resolve() == input_resolved:
        raise ValueError("Нельзя перезаписывать исходный файл.")

    if write_parquet:
        import pyarrow as pa
        import pyarrow.parquet as pq

    query = ", ".join('"' + c.replace('"', '""') + '"' for c in columns)
    cursor = connection.execute(f'SELECT {query} FROM "{table}"')
    writer = None
    writer_schema = None
    max_chunk_before = 0.0
    max_chunk_after = 0.0
    total_rows = 0
    first_csv_chunk = True

    with gzip.open(csv_path, "wt", encoding="utf-8", newline="") as csv_stream:
        try:
            while True:
                rows = cursor.fetchmany(chunksize)
                if not rows:
                    break
                frame = pd.DataFrame.from_records(rows, columns=columns)
                frame, memory_before, memory_after = downcast_chunk(
                    frame, type_map, category_columns, date_columns
                )
                max_chunk_before = max(max_chunk_before, memory_before)
                max_chunk_after = max(max_chunk_after, memory_after)

                # Категории сохраняем как строки в Arrow: Parquet сам применяет dictionary encoding.
                export_frame = frame.copy()
                for column in category_columns:
                    if column in export_frame.columns:
                        export_frame[column] = export_frame[column].astype("string")
                if write_parquet:
                    table_arrow = pa.Table.from_pandas(export_frame, preserve_index=False)
                    if writer is None:
                        writer_schema = table_arrow.schema
                        writer = pq.ParquetWriter(parquet_path, writer_schema, compression="zstd")
                    else:
                        table_arrow = table_arrow.cast(writer_schema, safe=False)
                    writer.write_table(table_arrow)

                frame.to_csv(csv_stream, index=False, header=first_csv_chunk)
                first_csv_chunk = False
                total_rows += len(frame)
        finally:
            if writer is not None:
                writer.close()

    if total_rows == 0:
        raise ValueError("После обработки не осталось строк для экспорта.")

    max_chunk_saving = (
        (max_chunk_before - max_chunk_after) / max_chunk_before * 100
        if max_chunk_before > 0 else 0.0
    )
    report["export"] = {
        "rows_written": total_rows,
        "input_size_mb": round(Path(input_path).stat().st_size / (1024 ** 2), 3),
        "parquet_file": str(parquet_path) if write_parquet else None,
        "csv_gz_file": str(csv_path),
        "max_chunk_dataframe_memory_before_downcast_mb": round(max_chunk_before, 3),
        "max_chunk_dataframe_memory_after_downcast_mb": round(max_chunk_after, 3),
        "max_chunk_dataframe_memory_saving_percent": round(max_chunk_saving, 2),
        "parquet_compression": "zstd",
        "text_dictionary_encoding": True,
        "parquet_size_mb": round(parquet_path.stat().st_size / (1024 ** 2), 3) if write_parquet and parquet_path.exists() else None,
        "csv_gz_size_mb": round(csv_path.stat().st_size / (1024 ** 2), 3),
    }
    report["output_files"] = [str(csv_path)] + ([str(parquet_path)] if write_parquet else [])
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    report["report_file"] = str(report_path)
    return report
