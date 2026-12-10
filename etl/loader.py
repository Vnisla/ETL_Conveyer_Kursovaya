"""Потоковые загрузчики CSV и XLSX. Все значения на входе нормализуются в строки."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterator, Optional

import pandas as pd
from openpyxl import load_workbook


def _python_value(value):
    if value is None:
        return None
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat(sep=" ")
        except TypeError:
            return value.isoformat()
    if isinstance(value, bool):
        return "True" if value else "False"
    return str(value)


def detect_csv_settings(path: Path):
    """Определяет кодировку и разделитель по небольшому фрагменту файла."""
    with path.open("rb") as stream:
        raw = stream.read(128 * 1024)
    try:
        sample = raw.decode("utf-8-sig")
        encoding = "utf-8-sig"
    except UnicodeDecodeError:
        sample = raw.decode("cp1251")
        encoding = "cp1251"

    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delimiter = dialect.delimiter
    except csv.Error:
        first_line = sample.splitlines()[0] if sample.splitlines() else ""
        delimiter = ";" if first_line.count(";") > first_line.count(",") else ","
    return encoding, delimiter


def iter_csv_chunks(path: str | Path, chunksize: int = 100_000) -> Iterator[pd.DataFrame]:
    path = Path(path)
    encoding, delimiter = detect_csv_settings(path)
    reader = pd.read_csv(
        path,
        sep=delimiter,
        encoding=encoding,
        dtype="string",
        chunksize=chunksize,
        keep_default_na=True,
        na_values=[""],
        low_memory=False,
        on_bad_lines="error",
    )
    for chunk in reader:
        chunk.columns = [str(c).strip() for c in chunk.columns]
        if chunk.columns.duplicated().any():
            duplicates = chunk.columns[chunk.columns.duplicated()].tolist()
            raise ValueError(f"В CSV обнаружены повторяющиеся имена столбцов: {duplicates}")
        chunk = chunk.astype("object").where(pd.notna(chunk), None)
        yield chunk


def iter_xlsx_chunks(
    path: str | Path,
    chunksize: int = 100_000,
    sheet_name: Optional[str] = None,
) -> Iterator[pd.DataFrame]:
    """Читает XLSX в read_only режиме, не загружая лист целиком в память."""
    path = Path(path)
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        if sheet_name:
            if sheet_name not in workbook.sheetnames:
                raise ValueError(
                    f"Лист '{sheet_name}' не найден. Доступные листы: {workbook.sheetnames}"
                )
            worksheet = workbook[sheet_name]
        else:
            worksheet = workbook[workbook.sheetnames[0]]

        rows = worksheet.iter_rows(values_only=True)
        try:
            header_row = next(rows)
        except StopIteration:
            raise ValueError("XLSX-файл не содержит строк.")

        headers = [str(v).strip() if v is not None else f"column_{i+1}" for i, v in enumerate(header_row)]
        if len(set(headers)) != len(headers):
            raise ValueError("В XLSX обнаружены повторяющиеся или пустые имена столбцов.")

        buffer = []
        for row in rows:
            values = [_python_value(v) for v in row[:len(headers)]]
            if len(values) < len(headers):
                values.extend([None] * (len(headers) - len(values)))
            if all(v is None or v == "" for v in values):
                continue
            buffer.append(values)
            if len(buffer) >= chunksize:
                yield pd.DataFrame(buffer, columns=headers, dtype=object)
                buffer.clear()
        if buffer:
            yield pd.DataFrame(buffer, columns=headers, dtype=object)
    finally:
        workbook.close()


def iter_input_chunks(
    file_path: str | Path,
    chunksize: int = 100_000,
    sheet_name: Optional[str] = None,
):
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Входной файл не найден: {path}")
    suffix = path.suffix.lower()
    if suffix == ".csv":
        yield from iter_csv_chunks(path, chunksize)
    elif suffix == ".xlsx":
        yield from iter_xlsx_chunks(path, chunksize, sheet_name)
    else:
        raise ValueError("Поддерживаются только файлы CSV и XLSX.")
