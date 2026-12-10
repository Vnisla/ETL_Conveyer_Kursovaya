"""Оркестрация полного дискового ETL-конвейера для CSV и XLSX."""
from __future__ import annotations

import json
import shutil
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd

from .loader import iter_input_chunks
from .sqlite_store import SQLiteStore
from .completeness import process_completeness
from .deduplication import deduplicate_on_disk
from .correlation import remove_correlated_features_on_disk
from .downcasting import profile_output_types
from .exporter import export_stream
from .monitoring import MemoryMonitor

DEFAULT_PROTECTED_COLUMNS = ["area", "revenue", "expenditure", "employees_count"]


def _update_numeric_profile(frame, totals, valid):
    for column in frame.columns:
        series = frame[column]
        nonempty = series.notna() & (series.astype("string").str.strip() != "")
        count = int(nonempty.sum())
        if count == 0:
            continue
        numbers = pd.to_numeric(series[nonempty], errors="coerce")
        good = numbers.notna()
        totals[column] += count
        valid[column] += int(good.sum())


def run_pipeline(
    input_path,
    output_dir,
    threshold=0.70,
    eps=0.001,
    target=None,
    exclude=None,
    chunksize=100_000,
    sheet_name=None,
    temp_dir=None,
    write_parquet=True,
    keep_temp_on_error=False,
):
    input_path = Path(input_path).resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Входной файл не найден: {input_path}")
    if input_path.suffix.lower() not in {".csv", ".xlsx"}:
        raise ValueError("Поддерживаются только файлы CSV и XLSX.")
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(temp_dir).resolve() if temp_dir else output_dir / ".etl_temp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    exclude = list(exclude or [])

    if chunksize <= 0:
        raise ValueError("Размер чанка должен быть положительным.")
    if not 0 < threshold <= 1:
        raise ValueError("Порог пропусков должен быть в диапазоне (0; 1].")
    if eps < 0:
        raise ValueError("Параметр eps не может быть отрицательным.")

    run_stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{time.time_ns() % 1_000_000_000:09d}"
    database_path = temp_dir / f"etl_work_{run_stamp}_{input_path.stem}.sqlite"
    store = SQLiteStore(database_path)
    monitor = MemoryMonitor().start()
    start_time = time.perf_counter()
    stage_times = {}
    numeric_totals = defaultdict(int)
    numeric_valid = defaultdict(int)
    total_rows = 0
    columns = None
    success = False

    try:
        print("=" * 68)
        print("АВТОМАТИЗИРОВАННЫЙ ETL-КОНВЕЙЕР — ПОТОКОВАЯ ОБРАБОТКА")
        print("=" * 68)
        print(f"Источник: {input_path}")
        print(f"Формат: {input_path.suffix.lower()}")
        print(f"Размер чанка: {chunksize:,} строк")
        print(f"Промежуточная БД: {database_path}")
        sqlite_diag = store.diagnostics()
        print(
            "SQLite: page_size={page_size_bytes} байт; "
            "max_page_count={max_page_count:,}; temp={sqlite_temp_dir}".format(**sqlite_diag)
        )
        input_size_bytes = input_path.stat().st_size
        free_disk_bytes = shutil.disk_usage(temp_dir).free
        disk_warning = free_disk_bytes < input_size_bytes * 2
        print(f"Свободно на диске временного хранилища: {free_disk_bytes / (1024 ** 3):.1f} ГБ")
        if disk_warning:
            print("ВНИМАНИЕ: свободного места меньше двух размеров исходного файла; проверьте место для временной БД и сортировок.")

        # EXTRACT: вход читается частями, строки сразу уходят в дисковую БД.
        stage_start = time.perf_counter()
        print("\n[1/7] EXTRACT — потоковая загрузка")
        for part_number, frame in enumerate(
            iter_input_chunks(input_path, chunksize=chunksize, sheet_name=sheet_name),
            start=1,
        ):
            if columns is None:
                columns = list(frame.columns)
                store.create_raw_table(columns)
            elif list(frame.columns) != columns:
                raise ValueError("Структура входных столбцов изменилась между блоками.")
            _update_numeric_profile(frame, numeric_totals, numeric_valid)
            store.insert_frame(frame)
            total_rows += len(frame)
            store.commit()
            if part_number == 1 or part_number % 10 == 0:
                print(f"  Прочитано блоков: {part_number}; строк: {total_rows:,}")

        if total_rows == 0 or not columns:
            raise ValueError("Входной файл не содержит строк данных.")
        stage_times["extract_sec"] = round(time.perf_counter() - stage_start, 3)
        numeric_columns = [
            c for c in columns
            if numeric_totals[c] > 0 and numeric_valid[c] == numeric_totals[c]
        ]
        print(f"  Всего строк: {total_rows:,}; столбцов: {len(columns)}")
        print(f"  Числовые столбцы, подтверждённые по всему файлу: {len(numeric_columns)}")

        # TRANSFORM 1: полнота. Медиана/мода вычисляются глобально по всей БД.
        stage_start = time.perf_counter()
        print("\n[2/7] TRANSFORM — анализ полноты и заполнение пропусков")
        protected_for_completeness = [c for c in DEFAULT_PROTECTED_COLUMNS if c in columns]
        protected_for_completeness.extend(c for c in exclude if c not in protected_for_completeness)
        if target is not None and target not in protected_for_completeness:
            protected_for_completeness.append(target)
        completeness_report, clean_columns = process_completeness(
            store.connection,
            columns,
            total_rows,
            numeric_columns,
            threshold=threshold,
            protected_columns=protected_for_completeness,
        )
        stage_times["completeness_sec"] = round(time.perf_counter() - stage_start, 3)
        # После формирования clean_data исходная staging-таблица больше не нужна.
        store.connection.execute("DROP TABLE raw_data")
        store.commit()
        print(f"  Удалено столбцов: {len(completeness_report['removed_columns'])}")
        print(f"  Заполнено ячеек: {completeness_report['total_filled_cells']:,}")

        # TRANSFORM 2: точные и приближённые дубликаты между всеми чанками.
        stage_start = time.perf_counter()
        print("\n[3/7] TRANSFORM — глобальная дедупликация")
        dedup_stats = deduplicate_on_disk(
            store.connection,
            clean_columns,
            numeric_columns,
            eps=eps,
        )
        stage_times["deduplication_sec"] = round(time.perf_counter() - stage_start, 3)
        # Сохраняем только результат дедупликации, освобождая страницы БД для следующих стадий.
        store.connection.execute("DROP TABLE clean_data")
        store.connection.execute("DROP TABLE IF EXISTS exact_data")
        store.commit()
        print(f"  Точных дубликатов удалено: {dedup_stats['exact_duplicates_removed']:,}")
        print(f"  Приближённых записей объединено: {dedup_stats['fuzzy_duplicates_merged']:,}")

        # TRANSFORM 3: потоковые парные статистики корреляции.
        stage_start = time.perf_counter()
        print("\n[4/7] TRANSFORM — корреляционный анализ")
        effective_target = target if target is not None else (clean_columns[-1] if clean_columns else None)
        correlation_removed, final_columns, correlation_report = remove_correlated_features_on_disk(
            store.connection,
            "fuzzy_data",
            clean_columns,
            numeric_columns,
            target=effective_target,
            exclude=exclude,
            threshold=0.95,
        )
        stage_times["correlation_sec"] = round(time.perf_counter() - stage_start, 3)
        store.connection.execute("DROP TABLE IF EXISTS fuzzy_data")
        store.commit()
        print(f"  Удалено коррелирующих признаков: {len(correlation_removed)}")

        # TRANSFORM 4: выбор единых типов по глобальному диапазону/точности.
        stage_start = time.perf_counter()
        print("\n[5/7] TRANSFORM — анализ типов и downcasting")
        final_numeric = [c for c in numeric_columns if c in final_columns]
        type_map, category_columns, date_columns = profile_output_types(
            store.connection,
            "final_data",
            final_columns,
            final_numeric,
        )
        stage_times["type_profiling_sec"] = round(time.perf_counter() - stage_start, 3)
        print(f"  Числовые типы: {sum(v.lower().startswith(('int', 'float')) for v in type_map.values())}")
        print(f"  Категориальные столбцы: {len(category_columns)}")
        print(f"  Даты распознаны: {len(date_columns)}")

        # LOAD: потоковый экспорт из финальной таблицы.
        stage_start = time.perf_counter()
        print("\n[6/7] LOAD — потоковый экспорт")
        final_rows = int(store.connection.execute("SELECT COUNT(*) FROM final_data").fetchone()[0])
        report = {
            "project": "Automated ETL pipeline",
            "input_file": str(input_path),
            "input_format": input_path.suffix.lower().lstrip("."),
            "input_rows": total_rows,
            "input_columns": len(columns),
            "final_rows": final_rows,
            "final_columns": len(final_columns),
            "initial_shape": [total_rows, len(columns)],
            "final_shape": [final_rows, len(final_columns)],
            "parameters": {
                "threshold": threshold,
                "epsilon": eps,
                "target": effective_target,
                "exclude": exclude,
                "protected_from_completeness": protected_for_completeness,
                "chunksize": chunksize,
                "sheet_name": sheet_name,
            },
            "numeric_columns": numeric_columns,
            "completeness": completeness_report,
            "deduplication": dedup_stats,
            "correlation": {
                **correlation_report,
                "removed_features": correlation_removed,
            },
            "type_optimization": {
                "selected_types": type_map,
                "category_columns_dictionary_encoded": category_columns,
                "date_columns": date_columns,
                "float32_tolerance": 1e-5,
            },
            "memory_measurement": {
                "method": "psutil process RSS sampled every 0.25 seconds; DataFrame memory_usage(deep=True) measured for each output chunk",
                "note": "RSS is process resident memory, not the sum of all rows; chunk DataFrame values are maximum per-block measurements.",
            },
            "quality_scope": {
                "automated": ["completeness", "exact_uniqueness", "epsilon_similarity", "numeric_correlation", "type_range_and_precision"],
                "not_automatically_verified": ["measurement_accuracy_against_real_world", "semantic_consistency", "domain_specific_valid_ranges"],
            },
            "temporary_storage": "SQLite disk database; source file is not modified",
            "disk_space": {
                "temp_drive_free_gb_at_start": round(free_disk_bytes / (1024 ** 3), 2),
                "input_file_size_gb": round(input_size_bytes / (1024 ** 3), 2),
                "warning_less_than_two_input_sizes_free": disk_warning,
            },
        }
        export_report = export_stream(
            store.connection,
            "final_data",
            final_columns,
            output_dir,
            input_path,
            type_map,
            category_columns,
            date_columns,
            chunksize,
            report,
            write_parquet=write_parquet,
        )
        stage_times["export_sec"] = round(time.perf_counter() - stage_start, 3)
        stage_times["total_sec"] = round(time.perf_counter() - start_time, 3)
        rss_peak_mb = monitor.stop()
        export_report["stage_times_sec"] = stage_times
        export_report["memory_measurement"]["peak_process_rss_mb"] = round(rss_peak_mb, 2)
        database_bytes = sum(
            Path(str(database_path) + suffix).stat().st_size
            for suffix in ("", "-wal", "-shm")
            if Path(str(database_path) + suffix).exists()
        )
        export_report["memory_measurement"]["sqlite_database_size_mb_before_cleanup"] = round(
            database_bytes / (1024 ** 2), 2
        )
        report_path = Path(export_report["report_file"])
        report_path.write_text(json.dumps(export_report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        print(f"\n[7/7] DONE — обработка завершена")
        print(f"  Итоговая таблица: {final_rows:,} строк × {len(final_columns)} столбцов")
        print(f"  Пиковая RSS-память процесса: {rss_peak_mb:.2f} МБ")
        print(f"  Время выполнения: {stage_times['total_sec']:.2f} с")
        print(f"  JSON-отчёт: {report_path}")
        success = True
        return export_report
    except Exception as error:
        if "full" in str(error).lower() or "disk" in str(error).lower():
            try:
                details = store.diagnostics()
            except Exception:
                details = {"diagnostics": "unavailable"}
            raise RuntimeError(
                f"Ошибка дискового хранилища SQLite: {error}. "
                f"Диагностика: {json.dumps(details, ensure_ascii=False)}"
            ) from error
        raise
    finally:
        try:
            store.close()
        except Exception:
            pass
        if not success:
            monitor.stop()
        if success or not keep_temp_on_error:
            for suffix in ("", "-wal", "-shm"):
                candidate = Path(str(database_path) + suffix)
                try:
                    candidate.unlink(missing_ok=True)
                except OSError:
                    pass
            try:
                if temp_dir.exists() and not any(temp_dir.iterdir()):
                    temp_dir.rmdir()
            except OSError:
                pass
