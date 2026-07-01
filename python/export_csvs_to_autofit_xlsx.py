#!/usr/bin/env python
"""Create Excel copies of generated CSV files with readable column headers."""

from __future__ import annotations

import csv
import re
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = ROOT / "outputs/rag_evaluation_full"
COMBINED_XLSX = SOURCE_ROOT / "all_csv_tables_autofit.xlsx"


HEADER_FILL = PatternFill("solid", fgColor="D9EAF7")
HEADER_FONT = Font(bold=True)


def sheet_name_for(path: Path, used: set[str]) -> str:
    rel = path.relative_to(SOURCE_ROOT).with_suffix("")
    name = re.sub(r"[^A-Za-z0-9_]+", "_", "_".join(rel.parts))
    name = re.sub(r"_+", "_", name).strip("_") or "table"
    name = name[:31]
    base = name
    index = 2
    while name in used:
        suffix = f"_{index}"
        name = f"{base[:31 - len(suffix)]}{suffix}"
        index += 1
    used.add(name)
    return name


def read_csv_rows(path: Path) -> list[list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return [row for row in csv.reader(f)]


def display_width(text: object) -> int:
    value = "" if text is None else str(text)
    width = 0
    for char in value:
        width += 2 if ord(char) > 127 else 1
    return width


def add_rows(ws, rows: list[list[str]]) -> None:
    for row in rows:
        ws.append(row)


def style_sheet(ws, rows: list[list[str]]) -> None:
    if not rows:
        return

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    for cell in ws[1]:
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=False)

    max_cols = max(len(row) for row in rows)
    sample_rows = rows[: min(len(rows), 1000)]
    for col_idx in range(1, max_cols + 1):
        header = rows[0][col_idx - 1] if col_idx <= len(rows[0]) else ""
        header_width = display_width(header) + 3
        sample_width = header_width
        for row in sample_rows[1:]:
            if col_idx <= len(row):
                sample_width = max(sample_width, min(display_width(row[col_idx - 1]) + 2, 60))
        width = min(max(header_width, sample_width, 10), 70)
        ws.column_dimensions[get_column_letter(col_idx)].width = width

    ws.row_dimensions[1].height = 30


def write_single_xlsx(csv_path: Path, rows: list[list[str]]) -> Path:
    workbook = Workbook()
    ws = workbook.active
    ws.title = "table"
    add_rows(ws, rows)
    style_sheet(ws, rows)
    out_path = csv_path.with_suffix(".xlsx")
    workbook.save(out_path)
    return out_path


def main() -> None:
    csv_paths = sorted(SOURCE_ROOT.rglob("*.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No CSV files found under {SOURCE_ROOT}")

    combined = Workbook()
    combined.remove(combined.active)
    used_sheet_names: set[str] = set()
    created: list[Path] = []

    for csv_path in csv_paths:
        rows = read_csv_rows(csv_path)
        created.append(write_single_xlsx(csv_path, rows))

        ws = combined.create_sheet(sheet_name_for(csv_path, used_sheet_names))
        add_rows(ws, rows)
        style_sheet(ws, rows)

    combined.save(COMBINED_XLSX)
    print(f"csv_files={len(csv_paths)}")
    print(f"combined_xlsx={COMBINED_XLSX}")
    for path in created:
        print(f"xlsx={path}")


if __name__ == "__main__":
    main()
