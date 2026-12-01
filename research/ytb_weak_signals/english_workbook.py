"""Remove Vietnamese from a finished workbook: drop the Vietnamese-text columns, clean every other text cell.

    uv run python research/ytb_weak_signals/english_workbook.py IN.xlsx OUT.xlsx
"""
import sys
from pathlib import Path

from openpyxl import load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parent))
from english_only import to_english  # noqa: E402

wb = load_workbook(sys.argv[1])
for ws in wb.worksheets:
    vi_cols = [c.column for c in ws[1] if isinstance(c.value, str) and "vietnamese" in c.value.lower()]
    for col in sorted(vi_cols, reverse=True):
        ws.delete_cols(col)
    for row in ws.iter_rows():
        for c in row:
            if isinstance(c.value, str) and not c.value.startswith("="):
                v = c.value.replace("'Cùng nông dân ra đồng'", "'Farmers to the Field'")
                c.value = to_english(v) if v != c.value or any(ord(ch) > 127 for ch in v) else v
    if ws.auto_filter.ref and ws.max_column:
        from openpyxl.utils import get_column_letter
        ws.auto_filter.ref = f"A1:{get_column_letter(ws.max_column)}{ws.max_row}"
wb.save(sys.argv[2])
