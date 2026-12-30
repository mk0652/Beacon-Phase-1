"""Excel export of the reported results."""
import io

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter


def _safe(v):
    if isinstance(v, str) and v[:1] in "=+-@":
        return "'" + v          # text from files must never run as a formula
    if isinstance(v, (list, dict)):
        return str(v)
    return v


def workbook(sheets: list[tuple[str, pd.DataFrame]]) -> bytes:
    wb = Workbook(); wb.remove(wb.active)
    for name, df in sheets:
        ws = wb.create_sheet(name[:31])
        ws.append([str(c) for c in df.columns])
        for r in df.itertuples(index=False):
            ws.append([None if (not isinstance(v, (str, list, dict)) and pd.isna(v)) else _safe(v) for v in r])
        for c in ws[1]:
            c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="1E2742")
        ws.freeze_panes = "A2"
        for i, c in enumerate(df.columns, 1):
            w = max([len(str(c)), *[len(f"{v:.2f}" if isinstance(v, float) else str(v)) for v in df.iloc[:200, i - 1]]] or [8])
            ws.column_dimensions[get_column_letter(i)].width = min(w + 3, 60)
            for cell in ws[get_column_letter(i)][1:]:
                if isinstance(cell.value, float):
                    cell.number_format = "#,##0.00" if abs(cell.value) < 1000 else "#,##0"
    b = io.BytesIO(); wb.save(b); return b.getvalue()
