"""Regenerates graphs_nb.py from the notebook: code cells with graph definitions are copied verbatim; only
print/display/plot statements are dropped and Windows-only paths become env-configurable.
Usage (from web/):  python -m aihr_core.extract_graphs ../labs/Lab10_ML-HW15_langgraph_aihr.ipynb"""
import ast
import json
import re
import sys
from pathlib import Path

CELLS = [6, 8, 15, 21, 23, 25, 27, 32, 46, 51, 56, 59, 64]
HEADER = Path(__file__).with_name("graphs_nb_header.py")


def main(nb_path: str) -> None:
    nb = json.load(open(nb_path, encoding="utf-8"))
    C = ["".join(c["source"]) for c in nb["cells"]]
    out = [HEADER.read_text(encoding="utf-8") % CELLS]
    drop_assign = re.compile(r"^(drawable|flat|orchestrator)\s*=")
    for i in CELLS:
        src = C[i]
        out.append(f"\n# ======================= notebook cell {i} =======================")
        for n in ast.parse(src).body:
            seg = ast.get_source_segment(src, n)
            if isinstance(n, ast.For):
                continue
            if isinstance(n, (ast.Import, ast.ImportFrom)) and "IPython" in seg:
                continue
            if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call):
                f = n.value.func
                name = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else "")
                if name in ("print", "display", "show", "show_raw_graph", "show_annotated_graph"):
                    continue
            if isinstance(n, ast.Assign) and drop_assign.match(seg):
                continue
            seg = seg.replace('r"C:\\Program Files\\LibreOffice\\program\\soffice.exe"', "SOFFICE_BIN")
            seg = seg.replace('REPORT_DIR = Path(r"W:\\mo3_work\\reports_tz")',
                              'REPORT_DIR = Path(os.environ.get("AIHR_REPORT_DIR", str(Path(tempfile.gettempdir()) / "aihr_reports")))')
            seg = seg.replace('GRAPH_PNG_DIR = Path(r"W:\\mo3_work")',
                              'GRAPH_PNG_DIR = Path(os.environ.get("AIHR_GRAPH_DIR", tempfile.gettempdir()))')
            out.append(seg)
    Path(__file__).with_name("graphs_nb.py").write_text("\n\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[2] / "labs" / "Lab10_ML-HW15_langgraph_aihr.ipynb"))
