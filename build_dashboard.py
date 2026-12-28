"""Build a portable HTML dashboard from the aggregate audit JSON (no model execution)."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
data=json.loads((ROOT/"results/audit.json").read_text())
template=(ROOT/"dashboard.template.html").read_text()
encoded=json.dumps(data,ensure_ascii=False).replace("<","\\u003c")
(ROOT/"demo/index.html").write_text(template.replace("__REPORT_JSON__",encoded),encoding="utf-8")
