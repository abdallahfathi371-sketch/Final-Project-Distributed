"""Run pytest and save a machine-readable test summary for the report."""
import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent
class SummaryPlugin:
    def __init__(self): self.summary = {}
    def pytest_sessionfinish(self, session, exitstatus):
        tr = session.config.pluginmanager.get_plugin("terminalreporter")
        if tr:
            stats = tr.stats
            self.summary = {k: len(stats.get(k, [])) for k in ["passed", "failed", "skipped", "error", "xfailed", "xpassed"]}
            self.summary["exit_status"] = int(exitstatus)
            self.summary["overall"] = "PASS" if exitstatus == 0 else "FAIL"

if __name__ == "__main__":
    plugin = SummaryPlugin()
    code = pytest.main([str(ROOT / "tests"), "-v"], plugins=[plugin])
    out = ROOT / "results" / "test_summary.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(plugin.summary or {"exit_status": int(code), "overall": "FAIL"}, indent=2), encoding="utf-8")
    print(f"Test summary saved to {out}")
    raise SystemExit(code)
