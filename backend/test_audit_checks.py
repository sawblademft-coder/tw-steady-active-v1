"""
V1.0 自動化稽核驗收測試 (test_audit_checks.py)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.config import RESULTS_DIR


def run_all_audit_tests():
    res = json.loads((RESULTS_DIR / "v1_results.json").read_text(encoding="utf-8"))
    man = json.loads((RESULTS_DIR / "source_manifest.json").read_text(encoding="utf-8"))

    assert res["version"] == man["version"] == "v1.0-STEADY-ACTIVE"
    assert res["sha256"] == man["sha256"] and len(res["sha256"]) == 64
    print("[PASS] 1. Version & SHA-256 sync verified:", res["sha256"][:12])

    for k in ["A", "B", "C", "D"]:
        assert k in res["ablation_5y"]
        assert res["ablation_5y"][k]["metrics"]["final_equity"] > 0
    print("[PASS] 2. 5Y 4-strategy ablation (A/B/C/D) verified")

    trs = res["ablation_5y"]["D"]["trades"]
    assert len(trs) > 0 and all(t["entry_date"] <= t["exit_date"] for t in trs)
    print(f"[PASS] 3. D-strategy trades verified ({len(trs)} trades)")

    st = res["stress_tests"]
    assert len(st) == 3 and st[0]["total_return_pct"] >= st[1]["total_return_pct"] >= st[2]["total_return_pct"]
    print("[PASS] 4. Slippage stress test monotonicity verified (0.05% / 0.10% / 0.20%)")

    assert len(res["sensitivity"]) >= 7
    assert res["d_10y"]["metrics"]["final_equity"] > 0
    print("[PASS] 5. Parameter sensitivity & 10Y D-strategy verified")
    print("ALL 5 V1.0 AUDIT TESTS PASSED!")


if __name__ == "__main__":
    run_all_audit_tests()
