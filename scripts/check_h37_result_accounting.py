"""Small independent window-result closure; does not repeat the large raw audit."""
from __future__ import annotations

from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_h33_live_gate import digest, save_new, stamp


def main() -> None:
    output = ROOT / "outputs/behavior_signal_summary/dbh_h37/result_accounting_v1"
    output.mkdir(parents=True, exist_ok=False)
    save_new(output / "registration.json", {"registered_utc": stamp(), "source_sha": digest(Path(__file__)),
                                           "new_traffic_or_fit_authorized": False})
    failures, checks, rows = [], 0, []

    def check(name: str, valid: bool) -> None:
        nonlocal checks
        checks += 1
        if not valid:
            failures.append(name)

    for stage, seeds in (("live_smoke", [37100]), ("validation", [37101, 37102])):
        root = ROOT / f"outputs/behavior_signal_summary/dbh_h37/{stage}_v1"
        reg = json.loads((root / "registration.json").read_text())
        controller = json.loads((root / "controller_result.json").read_text())
        check("planned_seeds", controller["seeds"] == seeds and controller["completed_audits"] == len(seeds))
        for group in ("hashes", "protected_hashes", "library_hashes", "runtime_hashes"):
            for name, sha in reg[group].items():
                check("original_sha:" + name, digest(Path(name) if name.startswith("/") else ROOT / name) == sha)
        for seed in seeds:
            audit = json.loads((root / f"independent_audit_{seed}.json").read_text())
            runtime = root / "runtime_receipts" / str(seed)
            meta = json.loads((runtime / "metadata.json").read_text())
            raw_result = json.loads((runtime / "result.json").read_text())
            for name, sha in json.loads((root / f"sync_manifest_{seed}.json").read_text())["hashes"].items():
                check("unchanged_receipt:" + name, digest(ROOT / name) == sha)
            counts, nodes = Counter(), set()
            with gzip.open(runtime / "windows.jsonl.gz", "rt") as windows, gzip.open(runtime / "window_results.jsonl.gz", "rt") as labels:
                for line in windows:
                    window, label = json.loads(line), json.loads(labels.readline())
                    check("prospective10s_window_end", label["decision"] == window["decision"] and label["time"] == window["time"] + 10.)
                    for c in window["certificates"]:
                        if not c["eligible"]:
                            continue
                        counts["eligible_node_windows"] += 1
                        protected = any(e["node"] == c["node"] and meta["greens"][c["node"]][c["phase"]][e["index"]] == "G"
                                        for e in label["crossings"])
                        for arm, name in enumerate(("physical", "individual", "permutation")):
                            certificate = c["no_protected_discharge"][arm]
                            counts[name + "_certificates"] += certificate
                            counts[name + "_false"] += certificate and protected
                        for arm, name in ((1, "individual"), (2, "permutation")):
                            new = c["no_protected_discharge"][arm] and not c["no_protected_discharge"][0] and not protected
                            counts[name + "_additional_correct"] += new
                            if arm == 1 and new:
                                nodes.add(c["node"])
                    counts["windows"] += 1
                check("no_extra_results", not labels.readline())
            for name, count in counts.items():
                check("explicit_window_count:" + name, audit["counts"][name] == count)
            check("additional_nodes", audit["additional_nodes"] == len(nodes))
            check("complete_native_qualification", audit["status"] == "PASS" and audit["checks_failed"] == 0
                  and raw_result["ticks"] == reg["settings"]["seconds"] * 2 and raw_result["status"] == "RAW_COMPLETED_AUDIT_PENDING")
            passed = counts["individual_additional_correct"] >= 10 and len(nodes) >= 4 and \
                     counts["individual_additional_correct"] > counts["permutation_additional_correct"]
            check("no_false_individual", counts["physical_false"] == counts["individual_false"] == 0)
            row = {"seed": seed, "stage": stage, "ticks": raw_result["ticks"], "eligible_node_windows": counts["eligible_node_windows"],
                   "individual_additional_correct": counts["individual_additional_correct"],
                   "permutation_additional_correct": counts["permutation_additional_correct"], "additional_nodes": len(nodes),
                   "additional_window_share_percent_not_control_gain": counts["individual_additional_correct"] / counts["eligible_node_windows"] * 100.,
                   "prospective_full_gate_pass": passed if stage == "validation" else "NOT_APPLICABLE_SMOKE",
                   "qualification": audit["status"], "simulation_wall_seconds": raw_result["wall_seconds"],
                   "audit_wall_seconds": audit["wall_seconds"]}
            rows.append(row)
        if stage == "validation":
            full_pass = all(r["prospective_full_gate_pass"] for r in rows if r["stage"] == "validation")
            check("original_gate_decision_rebuilt", controller["status"] == (
                "SHADOW_LEVERAGE_PASS_REQUIRES_SEPARATE_ACTION_VALUE_REGISTRATION" if full_pass else "FAIL_REGISTERED_ACTION_LEVERAGE_GATE"))
    with (output / "per_seed_summary.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {"status": "PASS" if not failures else "FAIL", "checks": checks, "failures": failures, "per_seed": rows,
              "original_candidate_decision": "FAIL_REGISTERED_ACTION_LEVERAGE_GATE", "no_new_traffic_or_fit": True,
              "control_gain_established": False, "finished_utc": stamp()}
    save_new(output / "result.json", result)
    print(json.dumps(result))
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
