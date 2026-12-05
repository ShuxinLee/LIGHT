from __future__ import annotations

import argparse
import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CandidateSpec:
    hypothesis_id: str
    hypothesis_name: str
    candidate_method: str
    baseline_method: str
    screening_path: str
    screening_episodes: int
    screening_seeds: str
    confirmation_path: str = ""
    confirmation_status_path: str = ""
    confirmation_episodes: int | None = None
    confirmation_seeds: str = ""


CANDIDATES = (
    CandidateSpec(
        "H1",
        "advanced_traffic_state",
        "PPO-ATS",
        "PPO-LC",
        "outputs/behavior_signal_summary/dbh_redesign_v2_screening_50ep/screening_decision.csv",
        50,
        "51/52/53",
    ),
    CandidateSpec(
        "H2",
        "reliability_aware_film_on_advanced_state",
        "DBH-FiLM-PPO",
        "PPO-LC",
        "outputs/behavior_signal_summary/dbh_redesign_v2_screening_50ep/screening_decision.csv",
        50,
        "51/52/53",
    ),
    CandidateSpec(
        "H3",
        "behavior_conditioned_residual_experts",
        "DBH-Experts-PPO",
        "PPO-LC",
        "outputs/behavior_signal_summary/dbh_redesign_v2_screening_50ep/screening_decision.csv",
        50,
        "51/52/53",
    ),
    CandidateSpec(
        "H4",
        "parameter_sharing",
        "Shared-PPO-LC",
        "PPO-LC",
        "outputs/behavior_signal_summary/dbh_redesign_h4_screening_50ep/screening_decision.csv",
        50,
        "91/92/93",
        "outputs/behavior_signal_summary/dbh_redesign_h4_confirmation_200ep/confirmation_decision.csv",
        "outputs/behavior_signal_summary/dbh_redesign_h4_confirmation_200ep/run_status.csv",
        200,
        "101/102/103",
    ),
    CandidateSpec(
        "H5",
        "reliability_aware_film_on_frozen_ppo_state",
        "DBH-LC-FiLM-PPO",
        "PPO-LC",
        "outputs/behavior_signal_summary/dbh_redesign_h5_screening_50ep/screening_decision.csv",
        50,
        "71/72/73",
        "outputs/behavior_signal_summary/dbh_redesign_h5_confirmation_200ep/confirmation_decision.csv",
        "outputs/behavior_signal_summary/dbh_redesign_h5_confirmation_200ep/run_status.csv",
        200,
        "81/82/83",
    ),
    CandidateSpec(
        "H6",
        "behavior_conditioned_parameter_sharing",
        "Shared-DBH-FiLM-PPO",
        "Shared-PPO-LC",
        "outputs/behavior_signal_summary/dbh_redesign_h6_screening_50ep/screening_decision.csv",
        50,
        "111/112/113",
        "outputs/behavior_signal_summary/dbh_redesign_h6_confirmation_200ep/confirmation_decision.csv",
        "outputs/behavior_signal_summary/dbh_redesign_h6_confirmation_200ep/run_status.csv",
        200,
        "121/122/123",
    ),
    CandidateSpec(
        "H7",
        "behavior_conditioned_logit_residual",
        "Shared-DBH-LogitResidual-PPO",
        "Shared-PPO-LC",
        "outputs/behavior_signal_summary/dbh_redesign_h7_screening_50ep/screening_decision.csv",
        50,
        "131/132/133",
    ),
    CandidateSpec(
        "H8",
        "critic_only_behavior_conditioning",
        "Shared-DBH-Critic-FiLM-PPO",
        "Shared-PPO-LC",
        "outputs/behavior_signal_summary/dbh_redesign_h8_screening_50ep/screening_decision.csv",
        50,
        "151/152/153",
    ),
    CandidateSpec(
        "H9",
        "synchronized_online_behavior_support",
        "Shared-DBH-OnlineVType-FiLM-PPO",
        "Shared-PPO-LC",
        "outputs/behavior_signal_summary/dbh_redesign_h9_screening_50ep/decision.csv",
        50,
        "171/172/173",
        "outputs/behavior_signal_summary/dbh_redesign_h9_confirmation_200ep/decision.csv",
        "outputs/behavior_signal_summary/dbh_redesign_h9_confirmation_200ep/run_status.csv",
        200,
        "181/182/183",
    ),
    CandidateSpec(
        "H10",
        "phase_structured_pressure_residual",
        "Shared-PressureResidual-PPO",
        "Shared-PPO-LC",
        "outputs/behavior_signal_summary/dbh_redesign_h10_screening_50ep/decision.csv",
        50,
        "191/192/193",
        "outputs/behavior_signal_summary/dbh_redesign_h10_confirmation_200ep/decision.csv",
        "outputs/behavior_signal_summary/dbh_redesign_h10_confirmation_200ep/run_status.csv",
        200,
        "201/202/203",
    ),
    CandidateSpec(
        "H11",
        "causal_temporal_delta_state",
        "Shared-TemporalDelta-PPO",
        "Shared-PPO-LC",
        "outputs/behavior_signal_summary/dbh_redesign_h11_screening_50ep/decision.csv",
        50,
        "211/212/213",
        "outputs/behavior_signal_summary/dbh_redesign_h11_confirmation_200ep/decision.csv",
        "outputs/behavior_signal_summary/dbh_redesign_h11_confirmation_200ep/run_status.csv",
        200,
        "221/222/223",
    ),
    CandidateSpec(
        "H12",
        "centralized_critic_global_context",
        "Shared-CentralizedCritic-PPO",
        "Shared-PPO-LC",
        "outputs/behavior_signal_summary/dbh_redesign_h12_screening_50ep/decision.csv",
        50,
        "231/232/233",
        "outputs/behavior_signal_summary/dbh_redesign_h12_confirmation_200ep/decision.csv",
        "outputs/behavior_signal_summary/dbh_redesign_h12_confirmation_200ep/run_status.csv",
        200,
        "241/242/243",
    ),
    CandidateSpec(
        "H13",
        "topology_local_neighborhood_context",
        "Shared-LocalNeighbor-PPO",
        "Shared-PPO-LC",
        "outputs/behavior_signal_summary/dbh_redesign_h13_screening_50ep/decision.csv",
        50,
        "251/252/253",
        "outputs/behavior_signal_summary/dbh_redesign_h13_confirmation_200ep/decision.csv",
        "outputs/behavior_signal_summary/dbh_redesign_h13_confirmation_200ep/run_status.csv",
        200,
        "261/262/263",
    ),
    CandidateSpec(
        "H14",
        "causal_recurrent_memory",
        "Shared-Recurrent-PPO",
        "Shared-PPO-LC",
        "outputs/behavior_signal_summary/dbh_redesign_h14_screening_50ep/decision.csv",
        50,
        "271/272/273",
        "outputs/behavior_signal_summary/dbh_redesign_h14_confirmation_200ep/decision.csv",
        "outputs/behavior_signal_summary/dbh_redesign_h14_confirmation_200ep/run_status.csv",
        200,
        "281/282/283",
    ),
    CandidateSpec(
        "H15",
        "partial_parameter_sharing",
        "Shared-PPO-LocalAdapters",
        "Shared-PPO-LC",
        "outputs/behavior_signal_summary/dbh_redesign_h15_screening_50ep/decision.csv",
        50,
        "291/292/293",
        "outputs/behavior_signal_summary/dbh_redesign_h15_confirmation_200ep/decision.csv",
        "outputs/behavior_signal_summary/dbh_redesign_h15_confirmation_200ep/run_status.csv",
        200,
        "301/302/303",
    ),
    CandidateSpec(
        "H16",
        "intersection_specific_critic_heads",
        "Shared-PPO-LocalCriticHeads",
        "Shared-PPO-LC",
        "outputs/behavior_signal_summary/dbh_redesign_h16_screening_50ep/decision.csv",
        50,
        "311/312/313",
        "outputs/behavior_signal_summary/dbh_redesign_h16_confirmation_200ep/decision.csv",
        "outputs/behavior_signal_summary/dbh_redesign_h16_confirmation_200ep/run_status.csv",
        200,
        "321/322/323",
    ),
    CandidateSpec(
        "H17",
        "phase_conditioned_behavior_service",
        "Shared-PhaseBehaviorResidual-PPO",
        "Shared-PPO-LC",
        "outputs/behavior_signal_summary/dbh_redesign_h17_screening_50ep/decision.csv",
        50,
        "331/332/333",
        "outputs/behavior_signal_summary/dbh_redesign_h17_confirmation_200ep/decision.csv",
        "outputs/behavior_signal_summary/dbh_redesign_h17_confirmation_200ep/run_status.csv",
        200,
        "341/342/343",
    ),
)


REGISTRY_FIELDS = (
    "hypothesis_id",
    "hypothesis_name",
    "candidate_method",
    "baseline_method",
    "screening_episodes",
    "screening_seeds",
    "screening_queue_seed_wins",
    "screening_queue_improvement_mean_percent",
    "screening_guardrails_pass",
    "screening_behavior_diagnostics_pass",
    "screening_target_pass",
    "screening_gate_pass",
    "confirmation_episodes",
    "confirmation_seeds",
    "confirmation_status_counts",
    "confirmation_queue_seed_wins",
    "confirmation_queue_improvement_mean_percent",
    "confirmation_guardrails_pass",
    "confirmation_behavior_diagnostics_pass",
    "confirmation_target_pass",
    "confirmation_success",
    "directional_evidence_retained",
    "evidence_tier",
    "protocol_disposition",
    "validated_success_eligible",
    "screening_evidence_path",
    "confirmation_evidence_path",
    "confirmation_status_path",
    "notes",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_bool(value: Any, default: bool = False) -> bool:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "pass"}


def parse_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(str(value)))
    except (TypeError, ValueError):
        return default


def parse_float(value: Any, default: float | None = None) -> float | None:
    try:
        return float(str(value))
    except (TypeError, ValueError):
        return default


def find_method_row(path: Path, method: str) -> dict[str, str] | None:
    if not path.exists():
        return None
    for row in read_csv(path):
        if row.get("method") == method:
            return row
    return None


def status_counts(path: Path) -> Counter[str]:
    if not path.exists():
        return Counter()
    return Counter(row.get("status", "UNKNOWN") for row in read_csv(path))


def format_counts(counts: Counter[str]) -> str:
    order = ("COMPLETED", "RUNNING", "PENDING", "PENDING_RETRY", "FAILED")
    values = [f"{key}={counts[key]}" for key in order if counts[key]]
    for key in sorted(set(counts) - set(order)):
        values.append(f"{key}={counts[key]}")
    return ";".join(values)


def classify_candidate(
    screening: dict[str, str] | None,
    confirmation: dict[str, str] | None,
    counts: Counter[str],
) -> tuple[str, str]:
    if screening is None:
        return "MISSING", "MISSING_SCREENING_EVIDENCE"
    if not parse_bool(screening.get("screening_gate_pass")):
        return "SCREENING_ONLY", "REJECTED_AT_SCREENING"
    if confirmation is not None:
        if parse_bool(confirmation.get("confirmation_success")):
            return "INDEPENDENT_CONFIRMATION", "CONFIRMED_SUCCESS"
        return "INDEPENDENT_CONFIRMATION", "REJECTED_AT_CONFIRMATION"
    if counts["RUNNING"]:
        return "INDEPENDENT_CONFIRMATION_PENDING", "CONFIRMATION_RUNNING"
    total = sum(counts.values())
    if total and counts["COMPLETED"] == total:
        return "INDEPENDENT_CONFIRMATION_PENDING", "AWAITING_FROZEN_ANALYSIS"
    if total:
        return "INDEPENDENT_CONFIRMATION_PENDING", "CONFIRMATION_PENDING"
    return "SCREENING_ONLY", "ADVANCED_CONFIRMATION_EVIDENCE_MISSING"


def build_candidate_row(root: Path, spec: CandidateSpec) -> dict[str, Any]:
    screening_path = root / spec.screening_path
    confirmation_path = root / spec.confirmation_path if spec.confirmation_path else None
    status_path = (
        root / spec.confirmation_status_path if spec.confirmation_status_path else None
    )
    screening = find_method_row(screening_path, spec.candidate_method)
    confirmation = (
        find_method_row(confirmation_path, spec.candidate_method)
        if confirmation_path is not None
        else None
    )
    counts = status_counts(status_path) if status_path is not None else Counter()
    tier, disposition = classify_candidate(screening, confirmation, counts)

    screen_target = parse_bool(
        (screening or {}).get("aspirational_10pct_queue_target_met")
    )
    confirm_target = parse_bool(
        (confirmation or {}).get(
            "queue_target_pass",
            (confirmation or {}).get("mean_queue_target_pass"),
        )
    )
    confirmation_success = parse_bool(
        (confirmation or {}).get("confirmation_success")
    )
    confirmation_queue = parse_float(
        (confirmation or {}).get("queue_improvement_mean_percent")
    )
    confirmation_wins = parse_int(
        (confirmation or {}).get("queue_seed_wins"), default=0
    )
    confirmation_complete = parse_bool(
        (confirmation or {}).get("complete_three_seed_evidence")
    )
    confirmation_guardrails = parse_bool(
        (confirmation or {}).get("guardrails_pass")
    )
    directional_retained = bool(
        confirmation is not None
        and confirmation_complete
        and confirmation_guardrails
        and confirmation_wins >= 2
        and confirmation_queue is not None
        and confirmation_queue > 0.0
    )

    notes: list[str] = []
    if disposition == "REJECTED_AT_SCREENING":
        notes.append("Did not advance beyond the frozen screening gate.")
    if disposition == "REJECTED_AT_CONFIRMATION":
        notes.append("Independent confirmation did not satisfy the frozen success rule.")
    if directional_retained and not confirmation_success:
        notes.append("Reproducible directional gain retained, but target attainment is false.")
    if disposition in {"CONFIRMATION_RUNNING", "CONFIRMATION_PENDING"}:
        notes.append("Do not rank or interpret partial confirmation metrics.")
    if spec.hypothesis_id == "H6":
        notes.append("Sparse real-observed behavior coverage remains an interpretation caveat.")
    if spec.hypothesis_id == "H7":
        notes.append("Actor-logit residual diagnostics passed, but the paired queue gate failed.")
    if spec.hypothesis_id == "H8":
        notes.append("Critic-only FiLM diagnostics passed, but the paired queue gate failed.")
    if spec.hypothesis_id == "H9":
        notes.append(
            "Dense synchronized online behavior diagnostics passed, but the paired queue gate failed."
        )
    if spec.hypothesis_id == "H10":
        notes.append(
            "Phase-pressure and learned-residual diagnostics passed, but queue lost in all paired seeds."
        )
    if spec.hypothesis_id == "H11":
        notes.append(
            "Causal temporal-delta diagnostics passed, but the paired queue gate failed."
        )
    if spec.hypothesis_id == "H12":
        if disposition == "REJECTED_AT_CONFIRMATION":
            notes.append(
                "Centralized-critic diagnostics passed, but the screening effect failed "
                "untouched independent confirmation."
            )
        else:
            notes.append(
                "Centralized-critic diagnostics and the 2/3 screening gate passed; "
                "the small screening effect requires untouched independent confirmation."
            )
    if spec.hypothesis_id == "H13":
        notes.append(
            "Local-neighbor diagnostics passed, but queue won in only 1/3 seeds and "
            "the delay guardrail failed. The frozen analyzer's three harmful-error "
            "matches are documented false positives from its own context-error field."
        )
    if spec.hypothesis_id == "H14":
        notes.append(
            "Causal recurrent diagnostics passed, but queue won in only 1/3 seeds; "
            "generic local recurrence did not advance to confirmation."
        )
    if spec.hypothesis_id == "H15":
        notes.append(
            "Local-adapter diagnostics passed, but queue lost in all 3/3 paired seeds; "
            "rank-4 partial parameter sharing did not advance to confirmation."
        )
    if spec.hypothesis_id == "H16":
        if disposition == "REJECTED_AT_CONFIRMATION":
            notes.append(
                "Local-critic-head diagnostics remained valid, but the small effect "
                "failed the untouched independent confirmation target."
            )
        else:
            notes.append(
                "Local-critic-head diagnostics and the 2/3 screening gate passed; "
                "the small screening effect requires untouched independent confirmation."
            )
    if spec.hypothesis_id == "H17":
        notes.append(
            "Protocol frozen before implementation; screening is not authorized until "
            "all entry gates pass."
        )

    return {
        "hypothesis_id": spec.hypothesis_id,
        "hypothesis_name": spec.hypothesis_name,
        "candidate_method": spec.candidate_method,
        "baseline_method": spec.baseline_method,
        "screening_episodes": spec.screening_episodes,
        "screening_seeds": spec.screening_seeds,
        "screening_queue_seed_wins": (screening or {}).get("queue_seed_wins", ""),
        "screening_queue_improvement_mean_percent": (screening or {}).get(
            "queue_improvement_mean_percent", ""
        ),
        "screening_guardrails_pass": (screening or {}).get("guardrails_pass", ""),
        "screening_behavior_diagnostics_pass": (screening or {}).get(
            "behavior_diagnostics_pass",
            (screening or {}).get(
                "residual_diagnostics_pass",
                (screening or {}).get(
                    "critic_diagnostics_pass",
                    (screening or {}).get(
                        "provider_diagnostics_pass",
                        (screening or {}).get("mechanism_diagnostics_pass", "NOT_REQUIRED"),
                    ),
                ),
            ),
        ),
        "screening_target_pass": screen_target,
        "screening_gate_pass": parse_bool(
            (screening or {}).get("screening_gate_pass")
        ),
        "confirmation_episodes": spec.confirmation_episodes or "",
        "confirmation_seeds": spec.confirmation_seeds,
        "confirmation_status_counts": format_counts(counts),
        "confirmation_queue_seed_wins": (
            (confirmation or {}).get("queue_seed_wins", "")
        ),
        "confirmation_queue_improvement_mean_percent": (
            (confirmation or {}).get("queue_improvement_mean_percent", "")
        ),
        "confirmation_guardrails_pass": (
            (confirmation or {}).get("guardrails_pass", "")
        ),
        "confirmation_behavior_diagnostics_pass": (
            (confirmation or {}).get("behavior_diagnostics_pass", "NOT_REQUIRED")
            if confirmation is not None
            else ""
        ),
        "confirmation_target_pass": confirm_target if confirmation is not None else "",
        "confirmation_success": confirmation_success if confirmation is not None else "",
        "directional_evidence_retained": directional_retained,
        "evidence_tier": tier,
        "protocol_disposition": disposition,
        "validated_success_eligible": confirmation_success,
        "screening_evidence_path": spec.screening_path,
        "confirmation_evidence_path": spec.confirmation_path,
        "confirmation_status_path": spec.confirmation_status_path,
        "notes": " ".join(notes),
    }


def select_current_evidence(rows: list[dict[str, Any]]) -> dict[str, Any]:
    successes = [row for row in rows if parse_bool(row["validated_success_eligible"])]
    successes.sort(
        key=lambda row: parse_float(
            row["confirmation_queue_improvement_mean_percent"], float("-inf")
        ),
        reverse=True,
    )
    directional = [
        row for row in rows if parse_bool(row["directional_evidence_retained"])
    ]
    directional.sort(
        key=lambda row: parse_float(
            row["confirmation_queue_improvement_mean_percent"], float("-inf")
        ),
        reverse=True,
    )
    pending = [
        row
        for row in rows
        if row["protocol_disposition"]
        in {"CONFIRMATION_RUNNING", "CONFIRMATION_PENDING", "AWAITING_FROZEN_ANALYSIS"}
    ]
    return {
        "leading_confirmed_success": successes[0] if successes else None,
        "strongest_confirmed_directional": directional[0] if directional else None,
        "pending_confirmation": pending,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REGISTRY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def display_percent(value: Any) -> str:
    parsed = parse_float(value)
    return "NA" if parsed is None else f"{parsed:.3f}%"


def render_registry(rows: list[dict[str, Any]]) -> str:
    lines = [
        "# DBH-DRL Redesign Evidence Registry",
        "",
        "This registry separates short screening evidence from independent confirmation. Screening peaks are not eligible to define the validated best candidate.",
        "",
        "| Hypothesis | Candidate | Screen queue | Screen wins | Confirmation queue | Confirmation wins | Disposition |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| {hypothesis_id} | {candidate_method} | {screen_queue} | {screen_wins} | {confirm_queue} | {confirm_wins} | {protocol_disposition} |".format(
                screen_queue=display_percent(
                    row["screening_queue_improvement_mean_percent"]
                ),
                screen_wins=row["screening_queue_seed_wins"] or "NA",
                confirm_queue=display_percent(
                    row["confirmation_queue_improvement_mean_percent"]
                ),
                confirm_wins=row["confirmation_queue_seed_wins"] or "NA",
                **row,
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation rules",
            "",
            "- `CONFIRMED_SUCCESS` requires the frozen independent-confirmation rule; screening results alone never qualify.",
            "- `directional_evidence_retained=True` records a positive replicated direction with guardrails, but does not override a failed 10% target.",
            "- `CONFIRMATION_RUNNING` and `AWAITING_FROZEN_ANALYSIS` are excluded from ranking until the locked analyzer completes.",
            "- Negative results and failed runs remain part of the evidence record.",
        ]
    )
    return "\n".join(lines) + "\n"


def render_current_best(rows: list[dict[str, Any]]) -> str:
    selected = select_current_evidence(rows)
    success = selected["leading_confirmed_success"]
    directional = selected["strongest_confirmed_directional"]
    pending = selected["pending_confirmation"]
    lines = [
        "# Current Best Validated Candidate",
        "",
        "## Frozen success status",
        "",
    ]
    if success is None:
        lines.append(
            "No candidate currently satisfies the complete frozen independent-confirmation success rule."
        )
    else:
        lines.append(
            f"`{success['candidate_method']}` ({success['hypothesis_id']}) is the leading confirmed success with {display_percent(success['confirmation_queue_improvement_mean_percent'])} mean queue improvement."
        )
    lines.extend(["", "## Strongest retained directional evidence", ""])
    if directional is None:
        lines.append("No independently confirmed positive directional effect is retained.")
    else:
        lines.append(
            f"`{directional['candidate_method']}` ({directional['hypothesis_id']}) is the strongest independently confirmed directional effect: {display_percent(directional['confirmation_queue_improvement_mean_percent'])} mean queue improvement and {directional['confirmation_queue_seed_wins']}/3 paired wins. It remains `{directional['protocol_disposition']}` and must not be described as target attainment."
        )
    lines.extend(["", "## Pending independent evidence", ""])
    if pending:
        for row in pending:
            lines.append(
                f"- `{row['candidate_method']}` ({row['hypothesis_id']}): `{row['protocol_disposition']}`; {row['confirmation_status_counts'] or 'status unavailable'}."
            )
    else:
        lines.append("- None.")
    lines.extend(
        [
            "",
            "Screening-only values are intentionally excluded from the validated ranking.",
        ]
    )
    return "\n".join(lines) + "\n"


def build_registry(root: Path) -> list[dict[str, Any]]:
    return [build_candidate_row(root, spec) for spec in CANDIDATES]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a screening-versus-confirmation evidence registry."
    )
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--output-dir",
        default="outputs/behavior_signal_summary/dbh_redesign_evidence_registry",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    output_dir = root / args.output_dir
    rows = build_registry(root)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "candidate_evidence_ledger.csv", rows)
    (output_dir / "candidate_evidence_ledger.md").write_text(
        render_registry(rows), encoding="utf-8"
    )
    (output_dir / "current_best_validated_candidate.md").write_text(
        render_current_best(rows), encoding="utf-8"
    )
    selected = select_current_evidence(rows)
    success = selected["leading_confirmed_success"]
    print(
        "rows={rows} confirmed_success={success} pending={pending}".format(
            rows=len(rows),
            success=(success or {}).get("candidate_method", "NONE"),
            pending=len(selected["pending_confirmation"]),
        )
    )


if __name__ == "__main__":
    main()
