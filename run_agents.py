import subprocess
import sys
from pathlib import Path

NETWORKS = [
    # "sumohz4x4",
    # "sumohz4x4_hetero",
    "changsha4x4"
]

TASKS = [
    # "tsc",
    # "tsc_preemption",
    "tsc_preemption_routeEMV"
]

AGENTS = [
    "fixedtime",
    "maxpressure",
    # "dqn",
    "colight",
    # "mplight",
    # "ppo",
    "ma2c",
    "mappo",
]

def run_one(cmd, log_file: Path) -> int:
    """Run one command, stream stdout/stderr to console and also save to log_file."""
    log_file.parent.mkdir(parents=True, exist_ok=True)

    with log_file.open("w", encoding="utf-8") as f:
        p = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert p.stdout is not None
        for line in p.stdout:
            print(line, end="")
            f.write(line)
        return p.wait()


def main() -> int:
    log_dir = Path("batch_logs")
    log_dir.mkdir(exist_ok=True)

    failures = []  # list of (network, task, agent, exit_code, log_path)
    total = len(NETWORKS) * len(TASKS) * len(AGENTS)

    for network in NETWORKS:
        for task in TASKS:
            for agent in AGENTS:
                cmd = [
                    sys.executable, "run.py",
                    "-n", network,
                    "-t", task,
                    "-a", agent,
                ]
                print(f"\n==> Running: {' '.join(cmd)}")

                log_file = log_dir / network / f"{task}__{agent}.log"
                ret = run_one(cmd, log_file)

                if ret != 0:
                    print(f"!! Failed: network={network}, task={task}, agent={agent} (exit={ret})")
                    print(f"   See log: {log_file}")
                    failures.append((network, task, agent, ret, str(log_file)))
                else:
                    print(f"-- OK: network={network}, task={task}, agent={agent}")

    print("\n==================== SUMMARY ====================")
    print(f"Total runs: {total}")
    print(f"Failures : {len(failures)}")

    if failures:
        print("\nFailed runs:")
        for network, task, agent, code, logp in failures:
            print(f" - net={network:18s} task={task:15s} agent={agent:12s} exit={code:3d} log={logp}")
        return 1

    print("\nAll runs completed successfully.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
