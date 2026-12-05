"""Environment diagnostics for BHA-DDQN SUMO smoke tests.

This script only checks local dependencies and SUMO paths. It does not modify
algorithm logic, action space, observation, reward, or route-guidance settings.
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Optional, Tuple


SUMO_HOME_CANDIDATES = (
    Path(r"D:\SUMO\sumo-1.23.1"),
    Path(r"D:\SUMO\sumo-1.16.0"),
    Path(r"D:\SUMO\sumo-1.11.0"),
)


def report(status: str, name: str, detail: str = "") -> None:
    suffix = " - {}".format(detail) if detail else ""
    print("[{}] {}{}".format(status, name, suffix))


def normalize_sumo_home(path_text: str) -> Path:
    path = Path(path_text)
    if path.name.lower() in {"tools", "bin"}:
        return path.parent
    return path


def find_sumo_home() -> Tuple[Optional[Path], Optional[str]]:
    env_value = os.environ.get("SUMO_HOME", "")
    warning = None
    if env_value:
        env_home = normalize_sumo_home(env_value)
        if (env_home / "bin" / "sumo.exe").exists():
            return env_home, None
        warning = "SUMO_HOME is set but invalid: {}".format(env_value)
    for candidate in SUMO_HOME_CANDIDATES:
        if (candidate / "bin" / "sumo.exe").exists():
            if warning:
                return candidate, "{}; using candidate {}".format(warning, candidate)
            return candidate, "SUMO_HOME is not set; using candidate {}".format(candidate)
    if warning:
        return None, "{}; no candidate path was found".format(warning)
    return None, "SUMO_HOME is not set and no candidate path was found"


def configure_sumo_paths(sumo_home: Path) -> None:
    os.environ["SUMO_HOME"] = str(sumo_home)
    bin_path = str(sumo_home / "bin")
    tools_path = str(sumo_home / "tools")
    if tools_path not in sys.path:
        sys.path.append(tools_path)
    pythonpath_parts = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    if tools_path not in pythonpath_parts:
        os.environ["PYTHONPATH"] = tools_path + os.pathsep + os.environ.get("PYTHONPATH", "")
    path_parts = os.environ.get("PATH", "").split(os.pathsep)
    if bin_path not in path_parts:
        os.environ["PATH"] = bin_path + os.pathsep + os.environ.get("PATH", "")


def import_status(module_name: str) -> bool:
    code = (
        "import importlib, sys; "
        "m = importlib.import_module(sys.argv[1]); "
        "print(getattr(m, '__version__', 'import OK'))"
    )
    try:
        completed = subprocess.run(
            [sys.executable, "-c", code, module_name],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
            env=os.environ.copy(),
        )
    except Exception as exc:
        report("FAIL", module_name, str(exc))
        return False
    stdout = completed.stdout.strip()
    stderr = " ".join(completed.stderr.strip().split())
    if completed.returncode != 0:
        detail = stderr[:300] if stderr else "return code {}".format(completed.returncode)
        report("FAIL", module_name, detail)
        return False
    detail = stdout or "import OK"
    if stderr:
        report("WARN", module_name, "{}; stderr: {}".format(detail, stderr[:180]))
    else:
        report("PASS", module_name, detail)
    return True


def main() -> None:
    report("PASS", "Python", "{} ({})".format(platform.python_version(), sys.executable))
    for module_name in ("numpy", "pandas", "gym", "torch"):
        import_status(module_name)

    sumo_home, warning = find_sumo_home()
    if warning and sumo_home is None:
        report("WARN", "SUMO_HOME", warning)
    elif warning:
        report("WARN", "SUMO_HOME", warning)

    if sumo_home is None:
        report("FAIL", "sumo.exe", "not found in configured or candidate SUMO paths")
    else:
        configure_sumo_paths(sumo_home)
        report("PASS", "SUMO_HOME", str(sumo_home))
        sumo_exe = sumo_home / "bin" / "sumo.exe"
        if sumo_exe.exists():
            report("PASS", "sumo.exe", str(sumo_exe))
        else:
            report("FAIL", "sumo.exe", str(sumo_exe))

    for module_name in ("sumolib", "traci", "libsumo"):
        import_status(module_name)


if __name__ == "__main__":
    main()
