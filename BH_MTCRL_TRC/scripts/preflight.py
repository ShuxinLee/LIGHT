"""Report actual runtime availability; does not start training."""
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import ssl
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

def inspect():
    result = {"python": sys.version, "executable": sys.executable,
              "platform": platform.platform(), "cpu_logical": os.cpu_count(),
              "ssl": ssl.OPENSSL_VERSION, "sumo_home": os.getenv("SUMO_HOME"),
              "disk": shutil.disk_usage(ROOT)._asdict(), "packages": {}}
    home = os.getenv("SUMO_HOME")
    if home:
        sys.path.insert(0, str(Path(home) / "tools"))
    for name in ["numpy", "pandas", "scipy", "torch", "pyarrow", "yaml",
                 "traci", "sumolib", "libsumo", "sklearn", "statsmodels"]:
        try:
            mod = importlib.import_module(name)
            result["packages"][name] = {"available": True, "version": str(getattr(mod, "__version__", "unknown"))}
            if name == "torch":
                result["cuda_available"] = mod.cuda.is_available()
                result["torch_cuda"] = mod.version.cuda
            if name == "psutil":
                result["ram_bytes"] = mod.virtual_memory().total
        except Exception as exc:
            result["packages"][name] = {"available": False, "error": str(exc)}
    try:
        import psutil
        result["ram_bytes"] = psutil.virtual_memory().total
    except ImportError:
        result["ram_bytes"] = None
    binary = os.getenv("SUMO_BINARY") or shutil.which("sumo")
    if not binary and home:
        binary = str(Path(home) / "bin" / ("sumo.exe" if os.name == "nt" else "sumo"))
    try:
        result["sumo_version"] = subprocess.check_output([binary, "--version"], text=True, stderr=subprocess.STDOUT, timeout=20)
    except Exception as exc:
        result["sumo_error"] = str(exc)
    return result

if __name__ == "__main__":
    info = inspect()
    out = ROOT / "research_assets" / "environment_probe.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))
