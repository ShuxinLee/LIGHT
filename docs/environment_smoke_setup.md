# BHA-DDQN Smoke Test Environment

This smoke stage does not install packages automatically. Use the project
runtime versions first, and avoid upgrading core numerical libraries blindly.

Recommended Python package pins:

```text
numpy==1.23.5
pandas==1.5.3
gym==0.25.0
```

Install a Torch build that matches your Python, CUDA, and hardware. Do not
force the latest Torch unless the rest of the environment is updated together.

SUMO setup checklist on Windows:

```powershell
$env:SUMO_HOME="D:\SUMO\sumo-1.23.1"
$env:PATH="$env:SUMO_HOME\bin;$env:PATH"
$env:PYTHONPATH="$env:SUMO_HOME\tools;$env:PYTHONPATH"
where.exe sumo
python -c "import traci, sumolib, libsumo; print('SUMO Python tools OK')"
```

`SUMO_HOME` should point to the SUMO installation root, not the `tools`
subdirectory. The code appends `tools` internally.
