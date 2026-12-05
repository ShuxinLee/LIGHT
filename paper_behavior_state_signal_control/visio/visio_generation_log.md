# Visio Generation Log

Visio COM is available, but automatic execution is skipped by default after an observed SVG import hang in PowerShell automation. SVG and PNG fallback figures were generated. To retry VSDX generation manually, run `$env:RUN_VISIO_COM='1'; python scripts/generate_word_manuscript_and_visio_assets.py` or execute `paper_behavior_state_signal_control/visio/create_visio_figures.ps1`.
