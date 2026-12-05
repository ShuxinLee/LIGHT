"""Run only the registered six-fit phase-relative diagnostic."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.fit_h20_anchored_cv import main

if __name__ == '__main__':
    main(phase_relative=True)
