"""Run a TSC test pass without loading a model.

This helper is for non-learning baselines in small connectivity runs. It uses
the existing Runner configuration path and calls trainer.test(drop_load=True);
it does not change agent logic, reward, observation, action, or the trainer.
"""

from __future__ import annotations

import time

import run
from common.registry import Registry


def main() -> None:
    runner = run.Runner(run.args)
    logger = run.setup_logging(run.logging_level)
    trainer = Registry.mapping["trainer_mapping"][
        Registry.mapping["command_mapping"]["setting"].param["task"]
    ](logger)
    start_time = time.time()
    trainer.test(drop_load=True)
    logger.info("Total time taken: %s", time.time() - start_time)


if __name__ == "__main__":
    main()

