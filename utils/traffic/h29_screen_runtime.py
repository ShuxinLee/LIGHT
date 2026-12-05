"""Read-only instrumentation and registered seed schedule for H29E."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def frozen_commands(base: list[str], train_xml: Path, evaluation_xml: Path) -> dict[str, list[str]]:
    if base.count('-c') != 1:
        raise ValueError('one frozen combined SUMO configuration required')
    index = base.index('-c') + 1
    commands = {}
    for mode, path in [('train', train_xml), ('test', evaluation_xml)]:
        if not path.exists():
            raise FileNotFoundError(path)
        command = list(base)
        command[index] = str(path)
        commands[mode] = command
    return commands


class NativeRememberRecorder:
    def __init__(self, agents: list[Any]) -> None:
        self.last: dict[int, float] = {}
        for index, agent in enumerate(agents):
            original = agent.remember
            def recording(*args: Any, _original: Any = original,
                          _index: int = index, _agent: Any = agent, **kwargs: Any) -> Any:
                result = _original(*args, **kwargs)
                self.last[_index] = float(_agent.buffer.r[-1])
                return result
            agent.remember = recording

    def values(self, nodes: int) -> list[float]:
        if set(self.last) != set(range(nodes)):
            raise ValueError('native remember receipt missing')
        return [self.last[i] for i in range(nodes)]


def replay_reward_receipt(learner: Any, nodes: int) -> list[float]:
    memory = learner.replay_buffer.memory
    if len(memory) < nodes:
        raise ValueError('replay receipt missing')
    return [float(memory[i][0]['reward']) for i in range(-nodes, 0)]
