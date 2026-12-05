# Table 1. Compared methods

| Method | Algorithm family | Behavior state | Behavior reward | Action space | Role |
| --- | --- | --- | --- | --- | --- |
| PPO/IPPO | Policy-gradient RL | No | No | Signal phase only | PPO base for behavior-state ablation |
| PPO/IPPO+BS | Policy-gradient RL | Yes | No | Signal phase only | Main candidate method |
| DQN+BS | Value-based RL | Yes | No | Signal phase only | Strong behavior-state baseline |
| PressLight | Pressure-based RL | No | No | Signal phase only | Pressure-based reference |
| PressLight+BS | Pressure-based RL | Yes | No | Signal phase only | Seed-sensitive behavior-state reference |

注：All methods use fixed OD and route files. The action space contains only signal phase control.
