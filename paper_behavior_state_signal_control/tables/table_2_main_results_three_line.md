# Table 2. Main traffic performance results

| Method | BS | Travel time (↓) | Queue (↓) | Delay (↓) | Throughput (↑) | Rank |
| --- | --- | --- | --- | --- | --- | --- |
| PPO/IPPO | No | 357.003 ± 4.104 | 10.122 ± 1.568 | 0.3022 ± 0.0073 | 8789.0 ± 64.2 | 4 |
| PPO/IPPO+BS | Yes | 353.385 ± 0.454 | 8.983 ± 0.101 | 0.2962 ± 0.0008 | 8828.7 ± 6.7 | 1 |
| DQN+BS | Yes | 353.475 ± 0.544 | 9.084 ± 0.075 | 0.2952 ± 0.0020 | 8812.7 ± 6.4 | 2 |
| PressLight | No | 354.591 ± 0.968 | 9.198 ± 0.128 | 0.2948 ± 0.0016 | 8822.3 ± 6.8 | 3 |
| PressLight+BS | Yes | 358.864 ± 6.287 | 12.113 ± 4.868 | 0.3080 ± 0.0158 | 8601.0 ± 385.4 | 5 |

注：Values are mean ± std over n=3 seeds. Reward, average waiting time, and number of stops are not included in the main results table.
