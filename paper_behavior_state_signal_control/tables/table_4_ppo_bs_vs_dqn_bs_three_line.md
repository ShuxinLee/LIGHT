# Table 4. PPO/IPPO+BS versus DQN+BS

| Metric | PPO/IPPO+BS win seeds | Mean gap/improvement (%) | Std (%) | Stable advantage | >=0.5% rule |
| --- | --- | --- | --- | --- | --- |
| Travel time (↓) | 2.0/3.0 | 0.03 | 0.28 | True | False |
| Queue length (↓) | 2.0/3.0 | 1.10 | 1.83 | True | True |
| Delay (↓) | 1.0/3.0 | -0.34 | 0.69 | False | False |
| Throughput (↑) | 3.0/3.0 | 0.18 | 0.08 | True | False |

注：Positive values favor PPO/IPPO+BS relative to DQN+BS under the metric direction. This comparison is close and should not be overstated.
