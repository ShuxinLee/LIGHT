# Table 3. PPO/IPPO behavior-state effect

| Metric | Win seeds | Mean improvement (%) | Std (%) | Stable advantage | >=0.5% rule |
| --- | --- | --- | --- | --- | --- |
| Travel time (↓) | 3.0/3.0 | 1.01 | 1.01 | True | True |
| Queue length (↓) | 3.0/3.0 | 10.02 | 11.94 | True | True |
| Delay (↓) | 3.0/3.0 | 1.96 | 2.39 | True | True |
| Throughput (↑) | 2.0/3.0 | 0.46 | 0.79 | True | False |

注：Improvement is computed relative to PPO/IPPO. Lower-is-better metrics use (base-new)/|base|; throughput uses (new-base)/|base|.
