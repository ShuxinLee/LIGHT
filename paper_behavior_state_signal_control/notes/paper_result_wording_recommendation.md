# Paper Result Wording Recommendation

## Recommended wording

PPO/IPPO+BS achieves the best overall performance among the current candidate methods. In particular, it improves average travel time, average queue length, and throughput compared with the other candidates. Compared with PPO/IPPO without behavior-state input, PPO/IPPO+BS reduces average travel time, queue length, and delay under all three random seeds, indicating a stable practical gain from behavior heterogeneity state input in the current Changsha setting. Meanwhile, DQN+BS remains a strong baseline with close performance, suggesting that behavior-state enhancement is not tied to a single reinforcement learning framework.

## Not recommended wording

- Do not claim that PPO/IPPO+BS is statistically significantly superior to all methods.
- Do not claim that PPO/IPPO+BS comprehensively dominates DQN+BS.
- Do not claim that behavior state is stable and effective for every algorithm.
- Do not call PressLight+BS a failure; describe it as seed-sensitive in the current experiment.
- Do not remove seed44 and then claim PressLight+BS is best.

## Likely reviewer questions and responses

- Q: Only three seeds are used. A: We report paired improvements, win counts, effect sizes, and mean ± std; significance claims are deliberately avoided.
- Q: Why is reward not used for ranking? A: reward scales differ across algorithm families, so traffic-efficiency metrics are used for cross-algorithm ranking.
- Q: Why keep PressLight+BS seed44? A: removing it would overstate robustness; all-seed reporting is more conservative.
- Q: Does behavior state help PPO? A: PPO/IPPO+BS wins over PPO/IPPO in travel time, queue, and delay for all three seeds, with positive mean improvements.
