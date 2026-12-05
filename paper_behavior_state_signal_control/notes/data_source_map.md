# Data source map

## Tables
- `tables/table_main_results.csv` and `tables/table_main_results.xlsx`: copied from `/mnt/e/OneDrive/博士工作/2.论文/驾驶行为异质性/信号控制/LibSignal-master/outputs/behavior_signal_summary/final_paper_results/table_main_results.csv` and `/mnt/e/OneDrive/博士工作/2.论文/驾驶行为异质性/信号控制/LibSignal-master/outputs/behavior_signal_summary/final_paper_results/table_main_results.xlsx`; used as Table 2 final main results.
- `tables/final_summary_mean_std.csv`: copied from `/mnt/e/OneDrive/博士工作/2.论文/驾驶行为异质性/信号控制/LibSignal-master/outputs/behavior_signal_summary/final_paper_results/final_summary_mean_std.csv`; used for numerical statements in Results.
- `tables/final_summary_by_seed.csv`: copied from `/mnt/e/OneDrive/博士工作/2.论文/驾驶行为异质性/信号控制/LibSignal-master/outputs/behavior_signal_summary/final_paper_results/final_summary_by_seed.csv`; used for seed-level robustness checks.
- `tables/final_paper_results_overview.xlsx`: copied from `/mnt/e/OneDrive/博士工作/2.论文/驾驶行为异质性/信号控制/LibSignal-master/outputs/behavior_signal_summary/final_paper_results/final_paper_results_overview.xlsx`; used as the consolidated workbook.

## Figures
- `figures/final_paper_results/fig_final_main_metrics_bar.*`: final main metrics comparison.
- `figures/final_paper_results/fig_ppo_behavior_state_gain.*`: PPO/IPPO behavior-state gain.
- `figures/final_paper_results/fig_ppo_bs_vs_dqn_bs.*`: seed-level comparison between PPO/IPPO+BS and DQN+BS.
- `figures/final_paper_results/fig_final_algorithm_ranking.*`: main-metric ranking.
- `figures/final_paper_results/fig_presslight_bs_seed_sensitivity.*`: PressLight+BS seed sensitivity.

## Diagnostic conclusions
- Wording and method selection are copied from `/mnt/e/OneDrive/博士工作/2.论文/驾驶行为异质性/信号控制/LibSignal-master/outputs/behavior_signal_summary/final_paper_results/paper_result_wording_recommendation.md` and `/mnt/e/OneDrive/博士工作/2.论文/驾驶行为异质性/信号控制/LibSignal-master/outputs/behavior_signal_summary/final_paper_results/final_method_selection_report.md`.

## Do not overstate
- Do not state statistical significance from n=3 seeds.
- Do not use reward as cross-algorithm ranking evidence.
- Do not invent unavailable waiting-time or stop-count metrics.
- Do not remove PressLight+BS seed44 from formal reporting.
