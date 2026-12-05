# Preparation Smoke Test
300 s, seed 987; no performance claims. Historical results are not overwritten.
- sumo_network_four_types_av_route_and_co2: PASS (10.38 s)
- fixed_time_300s: PASS (2.25 s)
- max_pressure_300s: PASS (2.59 s)
- mp_ecoroute_300s: PASS (2.56 s)
- ppo_route_mappo_signal_one_episode_300s: PASS (5.97 s)
- existing_checkpoint_load: PASS (0.4 s)
Signal safety relies on existing SignalController; a separate formal transition-invariant test is still needed.
Multi-process, Linux and CUDA were not tested. Routing acceptance is tested on an existing valid route.