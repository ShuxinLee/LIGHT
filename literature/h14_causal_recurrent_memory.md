# H14 Literature Note: Causal Recurrent Memory

This note motivates a falsifiable experiment; it does not predict a positive result.

1. Alegre, Bazzan, and da Silva analyze non-stationarity and partial observability
   in traffic-signal RL and report that insufficient observability can materially
   affect control performance. Source: https://arxiv.org/abs/2004.04778
2. Wang et al. explicitly study historical representations for adaptive traffic
   signal control under partial observability. Their transformer design is not
   copied here; it supports testing whether temporal history is informative.
   Source: https://arxiv.org/abs/2409.10693
3. Phan et al. study recurrent representations for decentralized multi-agent RL
   under stochastic partial observability. H14 uses a much smaller GRU residual
   and no attention. Source: https://proceedings.mlr.press/v202/phan23a.html
4. Hefny et al. describe recurrent predictive-state policy networks for partially
   observable control. H14 does not add their predictive auxiliary loss; the
   source supports the general role of recurrent state summaries.
   Source: https://proceedings.mlr.press/v80/hefny18a.html
5. Lu et al. compare memory architectures for partially observable RL and find
   recurrence competitive in their benchmarks. H14 deliberately avoids a large
   transformer search to keep the intervention small and auditable.
   Source: https://proceedings.mlr.press/v235/lu24h.html

The repository evidence remains decisive: H11's fixed one-step delta failed, so
H14 must pass the same paired seed and guardrail gates before any claim about
learned temporal memory is retained.
