# Temporal Partial Observability in Traffic Signal Control

This note records the primary-source rationale used to select H11. It does not
claim that H11 will improve the current repository and does not replace the
frozen paired evaluation.

## Primary sources

1. Wang, Taitler, Sanner, and Abdulhai, "Mitigating Partial Observability in
   Adaptive Traffic Signal Control with Transformers" (2024).
   https://arxiv.org/abs/2409.10693

   Relevance: the paper explicitly frames adaptive traffic signal control as a
   partially observable problem and studies historical observations. H11 tests
   a much smaller causal one-step trend representation rather than importing a
   transformer.

2. "A Deep Reinforcement Learning Approach to Traffic Signal Control With
   Temporal Traffic Pattern Mining," IEEE Transactions on Intelligent
   Transportation Systems, document 9527188.
   https://ieeexplore.ieee.org/document/9527188

   Relevance: this work motivates temporal traffic patterns as useful control
   information. H11 remains a repository-specific falsification test and does
   not assume transfer of the published result.

## Scope decision

The literature motivates testing temporal information, but not a complex model.
Given the project's negative H1 broad-state result and the simplicity rule, H11
starts with one causal lane-count difference and exact H4-compatible
initialization. A recurrent or transformer architecture is not authorized by
this note.

