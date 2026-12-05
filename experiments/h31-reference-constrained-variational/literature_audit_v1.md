# H31 Primary-Source Audit

Consulted 2026-10-06. Mechanism borrowing is not evidence of local control gains.

## Selected Mechanism

**Liu et al., Constrained Variational Policy Optimization for Safe Reinforcement
Learning, ICML2022, PMLR162:13644-13668.**
https://proceedings.mlr.press/v162/liu22b.html
https://proceedings.mlr.press/v162/liu22b/liu22b.pdf

The primary paper separates constrained distribution optimization (E-step)
from trust-region supervised policy fitting (M-step). H31 adapts that structure
to four discrete phases and two separately measured traffic costs. The paper's
continuous robotics experiments and theoretical assumptions do not establish
safety or efficiency of the local adaptation. Code reported by authors:
https://github.com/liuzuxin/cvpo-safe-rl . Not copied or installed in H31A.

**Achiam et al., Constrained Policy Optimization, ICML2017, PMLR70:22-31.**
https://proceedings.mlr.press/v70/achiam17a.html

Supports specifying auxiliary constraints alongside a reward rather than
manufacturing a reward to trade off evaluation metrics. The natural-gradient
implementation is not selected: H31 uses a small discrete convex distribution
problem. Published guarantee is not transferred to learned traffic critics.

## Recent Traffic / Safety Alternatives Reviewed

**RobustLight, ICML2025, PMLR267:36192-36214.**
https://proceedings.mlr.press/v267/li25cs.html
Focuses on recovering attacked or missing observations with diffusion. Not
selected: corrupted-observation recovery is not the demonstrated local failure,
and a diffusion generator would add unrelated complexity.

**C-MP: A decentralized adaptive-coordinated traffic signal control using the
Max Pressure framework, Transportation Research Part B200,103308(2025).**
https://doi.org/10.1016/j.trb.2025.103308
Publisher abstract/search preview supports speed-aware platoon coordination.
Full article was not accessible in this audit. No equation/theorem or numerical
gain is imported; it motivates preserving physical moving-demand information
in both arms and a later stronger-baseline audit, not a claimed reproduction.

**Decentralized multi-region perimeter control in complex urban environments
using reinforcement and imitation learning, Transportation Research Part C178,
105253(2025).**
https://doi.org/10.1016/j.trc.2025.105253
Publisher abstract only: supports considering reinforcement plus imitation,
but perimeter inflow/green-time hierarchy differs from fixed four-phase signal
actions. It is not an implemented comparator or a transferred gain.

**Learn With Imagination: Safe Set Guided State-wise Constrained Policy
Optimization, L4DC2025, PMLR283:298-309.**
https://proceedings.mlr.press/v283/sun25a.html
Not selected: its dynamics monitor / imaginary safety cost assumptions would
require validated dynamics currently unavailable. No zero-violation guarantee
can be imported after H30's failed physical replay.

**Reference RL, Information Sciences689,121485(2025).**
https://www.sciencedirect.com/science/article/pii/S0020025524013999
Publisher abstract/search preview only; full text unavailable. Reference
mechanism is related context, not copied design or established local evidence.

## Numerical Backend

SciPy public optimize APIs (local installed version recorded at registration):
https://docs.scipy.org/doc/scipy/reference/optimize.minimize-lbfgsb.html
https://docs.scipy.org/doc/scipy/reference/optimize.linprog-highs.html
https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html

Production dual uses L-BFGS-B and LP precheck uses HiGHS. Tests independently
solve a primal problem with SLSQP and a discrete simplex enumeration. Passing
these mathematical fixtures is not empirical traffic or statistical evidence.
