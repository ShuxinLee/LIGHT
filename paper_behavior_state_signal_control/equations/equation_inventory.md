# Equation Inventory

| No. | Name | LaTeX source | Word format |
| --- | --- | --- | --- |
| 1 | Behavior state vector | `b_i^t = [p_{i,c}^{t}, p_{i,n}^{t}, p_{i,a}^{t}, H_i^t]` | Word native OMML equation zone |
| 2 | Behavior entropy | `H_i^t = - \sum_{k \in K} p_{i,k}^t \ln p_{i,k}^t` | Word native OMML equation zone |
| 3 | Enhanced state | `s_i^t = [x_i^t, b_i^t]` | Word native OMML equation zone |
| 4 | PPO probability ratio | `r_t(\theta)=\frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\mathrm{old}}}(a_t|s_t)}` | Word native OMML equation zone |
| 5 | PPO clipped objective | `L^{CLIP}(\theta)=E_t[\min(r_t(\theta)A_t, clip(r_t(\theta),1-\epsilon,1+\epsilon)A_t)]` | Word native OMML equation zone |
| 6 | Value loss | `L^{V}(\theta)=E_t[(V_\theta(s_t)-R_t)^2]` | Word native OMML equation zone |
| 7 | Entropy bonus | `L^{ENT}(\theta)=E_t[H(\pi_\theta(\cdot|s_t))]` | Word native OMML equation zone |
| 8 | Total PPO loss | `L(\theta)=L^{CLIP}(\theta)-c_1L^V(\theta)+c_2L^{ENT}(\theta)` | Word native OMML equation zone |
| 9 | Improvement for lower-is-better metrics | `I_m=\frac{M_{base}-M_{method}}{M_{base}}\times100\%` | Word native OMML equation zone |
| 10 | Throughput improvement | `I_q=\frac{Q_{method}-Q_{base}}{Q_{base}}\times100\%` | Word native OMML equation zone |
