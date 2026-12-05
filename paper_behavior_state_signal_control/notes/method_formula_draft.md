# 方法公式草稿

本文方法章节已自然嵌入以下公式：

1. 行为状态向量：
   $b_i^t=[p_{calm},p_{neutral},p_{aggressive},H_i^t]$

2. 行为熵：
   $H_i^t=-\sum_k p_k\log(p_k+\epsilon)$

3. 状态增强：
   $s_i^t=[x_i^t,b_i^t]$

4. PPO clipped objective：
   $L^{CLIP}(\theta)=\mathbb{E}[\min(r_t(\theta)A_t,\operatorname{clip}(r_t(\theta),1-\epsilon,1+\epsilon)A_t)]$

5. Value loss：
   $L^V(\phi)=\mathbb{E}[(V_\phi(s_t)-R_t)^2]$

6. Entropy bonus：
   $L^H(\theta)=\mathbb{E}[\mathcal{H}(\pi_\theta(\cdot|s_t))]$

7. 改善率：
   - 越低越好：$I=(M_{base}-M_{new})/|M_{base}|\times100\%$
   - 越高越好：$I=(M_{new}-M_{base})/|M_{base}|\times100\%$
