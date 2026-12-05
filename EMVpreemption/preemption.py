"""
EMV Signal Preemption module for LibSignal (SUMO backend).

侵入式抢占（intrusive / fixed-hold）：
- 当 EMV 距离下一个信号控制路口的停车线距离 <= detection_distance 时，
  覆盖该路口的相位动作，强制切到可放行 EMV 来向车道的绿灯相位；
- 当 EMV 通过该路口后，可选继续保持抢占相位 release_time 秒（用于清空队列/避免抖动），
  之后恢复为智能体动作；
- 允许同时存在多个“处于 release_time 窗口内”的路口（多路口同时覆盖动作），
  但每个时刻只有 EMV 即将到达的那个路口会被持续保持（until=None）。

修复点（重要）：
- 原实现只在“激活抢占的那一刻”选一次相位，之后持续 hold 不再更新；
  如果 EMV 在检测区内换道（例如从左转道切到直行道），相位不会跟着变。
- 现在：只要当前 tls 处于持续抢占（until=None），每个 step 都重新选相位；
  若检测到 EMV 车道对应的可放行相位变化，则及时切换到新相位。
- 兼容 internal lane（以 ':' 开头）：用上一条非 internal 的外部车道兜底。
- 加少量迟滞：远距离时变道需稳定若干步才切相位，避免频繁抖动；近距离可立即切。

依赖：
- world: world/world_sumo.py 的 World 对象（必须提供 eng, id2intersection, id2idx, _vehicle_exists 等属性）
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Any, Tuple

import numpy as np


def build_preemption_controller(
    mode: str,
    world: Any,
    detection_distance: float = 200.0,
    release_time: float = 3.0,
    debug: bool = False,
):
    mode = (mode or "none").lower()
    if mode in {"intrusive", "fixed", "fixed_hold", "hold"}:
        return IntrusivePreemptionController(
            world=world,
            detection_distance=float(detection_distance),
            release_time=float(release_time),
            debug=bool(debug),
        )
    # none / unknown -> disabled
    return None


@dataclass
class _ActivePreemption:
    phase: int
    until: Optional[float] = None  # None 表示持续抢占；非 None 表示在该时间点后释放


class IntrusivePreemptionController:
    """
    侵入式抢占（fixed-hold 类）。

    override_actions(actions) 会返回一个覆盖后的 actions（同 shape）。
    """

    def __init__(
        self,
        world: Any,
        detection_distance: float = 200.0,
        release_time: float = 3.0,
        debug: bool = False,
    ):
        self.world = world
        self.detection_distance = float(detection_distance)
        self.release_time = float(release_time)
        self.debug = bool(debug)

        # tls_id -> ActivePreemption
        self._active: Dict[str, _ActivePreemption] = {}

        # ---- 新增：用于 internal lane 兜底 ----
        self._ev_last_ext_lane: Optional[str] = None

        # ---- 新增：相位切换去抖动（避免来回抖）----
        # 远距离时要求稳定 switch_confirm_steps 个 step 才切换；近距离可直接切
        self.switch_confirm_steps: int = 2
        self.force_switch_distance: float = 80.0  # m，距离小于该值时相位变化立即生效
        # (tls_id, candidate_phase) -> count
        self._switch_candidate: Optional[Tuple[str, int]] = None
        self._switch_count: int = 0

    def reset(self):
        self._active.clear()
        self._ev_last_ext_lane = None
        self._switch_candidate = None
        self._switch_count = 0

    # ---------------- core API ----------------
    def override_actions(self, actions):
        """
        输入 actions（numpy array 或 list），返回覆盖后的 actions。
        """
        w = self.world
        cur_t = self._safe_time()

        # 没有 EMV/未注入/已到达：清空并原样返回
        ev_id = getattr(w, "ev_id", None)
        if not getattr(w, "ev_enable", False) or not getattr(w, "ev_injected", False):
            self.reset()
            return actions
        if ev_id is None or (hasattr(w, "_vehicle_exists") and (not w._vehicle_exists(ev_id))):
            self.reset()
            return actions

        # 计算 EMV 下一个路口与距离
        tls_id, link_index, dist = self._get_next_tls(ev_id)

        # 更新 active 列表：把“刚刚通过的路口”进入 release 倒计时
        if tls_id is not None:
            for k, v in list(self._active.items()):
                if v.until is None and k != tls_id:
                    # EMV 已经不再以该路口为 nextTLS，认为“通过”，开始释放计时
                    v.until = cur_t + max(0.0, self.release_time)
        else:
            # 没有 nextTLS（可能已接近终点），全部释放
            for k, v in list(self._active.items()):
                v.until = cur_t + max(0.0, self.release_time)

        # 清理已到期的抢占
        for k in list(self._active.keys()):
            until = self._active[k].until
            if until is not None and cur_t >= until:
                self._active.pop(k, None)

        # 触发/维持当前路口抢占
        if tls_id is not None:
            if tls_id in self._active and self._active[tls_id].until is None:
                # ---- 修复点：持续抢占期间，每一步都根据 EMV 当前车道刷新相位 ----
                self._refresh_phase_during_hold(
                    tls_id=tls_id, ev_id=ev_id, link_index=link_index, dist=dist, cur_t=cur_t
                )
            else:
                # 未激活/已进入 release：只有进入检测距离才重新激活
                if dist is not None and dist <= self.detection_distance:
                    phase = self._select_phase_for_emv(tls_id=tls_id, ev_id=ev_id, link_index=link_index)
                    if phase is not None:
                        self._active[tls_id] = _ActivePreemption(phase=int(phase), until=None)
                        # 激活时重置切换候选（避免把上一路口的候选带过来）
                        self._switch_candidate = None
                        self._switch_count = 0
                        if self.debug:
                            print(f"[EMV-preempt] activate tls={tls_id} phase={phase} dist={dist:.1f}m t={cur_t:.1f}")

        # 应用覆盖：对所有 active 路口覆盖对应 action
        if not self._active:
            return actions

        arr = np.array(actions, copy=True)
        for k, v in self._active.items():
            try:
                idx = w.id2idx[k]
            except Exception:
                continue
            if 0 <= idx < arr.shape[0]:
                arr[idx] = int(v.phase)

        return arr

    # ---------------- helpers ----------------
    def _safe_time(self) -> float:
        try:
            return float(self.world.get_current_time())
        except Exception:
            return 0.0

    def _get_next_tls(self, ev_id: str):
        """
        返回 (tls_id, link_index, dist_m)。失败则 (None, None, None)
        """
        try:
            nxt = self.world.eng.vehicle.getNextTLS(ev_id)
        except Exception:
            return None, None, None
        if not nxt:
            return None, None, None
        first = nxt[0]
        # traci: (tlsID, tlsLinkIndex, dist, state)
        try:
            tls_id = str(first[0])
            link_index = int(first[1])
            dist = float(first[2])
            return tls_id, link_index, dist
        except Exception:
            return None, None, None

    def _refresh_phase_during_hold(
        self,
        tls_id: str,
        ev_id: str,
        link_index: Optional[int],
        dist: Optional[float],
        cur_t: float,
    ):
        """
        在持续抢占（until=None）期间，每个 step 刷新相位：
        - 若 EMV 当前车道对应相位变化，则及时切换
        - 远距离：做简单去抖动；近距离：立即切换
        """
        if tls_id not in self._active:
            return
        if self._active[tls_id].until is not None:
            return

        current_phase = int(self._active[tls_id].phase)
        desired_phase = self._select_phase_for_emv(tls_id=tls_id, ev_id=ev_id, link_index=link_index)
        if desired_phase is None:
            return
        desired_phase = int(desired_phase)

        if desired_phase == current_phase:
            # 相位一致 -> 清掉候选
            self._switch_candidate = None
            self._switch_count = 0
            return

        # 近距离：立即切换（保证你说的 30m 变道能立刻纠正）
        if dist is not None and float(dist) <= float(self.force_switch_distance):
            self._active[tls_id].phase = desired_phase
            self._switch_candidate = None
            self._switch_count = 0
            if self.debug:
                print(
                    f"[EMV-preempt] switch(IMMEDIATE) tls={tls_id} {current_phase}->{desired_phase} "
                    f"dist={dist:.1f}m t={cur_t:.1f}"
                )
            return

        # 远距离：需要稳定若干步才切换（防抖）
        cand = (tls_id, desired_phase)
        if self._switch_candidate == cand:
            self._switch_count += 1
        else:
            self._switch_candidate = cand
            self._switch_count = 1

        if self._switch_count >= int(self.switch_confirm_steps):
            self._active[tls_id].phase = desired_phase
            self._switch_candidate = None
            self._switch_count = 0
            if self.debug:
                print(
                    f"[EMV-preempt] switch(STABLE) tls={tls_id} {current_phase}->{desired_phase} "
                    f"dist={(dist if dist is not None else -1):.1f}m t={cur_t:.1f}"
                )

    def _select_phase_for_emv(self, tls_id: str, ev_id: str, link_index: Optional[int]):
        """
        给定 tls_id，选择一个能放行 EMV 来向车道的“绿相位 index”（即 Intersection.green_phases 的下标）。
        """
        w = self.world
        inter = getattr(w, "id2intersection", {}).get(tls_id, None)
        if inter is None:
            return None

        # 1) 优先用 EV 当前 lane（每一步都会重读）
        start_lane = None
        try:
            start_lane = w.eng.vehicle.getLaneID(ev_id)
        except Exception:
            start_lane = None

        # 处理 internal lane：用上一条外部车道兜底
        if isinstance(start_lane, str) and start_lane.startswith(":"):
            if self._ev_last_ext_lane is not None:
                start_lane = self._ev_last_ext_lane
        else:
            if isinstance(start_lane, str) and start_lane:
                self._ev_last_ext_lane = start_lane

        # 2) 如果 lane 不可靠/不在 startlanes，尝试用 link_index -> startlane
        start_lane = self._infer_start_lane(inter, start_lane, link_index)

        if not start_lane:
            return None

        # phase_available_startlanes: list[list[lane_id]] per green phase
        try:
            for p_idx, lanes in enumerate(inter.phase_available_startlanes):
                if start_lane in lanes:
                    return int(p_idx)
        except Exception:
            return None

        return None

    @staticmethod
    def _infer_start_lane(inter: Any, ev_lane: Optional[str], link_index: Optional[int]) -> Optional[str]:
        # internal lane 不作为 startlane 匹配依据
        if isinstance(ev_lane, str) and ev_lane.startswith(":"):
            ev_lane = None

        # lane 直接可用
        if ev_lane:
            try:
                if ev_lane in getattr(inter, "startlanes", []):
                    return ev_lane
            except Exception:
                pass

        # 用 link_index 反推 controlled link 的起始车道
        if link_index is not None:
            try:
                links = getattr(inter, "lanelinks", None)
                if links and 0 <= int(link_index) < len(links):
                    one = links[int(link_index)]
                    if one and one[0]:
                        # one[0] is a tuple like (fromLane, toLane, viaLane)
                        return str(one[0][0])
            except Exception:
                pass

        # 兜底：直接返回 ev_lane（可能也能匹配）
        return ev_lane
