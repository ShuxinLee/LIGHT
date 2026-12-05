# -*- coding: utf-8 -*-
"""
PPO-based short-horizon routing guidance for Emergency Vehicle (EMV).

Location: <project_root>/EMVroute/ppo_route.py

What this module does
---------------------
At discrete decision instants (when the EMV first enters an x-meter neighborhood of
a junction), we choose a *short prefix* of outgoing edges (lookahead H junctions,
up to K candidates), then stitch a tail route to the destination using SUMO's
`simulation.findRoute`.

This keeps routing decisions local and fast, while still using dynamic traffic
signals/queues to pick the best prefix.

Train -> Test in one run (no YAML toggle needed)
------------------------------------------------
LibSignal's TSCTask runs `trainer.train()` and then `trainer.test()` in the same
Python process. To avoid the common pitfall “I trained with emv_rl_train=true but
test starts immediately so I can’t flip it to false”, this controller supports an
*automatic stage switch*:

- During training stage: sample actions (stochastic policy) + collect rollouts + PPO update.
- During testing stage: greedy actions (argmax) + no learning updates.

Stage switch is detected by counting completed episodes and comparing with
`Registry.mapping['trainer_mapping']['setting'].param['episodes']`. This works as
long as `world.reset()` calls `controller.reset_episode()` (the patched world_sumo).

Reward (unit-consistent, seconds)
---------------------------------
We minimize EMV travel time. Each decision corresponds to selecting a prefix
executed until the next decision (or until entering destination edge).

Let decision indices be k = 0,1,2,... and decision instants t_k.
Define:

- ΔT_k = t_{k+1} - t_k   (seconds)
- ΔW_k = W(t_{k+1}) - W(t_k) where W is accumulated waiting time (seconds)
- Queue (veh) -> time (s): saturation headway h_s = 3600 / s_sat (s/veh/lane),
  with s_sat in veh/h/lane. For an edge e with L_e lanes and halting q_e vehicles:
    τ_q(e) = q_e * h_s / max(L_e,1)  (seconds)

For chosen prefix P_k (excluding current edge), queue-time proxy is:
  Q_k = Σ_{e in P_k} τ_q(e)  (seconds)

Reward:
  r_k = -ΔT_k - λ_w ΔW_k - λ_q Q_k

All terms are in seconds; λ_w, λ_q are dimensionless.

Notes about v_ref
-----------------
`v_ref` is a *reference free-flow speed* used only for heuristic scaling (e.g.,
Euclidean time-to-go). It is NOT required to equal EMV maxSpeed. You may set it to
network speed limit (e.g., 13.89 m/s) or to a typical free-flow EMV speed; it only
affects a heuristic feature and candidate ranking, not SUMO's actual vehicle speed.

"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import math
import os
from datetime import datetime
from pathlib import Path

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
except Exception:  # pragma: no cover
    torch = None
    nn = None
    optim = None

try:
    import sumolib  # provided by SUMO
except Exception:  # pragma: no cover
    sumolib = None


# =============================
# Helpers
# =============================

def _get_cfg_value(cfg: Optional[Dict], key: str, default):
    """Read cfg[key] with a few common aliases."""
    if not cfg:
        return default
    if key in cfg:
        return cfg.get(key, default)

    # common EMV routing prefix
    alt = "emv_rl_" + key
    if alt in cfg:
        return cfg.get(alt, default)

    # common without rl
    alt2 = "emv_" + key
    if alt2 in cfg:
        return cfg.get(alt2, default)

    return default


def _default_log_path() -> Optional[str]:
    """Try to place logs under libsignal output dir if available; fallback to cwd."""
    try:
        from common.registry import Registry  # type: ignore

        base = getattr(Registry.mapping.get("logger_mapping", {}).get("path", None), "path", None)
        if base:
            os.makedirs(base, exist_ok=True)
            return os.path.join(base, "ppo_route.log")
    except Exception:
        pass
    try:
        return os.path.abspath("ppo_route.log")
    except Exception:
        return None


# =============================
# Config
# =============================

@dataclass
class PPORouteConfig:
    # trigger / horizon
    replan_distance: float = 200.0          # x meters to junction (lane end)
    lookahead_junctions: int = 3            # H
    max_candidates: int = 8                 # K
    min_replan_interval: float = 1.0        # seconds (throttle)

    # training schedule
    rollout_size: int = 128                # collect this many transitions before each PPO update
    final_flush: bool = True               # train once on remaining transitions when switching to TEST/end

    # progress guard (avoid detours / looping)
    enforce_progress: bool = True          # filter candidates that move away from destination
    progress_slack_s: float = 5.0          # allow this much heuristic worsening (seconds)
    # In addition to non-worsening, require a small improvement to reduce oscillations.
    # Set to 0.0 to allow equal-progress moves.
    progress_min_improve_s: float = 0.5    # seconds
    heur_weight: float = 2.0               # weight for remaining-time heuristic in fallback scoring
    fallback_to_shortest: bool = True      # if all candidates violate progress, use shortest tail route

    # Potential-based goal-progress shaping (seconds)
    # Phi(s) = -beta * h(s) where h(s) is remaining travel-time heuristic to destination.
    # Shaped reward adds: beta * (h_k - gamma*h_{k+1}).
    beta_progress: float = 1.0             # dimensionless


    # queue->time conversion (per lane saturation flow)
    sat_flow_per_lane_vph: float = 1800.0   # veh/h/lane

    # weights (dimensionless)
    lambda_wait: float = 0.5
    lambda_queue: float = 0.2

    # features / heuristics
    min_speed_eps: float = 0.5              # m/s to avoid div0
    v_ref: float = 25                    # m/s (reference speed for heuristics ONLY)
    heuristic_cache: bool = False           # cache h(s) across calls (may stale if costs change)

    # PPO routing (optional online training)
    enable_train: bool = False              # if True: train during TRAIN stage
    auto_eval_after_train: bool = True      # automatically switch to greedy/no-learn for TEST
    model_path: Optional[str] = None        # load initial weights (optional)
    save_path: Optional[str] = None         # save weights after each PPO update (optional)
    device: str = "cpu"

    # PPO hyperparams
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    ppo_epochs: int = 4
    lr: float = 3e-4
    train_batch_size: int = 64
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5

    # logging (episode-level)
    log_path: Optional[str] = None          # if endswith .log -> file; else directory
    log_rotate: bool = True                # True -> create timestamped log file per run
    log_prefix: str = 'ppo_route'          # used when log_path is a directory
    log_timefmt: str = '%Y%m%d_%H%M%S_%f'     # timestamp format for rotated logs
    log_flush: bool = True


# =============================
# Factory (for world_sumo loader)
# =============================

def build_router(world=None, cfg: Optional[Dict] = None, config: Optional[Dict] = None, **kwargs):
    """Factory for world_sumo.EMVRouteGuidance loader."""
    c = cfg or config or {}
    return PPORouteController(world=world, cfg=c)


# aliases for loader compatibility
build_route_guidance = build_router
build_emv_router = build_router


# =============================
# PPO network
# =============================

class _PolicyValueNet(nn.Module):
    """
    Scores K candidate prefixes given global features.

    Inputs:
      global: (B, G)
      cand:   (B, K, F)
      mask:   (B, K) with 1 for valid candidates else 0
    Outputs:
      logits: (B, K) masked
      value:  (B, 1)
    """

    def __init__(self, g_dim: int, f_dim: int, hidden: int = 128):
        super().__init__()
        self.g_mlp = nn.Sequential(
            nn.Linear(g_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.c_mlp = nn.Sequential(
            nn.Linear(f_dim + hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.v_head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, g, c, mask):
        gh = self.g_mlp(g)  # (B,H)
        B, K, _F = c.shape
        gh_rep = gh.unsqueeze(1).expand(B, K, gh.shape[-1])
        x = torch.cat([c, gh_rep], dim=-1)  # (B,K,F+H)
        logits = self.c_mlp(x).squeeze(-1)  # (B,K)
        logits = logits.masked_fill(mask <= 0.0, -1e9)
        value = self.v_head(gh)  # (B,1)
        return logits, value


class _RolloutBuffer:
    def __init__(self):
        self.global_feats: List[List[float]] = []
        self.cand_feats: List[List[List[float]]] = []
        self.masks: List[List[float]] = []
        self.actions: List[int] = []
        self.logps: List[float] = []
        self.values: List[float] = []
        self.rewards: List[float] = []
        self.dones: List[bool] = []

    def clear(self):
        self.__init__()


# =============================
# Controller
# =============================

class PPORouteController:
    """
    Controller interface used by world_sumo.EMVRouteGuidance (rl mode):
      - tick(ev_id, t)  OR  get_route(ev_id, t)

    This controller supports:
      - single-trigger replanning when first entering x-meter range of each junction
      - K candidate prefixes (length <= H), picked by PPO policy or a heuristic fallback
      - automatic TRAIN->TEST stage switch (sample->greedy, learn->no-learn)
    """

    # feature dims
    G = 3
    F = 8

    def __init__(self, world, cfg: Dict):
        self.world = world
        self.cfg_dict = cfg or {}

        # ---- config ----
        self.cfg = PPORouteConfig(
            replan_distance=float(_get_cfg_value(cfg, "replan_distance", 200.0)),
            lookahead_junctions=int(_get_cfg_value(cfg, "lookahead_junctions", 3)),
            max_candidates=int(_get_cfg_value(cfg, "max_candidates", 8)),
            min_replan_interval=float(_get_cfg_value(cfg, "min_replan_interval", 1.0)),
            rollout_size=int(_get_cfg_value(cfg, "rollout_size", 128)),
            final_flush=bool(_get_cfg_value(cfg, "final_flush", True)),
            enforce_progress=bool(_get_cfg_value(cfg, "enforce_progress", True)),
            progress_slack_s=float(_get_cfg_value(cfg, "progress_slack_s", 5.0)),
            progress_min_improve_s=float(_get_cfg_value(cfg, "progress_min_improve_s", 0.5)),
            heur_weight=float(_get_cfg_value(cfg, "heur_weight", 2.0)),
            fallback_to_shortest=bool(_get_cfg_value(cfg, "fallback_to_shortest", True)),
            beta_progress=float(_get_cfg_value(cfg, "beta_progress", 1.0)),
            sat_flow_per_lane_vph=float(_get_cfg_value(cfg, "sat_flow_per_lane_vph", 1800.0)),
            lambda_wait=float(_get_cfg_value(cfg, "lambda_wait", 0.5)),
            lambda_queue=float(_get_cfg_value(cfg, "lambda_queue", 0.2)),
            v_ref=float(_get_cfg_value(cfg, "v_ref", 13.89)),
            heuristic_cache=bool(_get_cfg_value(cfg, "heuristic_cache", False)),
            enable_train=bool(_get_cfg_value(cfg, "train", _get_cfg_value(cfg, "enable_train", False))),
            auto_eval_after_train=bool(_get_cfg_value(cfg, "auto_eval_after_train", True)),
            model_path=_get_cfg_value(cfg, "model_path", _get_cfg_value(cfg, "load_path", None)),
            save_path=_get_cfg_value(cfg, "save_path", None),
            device=str(_get_cfg_value(cfg, "device", "cpu")),
            log_path=_get_cfg_value(cfg, "log_path", _get_cfg_value(cfg, "emv_rl_log_path", None)),
            log_rotate=bool(_get_cfg_value(cfg, "log_rotate", True)),
            log_prefix=str(_get_cfg_value(cfg, "log_prefix", 'ppo_route')),
            log_timefmt=str(_get_cfg_value(cfg, "log_timefmt", '%Y%m%d_%H%M%S_%f')),
            log_flush=bool(_get_cfg_value(cfg, "log_flush", True)),
        )

        # If user only provides save_path for evaluation runs, auto-use it as model_path.
        # This lets you set emv_rl_train: false and keep only emv_rl_save_path in YAML.
        if (not self.cfg.enable_train) and (not self.cfg.model_path) and self.cfg.save_path:
            self.cfg.model_path = self.cfg.save_path

        self.debug = bool(_get_cfg_value(cfg, "emv_routing_debug", _get_cfg_value(cfg, "debug", False)))

        # device fallback
        if torch is not None and str(self.cfg.device).startswith('cuda'):
            try:
                if not torch.cuda.is_available():
                    if self.debug:
                        print('[PPO-Route] cuda not available, fallback to cpu')
                    self.cfg.device = 'cpu'
            except Exception:
                self.cfg.device = 'cpu'

        # ---- stage detection (train -> test) ----
        self._tsc_train_model = True
        self._tsc_test_model = True
        self._train_episodes = 0
        try:
            from common.registry import Registry  # type: ignore
            self._tsc_train_model = bool(Registry.mapping["model_mapping"]["setting"].param.get("train_model", True))
            self._tsc_test_model = bool(Registry.mapping["model_mapping"]["setting"].param.get("test_model", True))
            self._train_episodes = int(Registry.mapping["trainer_mapping"]["setting"].param.get("episodes", 0) or 0)
        except Exception:
            pass

        # routing learning active only if (cfg.enable_train and tsc_train_model)
        self._training_active = bool(self.cfg.enable_train and self._tsc_train_model)
        self._greedy_eval = not self._training_active  # greedy in test (and when no training)

        # episode counting: completed episodes so far (world episodes)
        self._started = False
        self._completed_episodes = 0

        # ---- logging ----
        self._ep_return = 0.0
        self._ep_n_decisions = 0
        base_log = self.cfg.log_path or _default_log_path()
        self._log_path = self._make_log_path(base_log)
        self._log_file = None
        if self._log_path:
            try:
                os.makedirs(os.path.dirname(self._log_path), exist_ok=True)
            except Exception:
                pass
            try:
                self._log_file = open(self._log_path, "a", encoding="utf-8")
                self._repair_log_file_if_needed()
                if self._log_file.tell() == 0:
                    self._log_file.write("# agent reason episode ep_return n_decisions emv_tt emv_wt timestamp\n")
                    if self.cfg.log_flush:
                        self._log_file.flush()
            except Exception:
                self._log_file = None

        # ---- SUMO topology cache ----
        self._net = None  # sumolib net
        self._adj: Dict[str, List[str]] = {}
        # remaining-time heuristic cache (per run)
        # key: (from_edge, dest_edge) -> float seconds
        self._h_cache: Dict[Tuple[str, str], float] = {}

        # ---- trigger state ----
        # {ev_id: {'edge': edge_id, 'in_range': bool}}
        self._range_state: Dict[str, Dict[str, object]] = {}
        self._last_plan_t: Optional[float] = None

        # ---- reward bookkeeping ----
        self._pending = None  # last decision transition (until next decision)
        self._buffer = _RolloutBuffer()
        self._last_seen_t: float = 0.0
        self._last_seen_wait: float = 0.0
        self._last_emv_tt = None  # type: Optional[float]
        self._last_emv_wt = None  # type: Optional[float]
        self._trip_done_in_ep: bool = False

        # ---- model ----
        self._model = None
        self._opt = None
        self._use_torch = (torch is not None) and (self.cfg.enable_train or (self.cfg.model_path is not None))
        if self.cfg.enable_train and torch is None:
            print('[PPO-Route] WARNING: torch is not available; routing PPO will not train and no .pt will be saved.')
        if self._use_torch:
            self._init_model()
            self._maybe_load_model(self.cfg.model_path)

    

    def _make_log_path(self, base_log: Optional[str]) -> Optional[str]:
        """Resolve log path.

        If log_rotate is True, create a timestamped log file per run:
          - If base_log endswith .log: <stem>_<ts>.log in the same directory
          - Else: treat base_log as a directory; use <log_prefix>_<ts>.log

        This prevents different training runs from appending into the same log file.
        """
        if not base_log:
            return None
        try:
            p = Path(str(base_log))
            ts = datetime.now().strftime(self.cfg.log_timefmt or '%Y%m%d_%H%M%S_%f')
            if not self.cfg.log_rotate:
                # keep user-provided behavior: append to the same file
                if p.suffix.lower() == '.log':
                    return str(p)
                # if a directory was provided, default filename
                p.mkdir(parents=True, exist_ok=True)
                return str(p / f"{self.cfg.log_prefix}.log")

            # rotate: create a timestamped file
            if p.suffix.lower() == '.log':
                out_dir = p.parent
                prefix = p.stem
            else:
                out_dir = p
                prefix = self.cfg.log_prefix or 'ppo_route'
            out_dir.mkdir(parents=True, exist_ok=True)
            return str(out_dir / f"{prefix}_{ts}.log")
        except Exception:
            return str(base_log)

    def _repair_log_file_if_needed(self) -> None:
        """Fix legacy log files that accidentally contain literal '\\n' sequences instead of newlines."""
        try:
            if not self._log_path:
                return
            p = Path(self._log_path)
            if not p.exists():
                return
            # read a small prefix to decide
            data = p.read_text(encoding="utf-8", errors="ignore")
            # If the file has almost no real newlines but contains many literal \n, repair it.
            if ("\n" not in data) and ("\\n" in data):
                data2 = data.replace("\\n", "\n")
                p.write_text(data2, encoding="utf-8")
                # Reopen file handle at end for appending
                try:
                    if getattr(self, "_log_file", None):
                        self._log_file.close()
                except Exception:
                    pass
                self._log_file = open(self._log_path, "a", encoding="utf-8")
        except Exception:
            # never break training due to log repair
            return

# =============================
    # Public hooks (called by world_sumo patched version)
    # =============================

    def reset_episode(self):
        """
        Called once per world episode (inside world.reset()).

        IMPORTANT: world.reset() closes and restarts SUMO connection; do NOT query SUMO here
        for previous-episode values. Use cached `_last_seen_t/_last_seen_wait` if needed.
        """
        # First reset call: just start accounting for episode 0
        if not self._started:
            self._started = True
            self._completed_episodes = 0
            self._ep_return = 0.0
            self._ep_n_decisions = 0
            self._pending = None
            self._range_state.clear()
            self._trip_done_in_ep = False
            return

        # End previous episode (best-effort finalize + log + train if active)
        self._finalize_pending(done=True, t_now=self._last_seen_t, wait_now=self._last_seen_wait)
        self._log_episode(reason="reset")
        # Clear cached metrics for next episode (avoid carrying old values if EV missing)
        self._last_emv_tt = None
        self._last_emv_wt = None

        self._completed_episodes += 1

        # PPO update using rollouts from previous episode
        if self._training_active:
            self._maybe_train(force=False)

        # Decide whether to switch to TEST stage (greedy + no learning)
        if (
            self.cfg.auto_eval_after_train
            and self._training_active
            and self._tsc_test_model
            and self._train_episodes > 0
            and self._completed_episodes >= self._train_episodes
        ):
            # Flush remaining rollouts before switching to TEST
            if self.cfg.final_flush:
                self._maybe_train(force=True)
                self._buffer.clear()
            # Switch stage for subsequent episodes (i.e., test)
            self._training_active = False
            self._greedy_eval = True
            # Optional: save & reload the last weights if provided
            if self.cfg.save_path:
                self._save_model(self.cfg.save_path)
                self._maybe_load_model(self.cfg.save_path)
            if self.debug:
                print(f"[PPO-Route] stage switch: TRAIN -> TEST at episode {self._completed_episodes}")

        # Reset episode counters for new episode
        self._ep_return = 0.0
        self._ep_n_decisions = 0
        self._pending = None
        self._range_state.clear()
        self._last_plan_t = None
        self._trip_done_in_ep = False
        self._last_seen_t = 0.0
        self._last_seen_wait = 0.0

    def on_ev_injected(self, ev_id: str):
        """Optional hook if world_sumo forwards it."""
        self._range_state.pop(ev_id, None)
        self._trip_done_in_ep = False

    # =============================
    # Required interface
    # =============================

    def tick(self, ev_id: str, t: float = None, **kwargs):
        edges = self.get_route(ev_id=ev_id, t=t)
        if edges:
            try:
                self.world.eng.vehicle.setRoute(ev_id, list(edges))
            except Exception as e:
                if self.debug:
                    print(f"[PPO-Route] setRoute failed: {e}")
                # Fallback: try direct shortest route to destination
                try:
                    dest_edge = getattr(self.world, 'ev_end_edge', None)
                    cur_edge = self._get_valid_edge(self.world.eng.vehicle.getRoadID(ev_id))
                    if dest_edge and cur_edge:
                        fb = self._stitch_tail([cur_edge], dest_edge, ev_id)
                        self.world.eng.vehicle.setRoute(ev_id, list(fb))
                except Exception as e2:
                    if self.debug:
                        print(f"[PPO-Route] fallback setRoute failed: {e2}")

    def get_route(self, ev_id: str, t: float = None, **kwargs) -> Optional[List[str]]:
        w = self.world
        if w is None or not ev_id:
            return None

        # Vehicle existence
        if not w._vehicle_exists(ev_id):
            return None

        # Destination edge (available from world_sumo)
        dest_edge = getattr(w, "ev_end_edge", None)
        if not dest_edge:
            return None

        # Update cached info (used for episode-end finalize)
        t_now = float(t) if t is not None else float(w.get_current_time())
        self._last_seen_t = t_now
        self._last_seen_wait = self._get_acc_wait(ev_id)
        # Cache EMV metrics (may be cleared by world.reset before reset_episode is called)
        try:
            tt = w.get_emv_travel_time()
            if tt is not None:
                self._last_emv_tt = float(tt)
        except Exception:
            pass
        try:
            wt = w.get_emv_waiting_time()
            if wt is not None:
                self._last_emv_wt = float(wt)
        except Exception:
            pass

        cur_edge = self._get_valid_edge(w.eng.vehicle.getRoadID(ev_id))
        if not cur_edge:
            return None

        # If already on destination edge, treat trip as done (stop replanning & finalize reward)
        if cur_edge == dest_edge and not self._trip_done_in_ep:
            # destination reached => remaining heuristic is 0
            self._finalize_pending(done=True, t_now=t_now, wait_now=self._last_seen_wait, h_now=0.0)
            self._trip_done_in_ep = True
            return None

        # Only plan when first entering x-meter range of current approach
        if not self._should_replan(ev_id, cur_edge, t_now):
            return None

        # Generate candidates (length <= H)
        cands = self._generate_candidates(
            cur_edge, dest_edge, H=self.cfg.lookahead_junctions, K=self.cfg.max_candidates
        )
        if not cands:
            return None

        # Build observation
        g, cand_feat, mask = self._build_observation(ev_id, cur_edge, dest_edge, cands)

        # Remaining-time heuristic at current decision edge (seconds)
        h_cur = 0.0
        try:
            h_cur = float(self._heuristic_time(cur_edge, dest_edge, ev_id))
        except Exception:
            h_cur = 0.0


        # Progress guard: avoid choosing prefixes that move away from destination.
        # We compute two masks:
        #   (1) non-worsening (h_end <= h_cur + slack)
        #   (2) improving     (h_end <= h_cur - min_improve)
        # If any improving candidates exist, we keep only them; otherwise we keep non-worsening.
        # If none remain, optionally fall back to shortest route to destination.
        if self.cfg.enforce_progress:
            slack = float(self.cfg.progress_slack_s)
            min_imp = float(self.cfg.progress_min_improve_s)
            nonworse = list(mask)
            improve = list(mask)
            for i in range(len(mask)):
                if mask[i] <= 0.0:
                    continue
                # Candidate feature 7 is the remaining-time heuristic from prefix end to destination.
                h_end = float(cand_feat[i][7])
                reached = bool(cands[i]) and (cands[i][-1] == dest_edge)
                if reached:
                    continue
                if h_end > h_cur + slack:
                    nonworse[i] = 0.0
                    improve[i] = 0.0
                elif h_end > h_cur - min_imp:
                    # does not improve enough
                    improve[i] = 0.0

            if sum(improve) > 0.0:
                mask = improve
            elif sum(nonworse) > 0.0:
                mask = nonworse
            elif self.cfg.fallback_to_shortest:
                direct = self._stitch_tail([cur_edge], dest_edge, ev_id)
                # finalize previous pending using the current heuristic (progress shaping)
                self._finalize_pending(done=False, t_now=t_now, wait_now=self._last_seen_wait, h_now=h_cur)
                # start a non-learnable pending record (for episode return bookkeeping)
                self._pending = {
                    "ev_id": ev_id,
                    "t": t_now,
                    "wait": self._last_seen_wait,
                    "queue_time": 0.0,
                    "h": h_cur,
                    "g": g,
                    "cand": cand_feat,
                    "mask": mask,
                    "a": 0,
                    "logp": 0.0,
                    "value": 0.0,
                    "learnable": False,
                }
                self._last_plan_t = t_now
                if self.debug:
                    print(f"[PPO-Route] progress-guard fallback: direct route from {cur_edge} to {dest_edge}")
                return direct

        # Choose action
        a_idx, logp, value = self._select_action(g, cand_feat, mask)

        chosen = cands[a_idx]
        prefix = [cur_edge] + list(chosen)

        # Full route = prefix + tail (findRoute once)
        full_route = self._stitch_tail(prefix, dest_edge, ev_id)

        # Queue-time proxy (seconds) for reward shaping
        qtime = self._prefix_queue_time(chosen)

        # Finalize previous transition at this decision instant (use h_cur for goal-progress shaping)
        self._finalize_pending(done=False, t_now=t_now, wait_now=self._last_seen_wait, h_now=h_cur)

        # Start new pending transition
        self._pending = {
            "ev_id": ev_id,
            "t": t_now,
            "wait": self._last_seen_wait,
            "queue_time": qtime,
            "h": h_cur,
            "g": g,
            "cand": cand_feat,
            "mask": mask,
            "a": a_idx,
            "logp": logp,
            "value": value,
            "learnable": True,
        }

        self._last_plan_t = t_now

        if self.debug:
            print(
                f"[PPO-Route] replan@t={t_now:.1f} edge={cur_edge} -> choice#{a_idx} "
                f"prefix(len={len(chosen)})={chosen} qtime={qtime:.1f}s"
            )

        return full_route

    # =============================
    # Replanning trigger (single-enter semantics)
    # =============================

    def _should_replan(self, ev_id: str, cur_edge: str, t: float) -> bool:
        w = self.world

        # Throttle
        if self._last_plan_t is not None and (t - float(self._last_plan_t)) < float(self.cfg.min_replan_interval) - 1e-9:
            return False

        # Distance to lane end (junction)
        try:
            lane_id = w.eng.vehicle.getLaneID(ev_id)
            lane_pos = float(w.eng.vehicle.getLanePosition(ev_id))
            lane_len = float(w.eng.lane.getLength(lane_id))
            dist_to_end = max(lane_len - lane_pos, 0.0)
        except Exception:
            return False

        x = float(self.cfg.replan_distance)
        in_range = dist_to_end <= x + 1e-6

        st = self._range_state.get(ev_id, {"edge": cur_edge, "in_range": False})
        if st.get("edge") != cur_edge:
            st = {"edge": cur_edge, "in_range": False}

        # Trigger only on False -> True transition
        trigger = bool(in_range) and (not bool(st.get("in_range", False)))

        st["edge"] = cur_edge
        st["in_range"] = bool(in_range)
        self._range_state[ev_id] = st

        return bool(trigger)

    # =============================
    # Topology / candidates
    # =============================

    def _ensure_net(self):
        if self._net is not None:
            return
        if sumolib is None:
            self._net = None
            return
        try:
            net_path = getattr(self.world, "net", None)
            if net_path:
                self._net = sumolib.net.readNet(net_path)
        except Exception:
            self._net = None

    @staticmethod
    def _get_valid_edge(edge_id: str) -> Optional[str]:
        if not edge_id:
            return None
        edge_id = str(edge_id)
        if edge_id.startswith(":"):
            return None
        return edge_id

    def _outgoing_edges(self, edge_id: str) -> List[str]:
        edge_id = self._get_valid_edge(edge_id)
        if not edge_id:
            return []
        if edge_id in self._adj:
            return self._adj[edge_id]

        outs: List[str] = []

        # sumolib topology
        self._ensure_net()
        if self._net is not None:
            try:
                e = self._net.getEdge(edge_id)
                out_obj = e.getOutgoing()
                cand: List[str] = []
                if isinstance(out_obj, dict):
                    for to_edge in out_obj.keys():
                        tid = to_edge.getID() if hasattr(to_edge, "getID") else str(to_edge)
                        cand.append(tid)
                else:
                    for conn in out_obj:
                        to_e = None
                        fn = getattr(conn, "getTo", None)
                        if callable(fn):
                            to_e = fn()
                        if to_e is None:
                            continue
                        tid = to_e.getID() if hasattr(to_e, "getID") else str(to_e)
                        cand.append(tid)
                outs = [x for x in cand if x and not str(x).startswith(":")]
            except Exception:
                outs = []

        self._adj[edge_id] = outs
        return outs

    def _generate_candidates(self, cur_edge: str, dest_edge: str, H: int, K: int) -> List[List[str]]:
        """
        Beam-search up to K prefixes, each of length <= H (no padding).

        We stop expanding a path once it reaches destination edge.
        """
        H = max(int(H), 1)
        K = max(int(K), 1)

        first = self._outgoing_edges(cur_edge)
        if not first:
            return []

        beam: List[Tuple[float, List[str]]] = []
        for e1 in first:
            beam.append((self._edge_cost(e1), [e1]))
        beam.sort(key=lambda x: x[0])
        beam = beam[:K]

        for _depth in range(2, H + 1):
            new_beam: List[Tuple[float, List[str]]] = []
            for cost, path in beam:
                last = path[-1]
                if last == dest_edge:
                    new_beam.append((cost, path))
                    continue
                outs = self._outgoing_edges(last)
                if not outs:
                    new_beam.append((cost + 1e3, path))
                    continue
                for nxt in outs:
                    if nxt == last or nxt in path:
                        continue
                    new_beam.append((cost + self._edge_cost(nxt), path + [nxt]))
            new_beam.sort(key=lambda x: x[0])
            beam = new_beam[:K]

        return [p[:H] for _, p in beam]

    # =============================
    # Dynamic traffic features
    # =============================

    def _edge_stats(self, edge_id: str) -> Dict[str, float]:
        """Dynamic stats (best-effort)."""
        w = self.world
        s: Dict[str, float] = {}
        try:
            s["length"] = float(w.eng.edge.getLength(edge_id))
        except Exception:
            s["length"] = 1.0
        try:
            s["lanes"] = float(w.eng.edge.getLaneNumber(edge_id))
        except Exception:
            s["lanes"] = 1.0
        try:
            s["vmax"] = float(w.eng.edge.getMaxSpeed(edge_id))
        except Exception:
            s["vmax"] = float(self.cfg.v_ref)
        try:
            s["v"] = float(w.eng.edge.getLastStepMeanSpeed(edge_id))
        except Exception:
            s["v"] = s["vmax"]
        try:
            occ = float(w.eng.edge.getLastStepOccupancy(edge_id))
            occ = occ / 100.0 if occ > 1.5 else occ
            s["occ"] = max(0.0, min(1.0, occ))
        except Exception:
            s["occ"] = 0.0
        try:
            s["halt"] = float(w.eng.edge.getLastStepHaltingNumber(edge_id))
        except Exception:
            s["halt"] = 0.0
        return s

    def _headway_s(self) -> float:
        s_sat = max(float(self.cfg.sat_flow_per_lane_vph), 1.0)
        return 3600.0 / s_sat  # s/veh/lane

    def _edge_cost(self, edge_id: str) -> float:
        """Fast cost proxy (seconds) used for candidate generation."""
        st = self._edge_stats(edge_id)
        v = max(st["v"], float(self.cfg.min_speed_eps))
        base = st["length"] / v
        hs = self._headway_s()
        qtime = st["halt"] * hs / max(st["lanes"], 1.0)
        occ_pen = 1.0 + 0.5 * st["occ"]
        return (base + qtime) * occ_pen

    def _prefix_queue_time(self, prefix: List[str]) -> float:
        hs = self._headway_s()
        qt = 0.0
        for e in prefix:
            st = self._edge_stats(e)
            qt += st["halt"] * hs / max(st["lanes"], 1.0)
        return float(qt)

    # =============================
    # Observation
    # =============================

    def _heuristic_time(self, from_edge: str, dest_edge: str, ev_id: str) -> float:
        """Remaining-time heuristic h(s) in seconds.

        We prefer SUMO's shortest-time estimate via `simulation.findRoute` because it respects
        connectivity and (depending on SUMO configuration) can reflect route costs better than
        Euclidean distance. If findRoute is unavailable, we fall back to Euclidean/v_ref.

        This heuristic is also used for the *goal-progress guard* and potential-based shaping.
        """
        k = (str(from_edge), str(dest_edge))
        if bool(getattr(self.cfg, 'heuristic_cache', False)) and k in self._h_cache:
            return float(self._h_cache[k])

        # 1) Prefer SUMO findRoute travelTime
        h = None
        try:
            vtype = None
            try:
                vtype = self.world.eng.vehicle.getTypeID(ev_id)
            except Exception:
                vtype = None
            if vtype:
                st = self.world.eng.simulation.findRoute(from_edge, dest_edge, vType=vtype)
            else:
                st = self.world.eng.simulation.findRoute(from_edge, dest_edge)
            h = float(getattr(st, "travelTime", 0.0) or 0.0)
        except Exception:
            h = None

        # 2) Fallback Euclidean/v_ref
        if h is None or h <= 0.0:
            self._ensure_net()
            if self._net is not None:
                try:
                    e_from = self._net.getEdge(from_edge)
                    e_to = self._net.getEdge(dest_edge)

                    def _pt(e):
                        shp = e.getShape()
                        return shp[-1] if shp else (0.0, 0.0)

                    x0, y0 = _pt(e_from)
                    x1, y1 = _pt(e_to)
                    d = math.hypot(x1 - x0, y1 - y0)
                    h = d / max(float(self.cfg.v_ref), 1e-6)
                except Exception:
                    h = 0.0
            else:
                h = 0.0

        h = float(h or 0.0)
        if bool(getattr(self.cfg, 'heuristic_cache', False)):
            self._h_cache[k] = h
        return h

    def _turn_features(self, edges: List[str]) -> Tuple[int, int]:
        """Approx turn counts using edge geometry (if net exists)."""
        self._ensure_net()
        if self._net is None:
            return 0, 0
        turns = 0
        uturn = 0
        try:
            for i in range(1, len(edges)):
                e0 = self._net.getEdge(edges[i - 1])
                e1 = self._net.getEdge(edges[i])

                def _ang(e):
                    shp = e.getShape()
                    if len(shp) < 2:
                        return None
                    x0, y0 = shp[-2]
                    x1, y1 = shp[-1]
                    return math.atan2(y1 - y0, x1 - x0)

                a0 = _ang(e0)
                a1 = _ang(e1)
                if a0 is None or a1 is None:
                    continue
                da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
                if abs(da) > math.radians(135):
                    uturn += 1
                elif abs(da) > math.radians(35):
                    turns += 1
        except Exception:
            return 0, 0
        return turns, 1 if uturn > 0 else 0

    def _build_observation(self, ev_id: str, cur_edge: str, dest_edge: str, cands: List[List[str]]):
        """
        global g (G=3):
          g1 = dist_ratio = d_to_junction / x
          g2 = speed_ratio = v / v_max(emv)
          g3 = heur_ratio = heuristic_time(cur_edge->dest)/60

        candidate feats f_i (F=8):
          [sum_pred_tt, sum_queue_time, mean_occ, min_speed_ratio, sum_len, turns, uturn, heur_remain]
        """
        w = self.world

        # dist ratio to junction
        dist_ratio = 1.0
        try:
            lane_id = w.eng.vehicle.getLaneID(ev_id)
            lane_pos = float(w.eng.vehicle.getLanePosition(ev_id))
            lane_len = float(w.eng.lane.getLength(lane_id))
            dist_to_end = max(lane_len - lane_pos, 0.0)
            dist_ratio = max(0.0, min(1.0, dist_to_end / max(float(self.cfg.replan_distance), 1e-6)))
        except Exception:
            pass

        # speed ratio
        speed_ratio = 1.0
        try:
            v = float(w.eng.vehicle.getSpeed(ev_id))
            v_max = float(w.eng.vehicle.getMaxSpeed(ev_id) or float(self.cfg.v_ref))
            speed_ratio = max(0.0, min(2.0, v / max(v_max, 1e-6)))
        except Exception:
            pass

        heur_remain = self._heuristic_time(cur_edge, dest_edge, ev_id)
        heur_ratio = max(0.0, min(10.0, heur_remain / 60.0))

        g = [dist_ratio, speed_ratio, heur_ratio]

        K = int(self.cfg.max_candidates)
        F = int(self.F)
        cand_mat = [[0.0] * F for _ in range(K)]
        mask = [0.0] * K

        for i, path in enumerate(cands[:K]):
            mask[i] = 1.0
            sum_tt = 0.0
            sum_qt = 0.0
            sum_len = 0.0
            occs: List[float] = []
            min_vr = 1.0

            for e in path:
                st = self._edge_stats(e)
                v = max(st["v"], float(self.cfg.min_speed_eps))
                tt = st["length"] / v
                qt = st["halt"] * self._headway_s() / max(st["lanes"], 1.0)
                sum_tt += tt
                sum_qt += qt
                sum_len += st["length"]
                occs.append(st["occ"])
                min_vr = min(min_vr, st["v"] / max(st["vmax"], 1e-6))

            mean_occ = sum(occs) / max(len(occs), 1)
            turns, uturn = self._turn_features([cur_edge] + path)
            heur2 = self._heuristic_time(path[-1], dest_edge, ev_id) if path else heur_remain

            cand_mat[i] = [
                float(sum_tt),
                float(sum_qt),
                float(mean_occ),
                float(min_vr),
                float(sum_len),
                float(turns),
                float(uturn),
                float(heur2),
            ]

        return g, cand_mat, mask

    # =============================
    # Action selection
    # =============================

    def _init_model(self):
        if torch is None:
            return
        self._model = _PolicyValueNet(g_dim=self.G, f_dim=self.F, hidden=128).to(self.cfg.device)
        if self.cfg.enable_train:
            self._opt = optim.Adam(self._model.parameters(), lr=float(self.cfg.lr))


    def _save_model(self, path: Optional[str]):
        if not path or torch is None or self._model is None:
            return
        try:
            p = Path(path)
            if p.parent:
                p.parent.mkdir(parents=True, exist_ok=True)
            # atomic save: write to temp then replace
            tmp = p.with_suffix(p.suffix + ".tmp")
            torch.save({"state_dict": self._model.state_dict()}, str(tmp))
            try:
                os.replace(str(tmp), str(p))
            except Exception:
                # fallback if replace fails on some FS
                tmp.rename(p)
            print(f"[PPO-Route] saved model: {os.path.abspath(str(p))}")
        except Exception as e:
            # Always print save failures (otherwise users think it saved)
            print(f"[PPO-Route] save failed: {e} (path={path})")

    def _maybe_load_model(self, path: Optional[str]):
        if not path or torch is None or self._model is None:
            return
        try:
            sd = torch.load(path, map_location=self.cfg.device)
            if isinstance(sd, dict) and "state_dict" in sd:
                sd = sd["state_dict"]
            self._model.load_state_dict(sd, strict=False)
            if self.debug:
                print(f"[PPO-Route] loaded model: {path}")
        except Exception as e:
            if self.debug:
                print(f"[PPO-Route] load model failed: {e}")

    def _select_action(self, g, cand_feat, mask):
        # heuristic fallback (no torch)
        if torch is None or self._model is None:
            best_i = 0
            best = 1e18
            for i in range(len(mask)):
                if mask[i] <= 0:
                    continue
                f = cand_feat[i]
                score = f[0] + f[1] + 0.2 * f[2] + float(self.cfg.heur_weight) * f[7]
                if score < best:
                    best = score
                    best_i = i
            return best_i, 0.0, 0.0

        g_t = torch.tensor([g], dtype=torch.float32, device=self.cfg.device)
        c_t = torch.tensor([cand_feat], dtype=torch.float32, device=self.cfg.device)
        m_t = torch.tensor([mask], dtype=torch.float32, device=self.cfg.device)

        with torch.no_grad():
            logits, value = self._model(g_t, c_t, m_t)
            probs = torch.softmax(logits, dim=-1)

            # training stage: sample; test stage: greedy
            if self._training_active and not self._greedy_eval:
                dist = torch.distributions.Categorical(probs)
                a = dist.sample()
                logp = dist.log_prob(a)
                return int(a.item()), float(logp.item()), float(value.item())

            a = torch.argmax(probs, dim=-1)
            return int(a.item()), 0.0, float(value.item())

    # =============================
    # Route assembly
    # =============================

    def _stitch_tail(self, prefix: List[str], dest_edge: str, ev_id: str) -> List[str]:
        """full = prefix + tail_edges (excluding duplicate start)."""
        w = self.world
        last = prefix[-1]
        vtype = None
        try:
            vtype = w.eng.vehicle.getTypeID(ev_id)
        except Exception:
            pass

        try:
            if vtype:
                st = w.eng.simulation.findRoute(last, dest_edge, vType=vtype)
            else:
                st = w.eng.simulation.findRoute(last, dest_edge)
            tail = list(getattr(st, "edges", []) or [])
        except Exception:
            tail = []

        if tail and tail[0] == last:
            tail = tail[1:]

        full = list(prefix) + tail
        full = [e for e in full if e and not str(e).startswith(":")]
        return full

    # =============================
    # Reward / PPO update
    # =============================

    def _get_acc_wait(self, ev_id: str) -> float:
        """
        Accumulated waiting time (seconds). Prefer vehicle API, fallback to world's cache.
        """
        w = self.world
        # vehicle APIs
        for fn in ("getAccumulatedWaitingTime", "getWaitingTime"):
            try:
                v = getattr(w.eng.vehicle, fn)(ev_id)
                return float(v)
            except Exception:
                continue
        # world's cache (set in world.step)
        try:
            return float(w.get_emv_waiting_time())
        except Exception:
            return 0.0

    def _finalize_pending(self, done: bool, t_now: float, wait_now: float, h_now: Optional[float] = None):
        """
        Compute reward for the previous decision and push to buffer.

        r = -ΔT - λ_w ΔW - λ_q Q
        """
        if self._pending is None:
            return

        t0 = float(self._pending["t"])
        w0 = float(self._pending["wait"])

        dt = max(float(t_now) - t0, 0.0)
        dw = max(float(wait_now) - w0, 0.0)

        r = -dt - float(self.cfg.lambda_wait) * dw - float(self.cfg.lambda_queue) * float(self._pending["queue_time"])

        # --- Goal-progress shaping (unit-consistent, seconds) ---
        # Potential: Phi(s) = -beta * h(s), where h(s) is remaining travel-time heuristic.
        # Shaped reward: r' = r + gamma*Phi(s_{k+1}) - Phi(s_k)
        #            = r + beta * (h_k - gamma*h_{k+1})
        if h_now is not None:
            try:
                h0 = float(self._pending.get("h", 0.0) or 0.0)
                beta = float(getattr(self.cfg, "beta_progress", 0.0) or 0.0)
                if beta != 0.0:
                    r += beta * (h0 - float(self.cfg.gamma) * float(h_now))
            except Exception:
                pass

        # episode stats
        self._ep_return += float(r)
        self._ep_n_decisions += 1

        # collect rollout only in training stage (and when the transition is learnable)
        if self._training_active and self._pending.get('learnable', True) and torch is not None and self._model is not None:
            self._buffer.global_feats.append(self._pending["g"])
            self._buffer.cand_feats.append(self._pending["cand"])
            self._buffer.masks.append(self._pending["mask"])
            self._buffer.actions.append(int(self._pending["a"]))
            self._buffer.logps.append(float(self._pending["logp"]))
            self._buffer.values.append(float(self._pending["value"]))
            self._buffer.rewards.append(float(r))
            self._buffer.dones.append(bool(done))

        self._pending = None

    def _maybe_train(self, force: bool = False):
        """One PPO-Clip update using the collected episode rollouts (best-effort)."""
        if not self._training_active:
            return
        if torch is None or self._model is None or self._opt is None:
            return

        n = len(self._buffer.rewards)
        if n < 4:
            return
        rollout = max(int(self.cfg.rollout_size), 4)
        if (not force) and (n < rollout):
            return

        g = torch.tensor(self._buffer.global_feats, dtype=torch.float32, device=self.cfg.device)
        c = torch.tensor(self._buffer.cand_feats, dtype=torch.float32, device=self.cfg.device)
        m = torch.tensor(self._buffer.masks, dtype=torch.float32, device=self.cfg.device)
        a = torch.tensor(self._buffer.actions, dtype=torch.int64, device=self.cfg.device)
        old_logp = torch.tensor(self._buffer.logps, dtype=torch.float32, device=self.cfg.device)
        old_v = torch.tensor(self._buffer.values, dtype=torch.float32, device=self.cfg.device)
        r = torch.tensor(self._buffer.rewards, dtype=torch.float32, device=self.cfg.device)
        d = torch.tensor(self._buffer.dones, dtype=torch.float32, device=self.cfg.device)

        # GAE-lambda advantage
        adv = torch.zeros_like(r)
        next_v = torch.tensor(0.0, device=self.cfg.device)
        last_adv = torch.tensor(0.0, device=self.cfg.device)

        for t in reversed(range(n)):
            non_terminal = 1.0 - d[t]
            delta = r[t] + float(self.cfg.gamma) * next_v * non_terminal - old_v[t]
            last_adv = delta + float(self.cfg.gamma) * float(self.cfg.gae_lambda) * non_terminal * last_adv
            adv[t] = last_adv
            next_v = old_v[t]

        ret = adv + old_v
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        idxs = torch.randperm(n, device=self.cfg.device)
        bs = min(int(self.cfg.train_batch_size), n)

        for _ in range(int(self.cfg.ppo_epochs)):
            for start in range(0, n, bs):
                mb = idxs[start:start + bs]
                logits, v = self._model(g[mb], c[mb], m[mb])
                probs = torch.softmax(logits, dim=-1)
                dist = torch.distributions.Categorical(probs)
                logp = dist.log_prob(a[mb])

                ratio = torch.exp(logp - old_logp[mb])
                clip = torch.clamp(ratio, 1.0 - float(self.cfg.clip_ratio), 1.0 + float(self.cfg.clip_ratio))
                pg_loss = -(torch.min(ratio * adv[mb], clip * adv[mb])).mean()

                v_loss = ((v.squeeze(-1) - ret[mb]) ** 2).mean()
                ent = dist.entropy().mean()

                loss = pg_loss + float(self.cfg.value_coef) * v_loss - float(self.cfg.entropy_coef) * ent

                self._opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self._model.parameters(), float(self.cfg.max_grad_norm))
                self._opt.step()
        # Save if requested
        if self.cfg.save_path:
            self._save_model(self.cfg.save_path)

        # Clear rollouts after an update
        self._buffer.clear()

    # =============================
    # Logging
    # =============================

    def _log_episode(self, reason: str = "reset"):
        """Append one line per (world) episode for plotting convergence.

        We avoid querying SUMO here because world.reset() may have already restarted SUMO and
        cleared episode-level EV metrics. Instead we use cached values updated during get_route().
        """
        if self._log_file is None:
            return
        try:
            emv_tt = None
            emv_wt = None
            # Best-effort read current values (may be None during reset); fallback to cached.
            try:
                emv_tt = self.world.get_emv_travel_time()
            except Exception:
                emv_tt = None
            try:
                emv_wt = self.world.get_emv_waiting_time()
            except Exception:
                emv_wt = None
            if emv_tt is None:
                emv_tt = self._last_emv_tt
            if emv_wt is None:
                emv_wt = self._last_emv_wt

            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            line = (
                f"pporoute {reason} {self._completed_episodes} "
                f"{self._ep_return:.6f} {self._ep_n_decisions} "
                f"{(float(emv_tt) if emv_tt is not None else 'nan')} "
                f"{(float(emv_wt) if emv_wt is not None else 'nan')} "
                f"{ts}\n"
            )
            self._log_file.write(line)
            if self.cfg.log_flush:
                self._log_file.flush()
        except Exception:
            pass

    def __del__(self):
        try:
            if getattr(self, "_log_file", None):
                self._log_file.close()
        except Exception:
            pass
