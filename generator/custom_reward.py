# generator/custom_reward.py
import numpy as np
from . import BaseGenerator
from .lane_vehicle import LaneVehicleGenerator
from utils.behavior.reward import (
    apply_behavior_reward_for_intersection,
    behavior_reward_components,
)


class CustomRewardGenerator(BaseGenerator):
    """Reward generator for one intersection.

    scheme="scheme_a":
        r_i(t) = -alpha * Q_i(t) - beta * |P_i(t)| / (N_in + N_out)

    scheme="scheme_a_emv_eta" (differential shaping):
        r_i(t) = scheme_a + emv_term (only when this intersection is within EMV upcoming TLS set S_e(t))

        emv_term_i(t) = - emv_lambda * emv_urgency * emv_sat_flow * w(d_i) * ΔD_eta,i(t)

        where:
          - d_i: remaining path distance (meters) from EMV to this traffic light (from vehicle.getNextTLS)
          - S_e(t): first K upcoming TLS from getNextTLS, optionally gated by emv_dmax (meters)
          - w(d): distance-based weight, exp(-d/kappa) or 1/(1+d/kappa); optionally normalized within S_e(t)
          - D_eta(d, v, v_ref) = max(0, d/max(v, eps) - d/v_ref)
          - ΔD_eta,i(t) = D_eta,i(t) - D_eta,i(t-Δt)
          - v_ref is configured by emv_vref_mode: "allowed" | "max" | "min_max_allowed"
    """

    SCHEMES = {
        "scheme_a": {
            "alpha": 1.0,
            "beta": 1.0,
            "clip": 200.0,   # reward clipping range [-clip, clip]; set None to disable
        },
        "scheme_a_emv_eta": {
            # base part
            "alpha": 1.0,
            "beta": 1.0,

            # EMV term
            "emv_lambda": 1.0,          # scale for EMV term
            "emv_urgency": 1.0,         # can be overwritten at runtime by world.ev_urgency if exists
            "emv_sat_flow": 1.0,        # veh/s (constant). NOTE: emv_lambda * emv_sat_flow is the effective scale

            # which upcoming TLS are in S_e(t)
            "emv_horizon": 3,           # take first K TLS from getNextTLS

            # distance-based weight
            "emv_weight_mode": "exp",    # "exp" or "inv"
            "emv_kappa": 1300.0,         # meters, controls decay
            "emv_weight_normalize": True,  # normalize weights within S_e(t) so sum(w)=1

            # ETA-delay definition
            "emv_eps_speed": 0.1,        # m/s
            "emv_dmax": None,            # meters, distance gate (None to disable)
            "emv_vref_mode": "max",      # "allowed" | "max" | "min_max_allowed"

            "clip": 200.0,
        },
    }

    def __init__(self, world, I, scheme="scheme_a"):
        self.world = world
        self.I = I
        self.scheme = scheme

        if scheme not in self.SCHEMES:
            raise ValueError(f"Unknown reward scheme: {scheme}")
        self.scheme_cfg = dict(self.SCHEMES[scheme])

        # Cache for ΔD_eta (per-intersection)
        self._eta_prev = None          # previous D_eta for THIS intersection
        self._eta_prev_ev = None       # last ev_id used
        self._eta_last_t = None        # last sim time updated
        self._eta_last_delta = 0.0     # last computed delta at _eta_last_t

        # Use existing generators to get metrics
        self._queue_gen = LaneVehicleGenerator(
            self.world, self.I, ["lane_waiting_count"],
            in_only=True, average="all", negative=False
        )
        self._pressure_gen = LaneVehicleGenerator(
            self.world, self.I, ["pressure"],
            in_only=True, average=None, negative=False
        )

    def reset(self, I=None):
        if I is not None:
            self.I = I
            self._queue_gen = LaneVehicleGenerator(
                self.world, self.I, ["lane_waiting_count"],
                in_only=True, average="all", negative=False
            )
            self._pressure_gen = LaneVehicleGenerator(
                self.world, self.I, ["pressure"],
                in_only=True, average=None, negative=False
            )

        # reset ΔD cache each episode / intersection reset
        self._eta_prev = None
        self._eta_prev_ev = None
        self._eta_last_t = None
        self._eta_last_delta = 0.0

    def generate(self):
        if self.scheme == "scheme_a":
            return self._apply_behavior_reward(self._scheme_a())
        if self.scheme == "scheme_a_emv_eta":
            return self._apply_behavior_reward(self._scheme_a_emv_eta())
        raise ValueError(f"Unknown reward scheme: {self.scheme}")

    def _behavior_reward_enabled(self):
        checker = getattr(self.world, "is_behavior_reward_enabled", None)
        if callable(checker):
            return bool(checker())
        return False

    def _behavior_reward_config(self):
        config_getter = getattr(self.world, "get_behavior_reward_config", None)
        if callable(config_getter):
            return config_getter()
        return {
            "behavior_data": getattr(self.world, "behavior_data_config", {}),
            "behavior_reward": getattr(self.world, "behavior_reward_config", {}),
        }

    def _behavior_reward_provider(self):
        provider_getter = getattr(self.world, "get_behavior_reward_provider", None)
        if callable(provider_getter):
            return provider_getter()
        return getattr(self.world, "behavior_provider", None)

    def _apply_behavior_reward(self, base_reward):
        if not self._behavior_reward_enabled():
            return base_reward
        config = self._behavior_reward_config()
        provider = self._behavior_reward_provider()
        adjusted = apply_behavior_reward_for_intersection(
            base_reward=base_reward,
            intersection_id=self.I.id,
            sim_time=self._get_sim_time(),
            behavior_provider=provider,
            config=config,
        )
        reward_cfg = config.get("behavior_reward", {})
        if reward_cfg.get("log_components", True):
            try:
                behavior = provider.get_behavior(self.I.id, self._get_sim_time())
            except Exception:
                behavior = None
            sink = getattr(self.world, "last_behavior_reward_components", None)
            if isinstance(sink, dict):
                sink[self.I.id] = behavior_reward_components(
                    base_reward, adjusted, behavior, config
                )
        return adjusted

    # -------------------------
    # Helpers: lanes / base metrics
    # -------------------------
    def _count_lanes_from_roads(self, roads):
        if not roads:
            return 0
        mapping = getattr(self.I, "road_lane_mapping", None)
        if not isinstance(mapping, dict) or not mapping:
            return 0
        return sum(len(mapping.get(r, [])) for r in roads)

    def _get_n_in_out(self):
        in_roads = getattr(self.I, "in_roads", None)
        out_roads = getattr(self.I, "out_roads", None)

        n_in = self._count_lanes_from_roads(in_roads)
        n_out = self._count_lanes_from_roads(out_roads)

        if n_in > 0 or n_out > 0:
            return n_in, n_out
        return 1, 1

    def _base_a_components(self):
        """Return (cur_q, cur_p, denom) used by scheme_a."""
        cur_p = float(self._pressure_gen.generate()[0])
        cur_q = float(self._queue_gen.generate()[0])
        n_in, n_out = self._get_n_in_out()
        denom = float(max(1, n_in + n_out))
        return cur_q, cur_p, denom

    # -------------------------
    # Helpers: EMV info
    # -------------------------
    def _get_ev_id(self):
        return getattr(self.world, "ev_id", None)

    def _ev_exists(self, ev_id):
        if ev_id is None:
            return False
        fn = getattr(self.world, "_vehicle_exists", None)
        if callable(fn):
            try:
                return bool(fn(ev_id))
            except Exception:
                return False
        # fallback
        try:
            return ev_id in set(self.world.eng.vehicle.getIDList())
        except Exception:
            return False

    def _get_sim_time(self):
        try:
            return float(self.world.eng.simulation.getTime())
        except Exception:
            return None

    def _get_next_tls_with_dist(self, ev_id, horizon):
        """Return list of (tls_id, dist_m) from current EV route."""
        try:
            items = list(self.world.eng.vehicle.getNextTLS(ev_id))  # [(tlsID, tlsIndex, dist, state), ...]
        except Exception:
            return []
        out = []
        for it in items:
            try:
                tls_id = it[0]
                dist = float(it[2])
                out.append((tls_id, dist))
            except Exception:
                continue
        if horizon is not None and horizon > 0:
            return out[: int(horizon)]
        return out

    def _weight_from_dist(self, d, mode, kappa):
        k = max(1e-6, float(kappa))
        if mode == "inv":
            return 1.0 / (1.0 + d / k)
        # default exp
        return float(np.exp(-d / k))

    def _get_v_ref(self, ev_id, mode):
        eng = self.world.eng
        v_allowed = None
        v_max = None
        try:
            v_allowed = float(eng.vehicle.getAllowedSpeed(ev_id))
        except Exception:
            v_allowed = None
        try:
            v_max = float(eng.vehicle.getMaxSpeed(ev_id))
        except Exception:
            v_max = None

        if mode == "allowed":
            return v_allowed if v_allowed is not None else (v_max if v_max is not None else 0.0)
        if mode == "max":
            return v_max if v_max is not None else (v_allowed if v_allowed is not None else 0.0)
        # default: min(max, allowed)
        if v_allowed is None and v_max is None:
            return 0.0
        if v_allowed is None:
            return float(v_max)
        if v_max is None:
            return float(v_allowed)
        return float(min(v_allowed, v_max))

    def _reset_eta_cache(self):
        self._eta_prev = None
        self._eta_prev_ev = None
        self._eta_last_t = None
        self._eta_last_delta = 0.0

    # -------------------------
    # Schemes
    # -------------------------
    def _scheme_a(self):
        alpha = float(self.scheme_cfg.get("alpha", 1.0))
        beta = float(self.scheme_cfg.get("beta", 1.0))
        clip = self.scheme_cfg.get("clip", 200.0)

        cur_q, cur_p, denom = self._base_a_components()
        r = -alpha * cur_q - beta * (abs(cur_p) / denom)

        if clip is not None and clip > 0:
            r = float(np.clip(r, -clip, clip))
        return np.array([r], dtype=np.float32)

    def _scheme_a_emv_eta(self):
        # base part (same as scheme_a)
        alpha = float(self.scheme_cfg.get("alpha", 1.0))
        beta = float(self.scheme_cfg.get("beta", 1.0))
        clip = self.scheme_cfg.get("clip", 200.0)

        cur_q, cur_p, denom = self._base_a_components()
        r = -alpha * cur_q - beta * (abs(cur_p) / denom)

        # --- EMV part: only for intersections in S_e(t) ---
        ev_id = self._get_ev_id()
        if ev_id is None or not getattr(self.world, "ev_enable", True) or not self._ev_exists(ev_id):
            self._reset_eta_cache()
            if clip is not None and clip > 0:
                r = float(np.clip(r, -clip, clip))
            return np.array([r], dtype=np.float32)

        horizon = int(self.scheme_cfg.get("emv_horizon", 3))
        tls_list = self._get_next_tls_with_dist(ev_id, horizon=horizon)
        if not tls_list:
            self._reset_eta_cache()
            if clip is not None and clip > 0:
                r = float(np.clip(r, -clip, clip))
            return np.array([r], dtype=np.float32)

        # distance gate (emv_dmax): only keep upcoming TLS within dmax
        dmax = self.scheme_cfg.get("emv_dmax", None)
        if dmax is not None:
            dmax = float(dmax)
            tls_list = [(tid, d) for tid, d in tls_list if float(d) <= dmax]
            if not tls_list:
                self._reset_eta_cache()
                if clip is not None and clip > 0:
                    r = float(np.clip(r, -clip, clip))
                return np.array([r], dtype=np.float32)

        # map tls_id -> dist
        tls2d = {tid: float(d) for tid, d in tls_list}

        my_tls = getattr(self.I, "id", None)
        if my_tls not in tls2d:
            self._reset_eta_cache()
            if clip is not None and clip > 0:
                r = float(np.clip(r, -clip, clip))
            return np.array([r], dtype=np.float32)

        d = float(tls2d[my_tls])

        # weight based on distance (auto)
        w_mode = str(self.scheme_cfg.get("emv_weight_mode", "exp")).lower()
        kappa = float(self.scheme_cfg.get("emv_kappa", 1300.0))
        weights = {tid: self._weight_from_dist(float(dd), w_mode, kappa) for tid, dd in tls_list}

        if bool(self.scheme_cfg.get("emv_weight_normalize", True)):
            s = float(sum(weights.values()))
            if s > 0:
                for k in list(weights.keys()):
                    weights[k] = weights[k] / s

        w_i = float(weights.get(my_tls, 0.0))

        # ETA delay using remaining distance
        eps_v = float(self.scheme_cfg.get("emv_eps_speed", 0.1))
        try:
            v = float(self.world.eng.vehicle.getSpeed(ev_id))
        except Exception:
            v = 0.0
        v_eff = max(v, eps_v)

        vref_mode = str(self.scheme_cfg.get("emv_vref_mode", "min_max_allowed")).lower()
        v_ref = float(self._get_v_ref(ev_id, vref_mode))
        v_ref = max(v_ref, eps_v)

        # ΔD_emv = Δt * max(0, 1 - v/v_ref)  (incremental delay shaping)
        t = self._get_sim_time()
        if t is not None and self._eta_last_t is not None and t == self._eta_last_t and self._eta_prev_ev == ev_id:
            delay_inc = float(self._eta_last_delta)
        else:
            dt = None
            if t is not None and self._eta_last_t is not None:
                dt = float(t - self._eta_last_t)
            if dt is None or dt <= 0:
                dt = float(getattr(self.world, "step_length", 1.0))

            delay_inc = float(dt) * max(0.0, 1.0 - float(v_eff) / float(v_ref))
            self._eta_prev_ev = ev_id
            self._eta_last_t = t
            self._eta_last_delta = float(delay_inc)
        # scale
        emv_lambda = float(self.scheme_cfg.get("emv_lambda", 1.0))
        sat_flow = float(self.scheme_cfg.get("emv_sat_flow", 1.0))
        urgency = float(getattr(self.world, "ev_urgency", self.scheme_cfg.get("emv_urgency", 1.0)))

        emv_term = - emv_lambda * urgency * sat_flow * w_i * delay_inc
        r = r + emv_term

        if clip is not None and clip > 0:
            r = float(np.clip(r, -clip, clip))
        return np.array([r], dtype=np.float32)
