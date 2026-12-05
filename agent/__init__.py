import torch  # Load torch before gym-based agents to avoid Windows DLL load-order issues.

from .base import BaseAgent
from .rl_agent import RLAgent
from .maxpressure import MaxPressureAgent
try:
    from .colight import CoLightAgent
except ModuleNotFoundError as exc:
    if exc.name != "torch_scatter":
        raise
    CoLightAgent = None
from .dqn import DQNAgent
from .bha_ddqn import BHADDQNAgent
from .sotl import SOTLAgent
from .frap import FRAP_DQNAgent
from .ppo_pfrl import IPPO_pfrl
# from .maddpg import MADDPGAgent
from .maddpg_v2 import MADDPGAgent
from .magd import MAGDAgent
from .presslight import PressLightAgent
from .fixedtime import FixedTimeAgent
from .mplight import MPLightAgent
from .ma2c import MA2CAgent
from .mappo import MAPPOAgent
from .ppo import PPOAgent
from .bcg_ppo import BCGPPOAgent
from .dbh_ppo_v2 import (
    PPOAdvancedStateAgent,
    DBHFiLMPPOAgent,
    DBHExpertsPPOAgent,
    DBHLaneCountFiLMPPOAgent,
)
from .shared_ppo import SharedPPOAgent
from .shared_dbh_ppo import SharedDBHFiLMPPOAgent
from .shared_dbh_logit_ppo import SharedDBHLogitResidualPPOAgent
from .shared_dbh_critic_ppo import SharedDBHCriticFiLMPPOAgent
from .shared_dbh_online_vtype_ppo import SharedDBHOnlineVTypeFiLMPPOAgent
from .shared_pressure_residual_ppo import SharedPressureResidualPPOAgent
from .shared_temporal_delta_ppo import SharedTemporalDeltaPPOAgent
from .shared_centralized_critic_ppo import SharedCentralizedCriticPPOAgent
from .shared_local_neighbor_ppo import SharedLocalNeighborPPOAgent
from .shared_recurrent_ppo import SharedRecurrentPPOAgent
from .shared_local_adapter_ppo import SharedLocalAdapterPPOAgent
from .shared_local_critic_head_ppo import SharedLocalCriticHeadsPPOAgent
from .shared_phase_behavior_residual_ppo import SharedPhaseBehaviorResidualPPOAgent
from .phase_behavior_residual_ppo import PhaseBehaviorResidualPPOAgent
from .maddpg import MADDPGAgent
from .dp_tsr import DPTSRAgent

# from .ppo_pfrl import IPPO_pfrl
