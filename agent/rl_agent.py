# python
from . import BaseAgent
from common.registry import Registry
import gym
# 生成器模块：为不同的交通指标提供统一的抽象接口
# IntersectionVehicleGenerator 当前未在本类中使用，可用于扩展（如统计通过车流等）
from generator import LaneVehicleGenerator, IntersectionPhaseGenerator, IntersectionVehicleGenerator
import random
import numpy as np


@Registry.register_model('rl')
class RLAgent(BaseAgent):
    """
    RLAgent
    基础强化学习交通灯智能体：
    1. 不包含具体学习逻辑（仅提供环境交互接口）
    2. 使用生成器获取观测、奖励与统计指标
    3. 默认策略为随机采样，可被继承扩展（如 DQN/MADDPG 等）
    """
    def __init__(self, world, intersection_ids):
        """
        初始化智能体

        :param world: 仿真世界对象（封装路网、仿真引擎等）
        :param intersection_ids: 路口 ID（当前智能体控制的单一路口标识）
        """
        super().__init__(world)
        # 绑定路口唯一 ID
        self.id = intersection_ids
        # 通过 ID 获取路口对象（包含车道、相位、拓扑等信息）
        self.inter_obj = self.world.id2intersection[self.id]

        # 动作空间：离散，长度等于该路口的信号配时相位数量
        # gym.spaces.Discrete(n) 会生成 [0, n-1] 的合法动作集合
        self.action_space = gym.spaces.Discrete(len(self.inter_obj.phases))

        # 观测生成器：统计进入车道上的车辆数（lane_count）
        # average=None 表示返回逐车道原始向量，不做聚合
        self.ob_generator = LaneVehicleGenerator(
            self.world, self.inter_obj,
            ["lane_count"], in_only=True, average=None
        )

        # 相位生成器：返回当前相位编号（cur_phase），negative=False 表示不取负
        self.phase_generator = IntersectionPhaseGenerator(
            self.world, self.inter_obj,
            ['phase'], targets=['cur_phase'], negative=False
        )

        # 奖励生成器：统计进入车道的等待车辆数（lane_waiting_count），
        # average="all" 表示对所有车道求平均；negative=True 用作最小化目标（等待越少奖励越大）
        self.reward_generator = LaneVehicleGenerator(
            self.world, self.inter_obj,
            ["lane_waiting_count"], in_only=True, average="all",
            negative=True
        )

        # 队列长度生成器：与奖励类似，但不取负、不过平均（保留每车道队列，后续再聚合）
        self.queue = LaneVehicleGenerator(
            self.world, self.inter_obj,
            ["lane_waiting_count"], in_only=True,
            negative=False
        )

        # 延误生成器：统计平均延误（lane_delay），用于性能评估
        self.delay = LaneVehicleGenerator(
            self.world, self.inter_obj,
            ["lane_delay"], in_only=True, average="all",
            negative=False
        )

    def get_ob(self):
        """
        获取观测向量（当前路口每个进入车道车辆数）

        :return: ndarray，形如 [c_lane1, c_lane2, ...]
        """
        return self.ob_generator.generate()

    def get_phase(self):
        """
        获取当前信号相位编号

        :return: list 或 ndarray，通常长度为 1，包含当前相位索引
        """
        return self.phase_generator.generate()

    def get_reward(self):
        """
        获取当前奖励（基于等待车辆数的负值）

        :return: float，单值（内部断言长度为1后取出）
        """
        reward = self.reward_generator.generate()
        assert len(reward) == 1, "奖励向量长度异常，应为1"
        return reward[0]

    def get_action(self):
        """
        使用 gym 的动作空间接口进行随机采样（与 sample() 功能类似）

        :return: int，离散动作（相位索引）
        """
        return self.action_space.sample()

    def sample(self):
        """
        纯随机动作采样（手动实现）；与 get_action 逻辑重复
        可在扩展时替换为策略网络输出

        :return: int，随机相位索引
        """
        return random.randint(0, self.action_space.n - 1)

    def get_queue(self):
        """
        获取路口总队列长度（所有进入车道等待车辆数之和）

        :return: int 或 float，总和
        """
        queue_raw = self.queue.generate()          # 原始每车道等待数
        queue_total = np.sum(np.squeeze(np.array(queue_raw)))
        return queue_total

    def get_delay(self):
        """
        获取当前路口平均（或总）延误指标

        :return: float，延误值（生成器内部已做平均）
        """
        delay_raw = self.delay.generate()
        delay_total = np.sum(np.squeeze(np.array(delay_raw)))
        return delay_total

    # 预留的策略决策接口，可在子类中实现（例如 DQN/MADDPG 等）
    """
    def choose(self, **kwargs):
        raise NotImplementedError
    """