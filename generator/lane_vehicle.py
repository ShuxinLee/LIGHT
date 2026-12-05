import numpy as np
from . import BaseGenerator
from world import world_sumo #, world_openengine
from utils.behavior.observation import append_behavior_features_to_observation
from utils.behavior.reward import (
    apply_behavior_reward_for_intersection,
    behavior_reward_components,
)


class LaneVehicleGenerator(BaseGenerator):
    '''
    针对的是单个交叉口
    Generate state or reward based on statistics of lane vehicles.

    :param world: World object
    :param I: Intersection object
    :param fns: list of statistics to get, currently support "lane_count", "lane_waiting_count" , "lane_waiting_time_count", "lane_delay", "lane_pressure" and "pressure". 
        "lane_count": get number of running vehicles on each lane. 
        "lane_waiting_count": get number of waiting vehicles(speed less than 0.1m/s) on each lane. 
        "lane_waiting_time_count": get the sum of waiting time of vehicles on the lane since their last action. 
        "lane_delay": the delay of each lane: 1 - lane_avg_speed/speed_limit.
        "lane_pressure": the number of vehicles that in the in_lane minus number of vehicles that in out_lane.
        "pressure": difference of vehicle density between the in-coming lane and the out-going lane.

    :param in_only: boolean, whether to compute incoming lanes only. 
    :param average: None or str, None means no averaging, 
        "road" means take average of lanes on each road, 
        "all" means take average of all lanes.
    :param negative: boolean, whether return negative values (mostly for Reward).
    '''
    def __init__(
        self,
        world,
        I,
        fns,
        in_only=False,
        average=None,
        negative=False,
        append_behavior_state=None,
        apply_behavior_reward=None,
    ):
        self.world = world
        self.I = I

        # get lanes of intersections
        self.lanes = []
        if in_only:
            roads = I.in_roads
        else:
            roads = I.roads

        # ---------------------------------------------------------------------
        # # resort roads order to NESW
        # if self.I.lane_order_cf != None or self.I.lane_order_sumo != None:
        #     tmp = []
        #     if isinstance(world, world_sumo.World):
        #         for x in ['N', 'E', 'S', 'W']:
        #             if self.I.lane_order_sumo[x] != -1:
        #                 tmp.append(roads[self.I.lane_order_sumo[x]])
        #             # else:
        #             #     tmp.append('padding_roads')
        #         roads = tmp

        #         # TODO padding roads into 12 dims
        #         for r in roads:
        #             if not self.world.RIGHT:
        #                 tmp = sorted(I.road_lane_mapping[r], key=lambda ob: int(ob[-1]), reverse=True)
        #             else:
        #                 tmp = sorted(I.road_lane_mapping[r], key=lambda ob: int(ob[-1]))
        #             self.lanes.append(tmp)

        #     elif isinstance(world, world_cityflow.World):
        #         for x in ['N', 'E', 'S', 'W']:
        #             if self.I.lane_order_cf[x] != -1:
        #                 tmp.append(roads[self.I.lane_order_cf[x]])
        #             # else:
        #             #     tmp.append('padding_roads')
        #         roads = tmp

        #         # TODO padding roads into 12 dims
        #         for road in roads:
        #             from_zero = (road["startIntersection"] == I.id) if self.world.RIGHT else (road["endIntersection"] == I.id)
        #             self.lanes.append([road["id"] + "_" + str(i) for i in range(len(road["lanes"]))[::(1 if from_zero else -1)]])

        #     else:
        #         raise Exception('NOT IMPLEMENTED YET')
        
        # else:
        #     if isinstance(world, world_sumo.World):
        #         for r in roads:
        #             if not self.world.RIGHT:
        #                 tmp = sorted(I.road_lane_mapping[r], key=lambda ob: int(ob[-1]), reverse=True)
        #             else:
        #                 tmp = sorted(I.road_lane_mapping[r], key=lambda ob: int(ob[-1]))
        #             self.lanes.append(tmp)
        #             # TODO: rank lanes by lane ranking [0,1,2], assume we only have one digit for ranking
        #     elif isinstance(world, world_cityflow.World):
        #         for road in roads:
        #             from_zero = (road["startIntersection"] == I.id) if self.world.RIGHT else (road["endIntersection"] == I.id)
        #             self.lanes.append([road["id"] + "_" + str(i) for i in range(len(road["lanes"]))[::(1 if from_zero else -1)]])
            
        #     else:
        #         raise Exception('NOT IMPLEMENTED YET')


            

        # ---------------------------------------------------------------------------------------------------------------
        # TODO: register it in Registry
        # 对车道进行排序
        if isinstance(world, world_sumo.World):
            for r in roads:
                if not self.world.RIGHT:
                    tmp = sorted(I.road_lane_mapping[r], key=lambda ob: int(ob[-1]), reverse=True)
                else:
                    tmp = sorted(I.road_lane_mapping[r], key=lambda ob: int(ob[-1]))
                self.lanes.append(tmp)
                # TODO: rank lanes by lane ranking [0,1,2], assume we only have one digit for ranking
        elif isinstance(world, world_cityflow.World):
            for road in roads:
                from_zero = (road["startIntersection"] == I.id) if self.world.RIGHT else (road["endIntersection"] == I.id)
                self.lanes.append([road["id"] + "_" + str(i) for i in range(len(road["lanes"]))[::(1 if from_zero else -1)]])
        # ---------------------------------------------------------------------------------------------------------------
        
        # elif isinstance(world, world_openengine.World):
        #     for r in roads:
        #         if self.world.RIGHT:
        #             tmp = sorted(I.road_lane_mapping[r], key=lambda ob: int(str(ob)[-1]), reverse=True)
        #         else:
        #             tmp = sorted(I.road_lane_mapping[r], key=lambda ob: int(str(ob)[-1]))
        #         self.lanes.append(tmp)
        else:
            raise Exception('NOT IMPLEMENTED YET')

        # subscribe functions
        self.world.subscribe(fns)
        self.fns = fns

        # calculate result dimensions
        # 确定该生成器输出向量的最终维度(ob_length)
        # size = 所有车道列表长度之和（按之前排序后的每条道路的车道数累加）
        size = sum(len(x) for x in self.lanes)
        if average == "road":
            size = len(roads)
        elif average == "all":
            size = 1
        self.base_ob_length = len(fns) * size
        if self.base_ob_length == 3:
            self.base_ob_length = 4
        self.append_behavior_state = self._resolve_behavior_state_append(
            append_behavior_state, fns, average, negative
        )
        self.apply_behavior_reward = self._resolve_behavior_reward_apply(
            apply_behavior_reward, negative
        )
        self.ob_length = self.base_ob_length + self._behavior_state_dim()

        self.average = average
        self.negative = negative

    def _resolve_behavior_state_append(self, requested, fns, average, negative):
        if requested is not None:
            return bool(requested)
        # Stage 3A appends behavior only to lane-count observations. Reward and
        # metric generators keep their original values even when behavior_state is enabled.
        return list(fns) == ["lane_count"] and average is None and not negative

    def _resolve_behavior_reward_apply(self, requested, negative):
        if requested is not None:
            return bool(requested)
        # Existing reward generators in this repo use negative=True for
        # congestion costs. Behavior reward only scales those finished rewards.
        return bool(negative)

    def _behavior_state_enabled(self):
        if not self.append_behavior_state:
            return False
        checker = getattr(self.world, "is_behavior_state_enabled", None)
        if callable(checker):
            return bool(checker())
        return False

    def _behavior_state_dim(self):
        if not self._behavior_state_enabled():
            return 0
        dim_getter = getattr(self.world, "get_behavior_state_dim", None)
        if callable(dim_getter):
            return int(dim_getter())
        return 4

    def _behavior_state_config(self):
        config_getter = getattr(self.world, "get_behavior_observation_config", None)
        if callable(config_getter):
            return config_getter()
        return {
            "behavior_data": getattr(self.world, "behavior_data_config", {}),
            "behavior_state": getattr(self.world, "behavior_state_config", {}),
        }

    def _behavior_provider(self):
        provider_getter = getattr(self.world, "get_behavior_observation_provider", None)
        if callable(provider_getter):
            return provider_getter()
        return getattr(self.world, "behavior_provider", None)

    def _simulation_time(self):
        time_getter = getattr(self.world, "get_current_time", None)
        if callable(time_getter):
            return time_getter()
        return 0

    def _behavior_reward_enabled(self):
        if not self.apply_behavior_reward:
            return False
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

    def _log_behavior_reward(self, base_reward, adjusted_reward):
        config = self._behavior_reward_config()
        reward_cfg = config.get("behavior_reward", {})
        if not reward_cfg.get("log_components", True):
            return
        provider = self._behavior_reward_provider()
        if provider is None:
            return
        try:
            behavior = provider.get_behavior(self.I.id, self._simulation_time())
        except Exception:
            behavior = None
        sink = getattr(self.world, "last_behavior_reward_components", None)
        if isinstance(sink, dict):
            sink[self.I.id] = behavior_reward_components(
                base_reward, adjusted_reward, behavior, config
            )

    def generate(self):
        '''
        generate
        Generate state or reward based on current simulation state.
        
        :param: None
        :return ret: state or reward

        从world按订阅的统计项fns获取当前路口相关车道或路口级指标数据。
        对每个统计函数遍历self.lanes按车道或按道路/整体(average策略)做均值聚合。
        特殊处理pressure这类以路口为键的数据，直接取该路口值。
        若average == "all"再对该函数结果整体做一次均值。
        若negative为真，将结果取相反数。
        对输出长度为2或3的结果做零填充到4维，保证下游维度统一。
        返回最终观测/奖励向量numpy.ndarray。

        '''
        results = [self.world.get_info(fn) for fn in self.fns]

        #need modification here

        ret = np.array([])
        for i in range(len(self.fns)):
            result = results[i]

            # pressure returns result of each intersections, so return directly
            if self.I.id in result:
                ret = np.append(ret, result[self.I.id])
                continue
            fn_result = np.array([])

            for road_lanes in self.lanes:
                road_result = []
                for lane_id in road_lanes:
                    road_result.append(result[lane_id])
                if self.average == "road" or self.average == "all":
                    road_result = np.mean(road_result)
                else:
                    road_result = np.array(road_result)
                fn_result = np.append(fn_result, road_result)
            
            if self.average == "all":
                fn_result = np.mean(fn_result)
            ret = np.append(ret, fn_result)
        if self.negative:
            ret = ret * (-1)
        origin_ret = ret
        if len(ret) == 3:
            ret_list = list(ret)
            ret_list.append(0)
            ret = np.array(ret_list)
        if len(ret) == 2:
            ret_list = list(ret)
            ret_list.append(0)
            ret_list.append(0)
            ret = np.array(ret_list)
        if self._behavior_state_enabled():
            ret = append_behavior_features_to_observation(
                observation=ret,
                intersection_id=self.I.id,
                sim_time=self._simulation_time(),
                behavior_provider=self._behavior_provider(),
                config=self._behavior_state_config(),
            )
        if self._behavior_reward_enabled():
            base_ret = ret.copy()
            ret = apply_behavior_reward_for_intersection(
                base_reward=ret,
                intersection_id=self.I.id,
                sim_time=self._simulation_time(),
                behavior_provider=self._behavior_reward_provider(),
                config=self._behavior_reward_config(),
            )
            self._log_behavior_reward(base_ret, ret)
        return ret

if __name__ == "__main__":
    from world.world_cityflow import World
    world = World("examples/configs.json", thread_num=1)
    laneVehicle = LaneVehicleGenerator(world, world.intersections[0], ["count"], False, "road")
    for _ in range(100):
        world.step()
    print(laneVehicle.generate())
