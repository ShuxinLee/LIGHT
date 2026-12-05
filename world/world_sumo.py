"""
Part of this code is borrowed from RESCO: https://github.com/Pi-Star-Lab/RESCO
"""

import os
import sys
from math import atan2, pi
import xml.etree.cElementTree as ET

if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
else:
    sys.exit('No SUMO in environment path')
from common.registry import Registry

import json
import re
import copy

import sumolib
import libsumo
import traci

# ===================== EMV Preemption Module =====================
# 在世界模型中可选启用应急车辆信号抢占（侵入式抢占/不抢占等）。
# 具体逻辑在项目根目录 EMVpreemption/preemption.py 中实现。
try:
    from EMVpreemption.preemption import build_preemption_controller
except Exception:
    build_preemption_controller = None
# ================================================================

# ===================== Emergency Vehicle Injection (edit here) =====================
# 说明：你不想修改 configs/sim/*.cfg(JSON) 文件，因此把应急车注入参数直接写在 world_sumo.py 里。
# 触发逻辑：仿真时间 >= depart_time(秒) 时，运行时注入 1 辆应急车（只注入一次，失败会自动重试）。
# 路线：注入后可选 changeTarget 到 end_edge；是否调用 rerouteTraveltime 可开关（默认关闭，避免干扰后续自定义路径诱导）。
EV_CONFIGS = {
    # network 字段来自 configs/sim/*.cfg(JSON) 里的 "network"，例如你截图里的 "hz4x4"
    "changsha4x4": {
        "enable": True,           # 需要启用时改为 True
        "depart_time": 1200,       # 20min = 1200s
        "id": "ev0",
        "type": "emergency",     # 必须与 .rou.xml 里的 <vType id="emergency" .../> 一致
        "start_edge": "-E2",        # 建议填你 rou 实验验证过的起点 edge id（左上角附近）
        "end_edge": "E23",          # 建议填终点 edge id（右下角附近）
        # "start_edge": "road_0_4_0",
        # "end_edge": "road_4_1_0",
        "auto_pick_corners": True, # 若 start/end 未填写，则尝试按几何坐标自动选“左上/右下”边
        "departLane": "best",
        "departPos": "free",
        "departSpeed": "max",
        "use_change_target": True,
        "use_reroute_traveltime": False
    }
}
# ================================================================================


def _config_bool(value, default=False):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in ("1", "true", "yes", "y", "on")


def _registered_world_params():
    params = {}
    for key in ("setting", "yaml_setting"):
        try:
            value = Registry.mapping["world_mapping"][key].param
        except Exception:
            value = {}
        if isinstance(value, dict):
            params.update(value)
    return params


def _registered_world_bool(name, default=False):
    return _config_bool(_registered_world_params().get(name, default), default)


def _registered_world_dict(name):
    value = _registered_world_params().get(name, {})
    return value if isinstance(value, dict) else {}


class Intersection(object):
    '''
    Intersection Class is mainly used for describing crossing information and defining acting methods.
    封装单个路口的拓扑、信号相位与观测逻辑，为上层 World 提供路口级数据与相位控制接口。
    '''
    def __init__(self, id, world, phases):
        self.id = id
        self.world = world
        self.eng = self.world.eng
        self.lanes = []
        self.roads = []
        self.outs = []
        self.directions = []
        self.out_roads = []
        self.in_roads = []
        self.road_lane_mapping = {}
        self.interface_flag = world.interface_flag

        # map_name = Registry.mapping['world_mapping']['setting'].param['network']
        # self.lane_order_cf = None
        # self.lane_order_sumo = None
        # if 'signal_config' in Registry.mapping['world_mapping']['setting'].param.keys():
        #     if 'N' in Registry.mapping['world_mapping']['setting'].param['signal_config'][map_name]['cf_order'].keys():
        #         self.lane_order_cf = Registry.mapping['world_mapping']['setting'].param['signal_config'][map_name]['cf_order']
        #         self.lane_order_sumo = Registry.mapping['world_mapping']['setting'].param['signal_config'][map_name]['sumo_order']
        #     else:
        #         if self.id in Registry.mapping['world_mapping']['setting'].param['signal_config'][map_name]['cf_order'].keys():
        #             self.lane_order_cf = Registry.mapping['world_mapping']['setting'].param['signal_config'][map_name]['cf_order'][self.id]
        #             self.lane_order_sumo = Registry.mapping['world_mapping']['setting'].param['signal_config'][map_name]['sumo_order'][self.id]
        #         else:
        #             self.lane_order_cf = Registry.mapping['world_mapping']['setting'].param['signal_config'][map_name]['cf_order'][self.id[3:]] # exclude 'GS_'
        #             self.lane_order_sumo = Registry.mapping['world_mapping']['setting'].param['signal_config'][map_name]['sumo_order'][self.id[3:]]

        # links and phase information of each intersection
        self.current_phase = 0
        self.virtual_phase = 0  # see yellow phase as the same phase after changing
        self.next_phase = 0
        self.current_phase_time = 0

        self.yellow_phase_time = (
            world.strict_yellow_duration_seconds
            if world.strict_signal_transition
            else min([i.duration for i in self.eng.trafficlight.getAllProgramLogics(self.id)[0].phases])
        )
        self._strict_green_action = 0
        self._strict_transition_target = None
        self._strict_transition_elapsed = 0.0
        self.map_name = world.map  # TODO: try to add it to Registry later

        # 构建路口的拓扑结构,解析 SUMO 信号灯控制的车道连接关系并建立道路-车道映射
        self.lanelinks = world.eng.trafficlight.getControlledLinks(self.id)
        for link in self.lanelinks:
            # skip if empty link
            if not link:
                continue
            link = link[0]
            if link[0][:-2] not in self.road_lane_mapping.keys():
                self.road_lane_mapping.update({link[0][:-2]: []})  # assume less than 9 lanes in each road
                self.road_lane_mapping[link[0][:-2]].append(link[0])
                self.roads.append(link[0][:-2])
                self.outs.append(False)
                road = self.eng.lane.getShape(link[0])
                self.directions.append(self._get_direction(road, False))
            elif link[0][:-2] in self.road_lane_mapping.keys() and link[0] not in self.road_lane_mapping[link[0][:-2]]:
                self.road_lane_mapping[link[0][:-2]].append(link[0])
            if link[1][:-2] not in self.road_lane_mapping.keys():
                self.road_lane_mapping.update({link[1][:-2]: []})  # assume less than 9 lanes in each road
                self.road_lane_mapping[link[1][:-2]].append(link[1])
                self.roads.append(link[1][:-2])
                self.outs.append(True)
                road = self.eng.lane.getShape(link[1])
                self.directions.append(self._get_direction(road, True))
            elif link[1][:-2] in self.road_lane_mapping.keys() and link[1] not in self.road_lane_mapping[link[1][:-2]]:
                self.road_lane_mapping[link[1][:-2]].append(link[1])
        # 整理车道列表并确保顺序一致性
        self._sort_roads()
        for key in self.road_lane_mapping.keys():
            for lane in self.road_lane_mapping[key]:
                self.lanes.append(lane)

        # 为每个绿灯相位提取其可放行的车道连接，并生成后续加入黄灯过渡所需的数据结构
        self.green_phases = phases
        self.phases = [i for i in range(len(phases))]
        self.phase_available_startlanes = []
        self.startlanes = []
        self.phase_available_lanelinks = []
        for r, p in enumerate(self.green_phases):
            tmp_lanelinks = []
            tmp_startane = []
            for n, i in enumerate(p.state):
                if i == 'G' or i == 's':
                    # skip if empty link
                    links = self.world.eng.trafficlight.getControlledLinks(self.id)
                    
                    # links = links[n]
                    if n >= len(links):
                        break
                    else:
                        links = links[n]
                                            
                    if not links:
                        continue
                    links = links[0]
                    tmp_lanelinks.append([links[0], links[1]])
                    if links[0] not in tmp_startane:
                        tmp_startane.append(links[0])
                    if links[0] not in self.startlanes:
                        self.startlanes.append(links[0])
            self.phase_available_startlanes.append(tmp_startane)
            self.phase_available_lanelinks.append(tmp_lanelinks)

        # 基于已生成的绿灯相位自动插入黄灯过渡，构造并注册一个新的信号程序，并将路口切换到该程序执行
        self.full_phases, self.yellow_dict = self.create_yellows(self.green_phases, self.yellow_phase_time, self.interface_flag)
        # programs = self.eng.trafficlight.getAllProgramLogics(self.id)
        tl_id = self.id + "_rl"
        logic = self.eng.trafficlight.Logic(tl_id, 0, 0, self.full_phases)
        self.eng.trafficlight.setProgramLogic(self.id, logic)
        self.eng.trafficlight.setProgram(self.id, tl_id)

        # dictionary of remembered features
        self.waiting_times = dict()
        self.full_observation = None
        self.last_step_vehicles = None

        # TODO: check .signals .full_observation .last_stet_vehicles need to be set or not

    def _sort_roads(self):
        '''
        按照方向角度和进/出属性对道路进行排序,确保路口拓扑结构的一致性
        _sort_roads
        Sort roads information by arranging an order.
        
        :param: None
        :return: None
        '''
        order = sorted(range(len(self.roads)),
                       key=lambda i: (self.directions[i],
                                      self.outs[i] if self.world.RIGHT else not self.outs[i]))
        self.roads = [self.roads[i] for i in order]
        self.directions = [self.directions[i] for i in order]
        self.outs = [self.outs[i] for i in order]
        self.out_roads = [self.roads[i] for i, x in enumerate(self.outs) if x]
        self.in_roads = [self.roads[i] for i, x in enumerate(self.outs) if not x]  # TODO: check if its 4

    def reset(self):
        '''
        reset
        Reset information, including current_phase, full_observation and last_step_vehicles, etc.
        
        :param: None
        :return: None
        '''
        self.current_phase_time = 0
        self.virtual_phase = 0
        self.next_phase = 0
        self.waiting_times = dict()
        self.full_observation = None
        self.last_step_vehicles = None
        self.current_phase = self.get_current_phase()
        self._strict_green_action = int(self.current_phase)
        self._strict_transition_target = None
        self._strict_transition_elapsed = 0.0
        # eng is set in world
        programs = self.eng.trafficlight.getAllProgramLogics(self.id)
        logic = programs[0]
        logic.type = 0
        logic.phases = self.full_phases
        self.eng.trafficlight.setProgramLogic(self.id, logic)

    def get_current_phase(self):
        '''
        get_current_phase
        Get current phase of current intersection.
        
        :param: None
        :return cur_phase: current phase of current intersection
        '''
        cur_phase = self.eng.trafficlight.getPhase(self.id)
        return cur_phase

    # TODO: change cityflow phase generator into phase property
    def prep_phase(self, new_phase):
        '''
        准备相位切换,在需要时插入黄灯过渡相位
        prep_phase
        Prepare change phase of current intersection

        :param new_phase: phase that will be executed in the later
        :return: None
        '''
        if self.get_current_phase() == new_phase:
            # 情况1: 目标相位与当前相同,直接设置
            self.next_phase = self.get_current_phase()
            # self._change_phase(self.next_phase)
            if self.interface_flag:
                self.eng.trafficlight.setPhase(self.id, int(self.next_phase))
            else:
                self.eng.trafficlight.setPhase(self.id, self.next_phase)
            self.current_phase = self.get_current_phase()
        else:
            # 情况2: 需要切换到不同相位,插入黄灯
            self.next_phase = new_phase
            # find yellow phase between cur and next phases
            y_key = str(self.get_current_phase()) + '_' + str(new_phase)
            if y_key in self.yellow_dict:
                y_id = self.yellow_dict[y_key]
                # self._change_phase(y_id)
                if self.interface_flag:
                    self.eng.trafficlight.setPhase(self.id, int(y_id))  # phase turns into yellow here
                else:
                    self.eng.trafficlight.setPhase(self.id, y_id)  # phase turns into yellow here
                self.current_phase = self.get_current_phase()

    def _change_phase(self, phase):
        '''
        _change_phase
        Change phase at current intersection.
        
        :param phase: phase to be executed at the next step
        :return: None
        '''
        if self.interface_flag:
            self.eng.trafficlight.setPhase(self.id, int(phase))
        else:
            self.eng.trafficlight.setPhase(self.id, phase)
        self.current_phase = self.get_current_phase()

    def pseudo_step(self, action):
        '''
        执行单步信号灯相位控制并管理黄灯过渡
        pseudo_step
        Take relative actions and calculate time duration of current phase.
        
        :param action: the changes to take
        :return: None
        '''
        # TODO: check if change state, yellow phase must less than minimum of action time
        # test yellow finished first

        if getattr(self.world, 'strict_signal_transition', False):
            self._strict_pseudo_step(action)
            return

        self.virtual_phase = action # 记录目标相位

        if self.current_phase_time >= self.yellow_phase_time:
            self._change_phase(action) # 黄灯时间足够,切换到目标绿灯
        else:
            if action != self.get_current_phase() and self.current_phase_time > self.yellow_phase_time:
                self.current_phase_time = 0
            if self.current_phase_time == 0:
                self.prep_phase(action) # 首次调用,插入黄灯
            elif self.current_phase_time < self.yellow_phase_time:
                self._change_phase(self.current_phase) # 保持黄灯
            else:
                self._change_phase(action)

        self.current_phase_time += 1

    def _strict_pseudo_step(self, action):
        """Execute an opt-in green-yellow-green transition in physical seconds."""
        action = int(action)
        if action not in self.phases:
            raise ValueError('strict signal action is not an existing green phase')
        dt = float(self.world.step_length)
        if not 0.0 < dt <= float(self.yellow_phase_time):
            raise ValueError('strict signal transition requires a valid simulation step')
        self.virtual_phase = action

        if self._strict_transition_target is not None:
            if action != self._strict_transition_target:
                raise ValueError('signal target changed during strict yellow transition')
            if self._strict_transition_elapsed + 1e-9 < self.yellow_phase_time:
                self._change_phase(self.current_phase)
                self._strict_transition_elapsed += dt
                self.current_phase_time += dt
                return
            self._change_phase(self._strict_transition_target)
            self._strict_green_action = self._strict_transition_target
            self._strict_transition_target = None
            self._strict_transition_elapsed = 0.0
            self.current_phase_time = dt
            return

        if action == self._strict_green_action:
            self._change_phase(action)
            self.current_phase_time += dt
            return

        self.prep_phase(action)
        self._strict_transition_target = action
        self._strict_transition_elapsed = dt
        self.current_phase_time = dt


        # # 关键: 检测相位是否发生变化
        # if action != self.get_current_phase():
        #     # 需要切换到新相位,重置计时器
        #     if self.current_phase_time >= self.yellow_phase_time:
        #         self.current_phase_time = 0
        #
        #     if self.current_phase_time == 0:
        #         self.prep_phase(action)
        #     elif self.current_phase_time < self.yellow_phase_time:
        #         self._change_phase(self.current_phase)
        #     else:
        #         self._change_phase(action)
        # else:
        #     # 保持当前相位
        #     self._change_phase(action)
        #
        # self.current_phase_time += 1

    def observe(self, step_length, distance):
        '''
        observe
        Get observation of the whole roadnet, including lane_waiting_time_count, lane_waiting_count, lane_count and queue_length.
        
        :param step_length: time duration of step
        :param distance: distance limitation that it can only get vehicles which are within the length of the road
        :return: None
        '''
        full_observation = dict()
        all_vehicles = set()
        for lane in self.lanes:
            vehicles = []
            lane_measures = {'lane_waiting_time_count': 0, 'lane_waiting_count': 0, 'lane_count': 0, 'queue_length': 0}
            lane_vehicles = self._get_vehicles(lane, distance)
            for v in lane_vehicles:
                all_vehicles.add(v)
                if v in self.waiting_times:
                    self.waiting_times[v] += step_length
                elif self.eng.vehicle.getWaitingTime(v) > 0:
                    self.waiting_times[v] = self.eng.vehicle.getWaitingTime(v)
                v_measures = dict()
                v_measures['name'] = v
                v_measures['wait'] = self.waiting_times[v] if v in self.waiting_times else 0
                #TODO: CHEC ITS RIGHT CALCULATION?
                lane_measures['queue_length'] = lane_measures['queue_length'] + 1
                v_measures['speed'] = self.eng.vehicle.getSpeed(v)
                v_measures['position'] = self.eng.vehicle.getLanePosition(v)
                vehicles.append(v_measures)
                if v_measures['wait'] > 0:
                    lane_measures['lane_waiting_time_count'] += v_measures['wait']
                    lane_measures['lane_waiting_count'] += 1
                lane_measures['lane_count'] += 1
            lane_measures['vehicles'] = vehicles
            full_observation[lane] = lane_measures
        """
        full_observation['num_vehicles'] = all_vehicles
        if self.last_step_vehicles is None:
            full_observation['arrivals'] = full_observation['num_vehicles']
            full_observation['departures'] = set()
        else:
            full_observation['arrivals'] = self.last_step_vehicles.difference(all_vehicles)
            departs = all_vehicles.difference(self.last_step_vehicles)
            full_observation['departures'] = departs
            # Clear departures from waiting times
            for vehicle in departs:
                if vehicle in self.waiting_times: self.waiting_times.pop(vehicle)
        self.last_step_vehicles = all_vehicles
        """
        self.full_observation = full_observation

    def _get_vehicles(self, lane, max_distance):
        '''
        _get_vehicles
        Get number of vehicles running on the specific lane within max distance.
        
        :param lane: lane id
        :param max_distance: distance limitation that it can only get vehicles which are within the length of the lane
        :return detectable: number of vehicles
        '''
        # TODO: reduce complexity -> find all vehicles within max_distance and on this lane
        detectable = []
        for v in self.eng.lane.getLastStepVehicleIDs(lane):
            path = self.eng.vehicle.getNextTLS(v)
            if len(path) > 0:
                next_light = path[0]
                distance = next_light[2]
                if distance <= max_distance:
                    detectable.append(v)
        return detectable

    # TODO: revert x and y
    def _get_direction(self, road, out=True):
        # 计算道路的方向角度(弧度值), 用于对路口的道路进行方向排序
        if out:
            x = road[1][0] - road[0][0]
            y = road[1][1] - road[0][1]
        else:
            x = road[-2][0] - road[-1][0]
            y = road[-2][1] - road[-1][1]
        tmp = atan2(x, y)
        return tmp if tmp >= 0 else (tmp + 2 * pi)

    def create_yellows(self, phases, yellow_length, interface_flag):
        # 为绿灯相位自动生成黄灯过渡相位,并构建相位切换映射字典
        # interface_flag: 1:libsumo, 0: traci
        new_phases = copy.copy(phases)
        yellow_dict = {}    # current phase + next phase keyed to corresponding yellow phase index
        # Automatically create yellow phases, traci will report missing phases as it assumes execution by index order
        for i in range(0, len(phases)):
            for j in range(0, len(phases)):
                if i != j:
                    need_yellow, yellow_str = False, ''
                    for sig_idx in range(len(phases[i].state)):
                        if (phases[i].state[sig_idx] == 'G' or phases[i].state[sig_idx] == 'g') and (phases[j].state[sig_idx] == 'r' or phases[j].state[sig_idx] == 's'):
                            need_yellow = True
                            # Preserve the legacy all-stop preparation by default.
                            # The opt-in strict executor uses an actual SUMO yellow.
                            yellow_str += 'y' if self.world.strict_signal_transition else 'r'
                        else:
                            yellow_str += phases[i].state[sig_idx]
                    if need_yellow:  # If a yellow is required
                        if interface_flag:
                            new_phases.append(libsumo.trafficlight.Phase(yellow_length, yellow_str))
                        else:
                            new_phases.append(traci.trafficlight.Phase(yellow_length, yellow_str))
                        yellow_dict[str(i) + '_' + str(j)] = len(new_phases) - 1  # The index of the yellow phase in SUMO
        return new_phases, yellow_dict




@Registry.register_world('sumo')
class World(object):
    '''
    World Class is mainly used for creating a SUMO engine and maintain information about SUMO world.
    '''
    def __init__(self, sumo_config, placeholder=0, **kwargs):
        if kwargs['interface'] == 'libsumo':
            self.interface_flag = True
        elif kwargs['interface'] == 'traci':
            self.interface_flag = False
        else:
            raise Exception('NOT IMPORTED YET')
        with open(sumo_config) as f:
            sumo_dict = json.load(f)
        if sumo_dict['gui'] == "True" or sumo_dict['gui'] == True:
            sumo_cmd = [sumolib.checkBinary('sumo-gui')]
        else:
            sumo_cmd = [sumolib.checkBinary('sumo')]
        if not sumo_dict.get('combined_file'):
            sumo_cmd += ['-n', os.path.join(sumo_dict['dir'], sumo_dict['roadnetFile']),
                         '-r', os.path.join(sumo_dict['dir'], sumo_dict['flowFile']),
                         '--no-warnings', str(sumo_dict['no_warning'])]
        else:
            sumo_cmd += ['-c', os.path.join(sumo_dict['dir'], sumo_dict['combined_file']),
                         '--no-warnings', str(sumo_dict['no_warning'])]

        # sumo_cmd += ['--scale', str(sumo_dict['scale'])]

        self.net = os.path.join(sumo_dict['dir'], sumo_dict['roadnetFile'])
        self.route = os.path.join(sumo_dict['dir'], sumo_dict['flowFile'])
        self.only_signal_control = _registered_world_bool('only_signal_control', False)
        # This branch disables route guidance and keeps fixed routes for signal-control-only experiments.
        self.disable_route_guidance = (
            self.only_signal_control
            or _registered_world_bool('disable_route_guidance', False)
            or _registered_world_bool('disable_guidance', False)
        )
        self.disable_emv_injection = (
            self.only_signal_control
            or _registered_world_bool('disable_emv_injection', False)
        )
        self.disable_emv_preemption = (
            self.only_signal_control
            or _registered_world_bool('disable_emv_preemption', False)
        )
        self.behavior_provider = None
        self.behavior_data_config = _registered_world_dict('behavior_data')
        self.behavior_state_config = _registered_world_dict('behavior_state')
        self.behavior_reward_config = _registered_world_dict('behavior_reward')
        self.behavior_perturbation_config = _registered_world_dict('behavior_perturbation')
        self.last_behavior_reward_components = {}
        self._init_behavior_provider()
        self.sumo_cmd = sumo_cmd
        self.warning = sumo_dict['no_warning']
        print("building world...")
        self.connection_name = sumo_dict['name']
        self.map = sumo_dict['roadnetFile'].split('/')[-1].split('.')[0]
        
        if self.interface_flag:
            libsumo.start(sumo_cmd)
            self.eng = libsumo
        else:
            if not sumo_dict['name']:
                traci.start(sumo_cmd)
                self.eng = traci
            else:
                traci.start(sumo_cmd, label=sumo_dict['name'])
                self.eng = traci.getConnection(sumo_dict['name'])
        # TODO: roadnet not implemented but not necessary
        self.RIGHT = True  # TODO: currently set to be true
        self.interval = sumo_dict['interval']
        self.step_ratio = 1  # TODO: register in Registry later
        self.step_length = float(self.eng.simulation.getDeltaT())
        self.strict_signal_transition = _registered_world_bool('strict_signal_transition', False)
        self.safety_diagnostics_enabled = _registered_world_bool('safety_diagnostics_enabled', False)
        self.strict_yellow_duration_seconds = float(
            _registered_world_params().get('strict_yellow_duration_seconds', 3.0)
        )
        if self.strict_signal_transition and (
            not 0.0 < self.step_length <= self.strict_yellow_duration_seconds
            or self.strict_yellow_duration_seconds / self.step_length % 1 != 0
        ):
            raise ValueError('strict yellow duration must be a positive multiple of SUMO step length')
        self.max_distance = 200 # TODO: set in registry
        # get all intersections (dict here)
        self.intersection_ids = self.eng.trafficlight.getIDList()
        # prepare phase information for each intersections
        self.green_phases = self.generate_valid_phase()

        # creating all intersections
        self.id2intersection = dict()
        self.intersections = []
        for ts in self.eng.trafficlight.getIDList():
            self.id2intersection[ts] = Intersection(ts, self, self.green_phases[ts])  # this IntSec has different phases
            self.intersections.append(self.id2intersection[ts])
        self.id2idx = {i: idx for idx,i in enumerate(self.id2intersection)}
        # TODO: to see if its necessary to test .intersections or .observe here
        # TODO: to see if pass observation and its shape by generator
        self.all_roads = [x for x in self.eng.edge.getIDList()]
        self.all_lanes = [ x for x in self.eng.lane.getIDList()]
        # for itsec in self.intersections:
        #     for road in itsec.road_lane_mapping.keys():
        #         if itsec.road_lane_mapping[road] and road not in self.all_roads:
        #             # append road name into all_roads if road exists
        #             self.all_roads.append(road)
                    # for lane in itsec.road_lane_mapping[road]:
                    #     if lane not in self.all_lanes:
                    #         self.all_lanes.append(lane)

        # restart eng
        self.run = 0
        self.inside_vehicles = dict()
        self.vehicles = dict()
        for intsec in self.intersections:
            intsec.observe(self.step_length, self.max_distance)
        if self.interface_flag:
            if not self.connection_name: 
                libsumo.switch(self.connection_name)  # TODO: make sure what's this step doing
            libsumo.close()
        else:
            if not self.connection_name: 
                traci.switch(self.connection_name)  # TODO: make sure what's this step doing
            traci.close()
        # self.connection_name = self.map + '-' + self.connection_name
        if not os.path.exists(os.path.join(Registry.mapping['logger_mapping']['path'].path,
                                           self.connection_name)):
            os.mkdir(os.path.join(Registry.mapping['logger_mapping']['path'].path, self.connection_name))

        print('Connection ID', self.connection_name)
        print(
            "[OnlySignalControl] only_signal_control={}, "
            "disable_route_guidance={}, disable_emv_injection={}, "
            "disable_emv_preemption={}, route_file={}".format(
                self.only_signal_control,
                self.disable_route_guidance,
                self.disable_emv_injection,
                self.disable_emv_preemption,
                self.route,
            )
        )
        self.log_behavior_state_status()
        self.log_behavior_reward_status()

        self.info_functions = {
            "vehicles": self.get_vehicles, # TODO check this func
            "lane_count": self.get_lane_vehicle_count,
            "lane_waiting_count": self.get_lane_waiting_vehicle_count,
            "lane_vehicles": self.get_lane_vehicles,
            "time": self.get_current_time,
            "vehicle_distance": None,
            "pressure": self.get_pressure,
            "lane_pressure": self.get_lane_pressure,
            "lane_waiting_time_count": self.get_lane_waiting_time_count,
            "lane_delay": self.get_lane_delay,
            "real_delay": self.get_real_delay,
            "vehicle_trajectory": self.get_vehicle_trajectory,
            "history_vehicles": None,
            "phase": self.get_cur_phase,
            "throughput": self.get_cur_throughput,
            "average_travel_time": None,
            # ----- custom metrics for EMV experiment (optional subscribe) -----
            "emv_speed": self.get_emv_speed,
            "emv_waiting_time": self.get_emv_waiting_time,
            "emv_travel_time": self.get_emv_travel_time,
            "emv_avg_speed": self.get_emv_avg_speed,
            "stopped_vehicle_count": self.get_step_stopped_vehicle_count,
            "total_waiting_time": self.get_step_total_waiting_time,
            "lane_density": lambda: self.get_step_lane_density(per_km=True, include_internal=False),
        }
        self.fns = []
        self.info = {}
        # test generate observation information
        self.vehicle_trajectory = {}
        self.vehicle_maxspeed = {}
        self.real_delay = {}

        # get in_lanes and out_lanes
        self.in_lanes, self.out_lanes = self.get_in_out_lanes()
        # ---------- Emergency Vehicle Injection init (no cfg/json edits needed) ----------
        self._init_emergency_vehicle_config(sumo_dict)
        # ---------- EMV Signal Preemption init ----------
        self._init_emv_preemption()
        # ---------- EMV Route Guidance init ----------
        self._init_emv_routing()
        # -----------------------------------------------
        # -------------------------------------------------------------------------------

    def _init_behavior_provider(self):
        # This module only provides behavior heterogeneity data access. It does not
        # change RL state, reward, or action in Stage 2.
        enabled = _config_bool(self.behavior_data_config.get('enabled', False), False)
        if not enabled:
            print("[BehaviorData] enabled=False; RL state/reward/action unchanged.")
            return
        try:
            from utils.behavior.behavior_provider import BehaviorProvider

            self.behavior_provider = BehaviorProvider.from_config(self.behavior_data_config)
            print("[BehaviorData] enabled=True; provider initialized for query-only use.")
        except Exception as exc:
            self.behavior_provider = None
            print(
                "[BehaviorData] enabled=True but provider initialization failed; "
                "fallback behavior values should be used by callers. error={}".format(exc)
            )

    def is_behavior_state_enabled(self):
        enabled = (
            _config_bool(self.behavior_data_config.get('enabled', False), False)
            and _config_bool(self.behavior_state_config.get('enabled', False), False)
            and self.behavior_provider is not None
        )
        return enabled

    def get_behavior_state_dim(self):
        if not self.is_behavior_state_enabled():
            return 0
        features = self.behavior_state_config.get(
            'features',
            ['calm_share', 'neutral_share', 'aggressive_share', 'behavior_entropy'],
        )
        return len(features) if isinstance(features, list) else 4

    def get_behavior_observation_config(self):
        return {
            'behavior_data': self.behavior_data_config,
            'behavior_state': self.behavior_state_config,
            'behavior_perturbation': self.behavior_perturbation_config,
        }

    def get_behavior_observation_provider(self):
        return self.behavior_provider if self.is_behavior_state_enabled() else None

    def log_behavior_state_status(self):
        print(
            "[BehaviorState] enabled={}, dim={}, features={}, "
            "state/reward/action changes limited to optional observation append.".format(
                self.is_behavior_state_enabled(),
                self.get_behavior_state_dim(),
                self.behavior_state_config.get('features', []),
            )
        )

    def is_behavior_reward_enabled(self):
        enabled = (
            _config_bool(self.behavior_data_config.get('enabled', False), False)
            and _config_bool(self.behavior_reward_config.get('enabled', False), False)
            and self.behavior_provider is not None
        )
        return enabled

    def get_behavior_reward_config(self):
        return {
            'behavior_data': self.behavior_data_config,
            'behavior_reward': self.behavior_reward_config,
        }

    def get_behavior_reward_provider(self):
        return self.behavior_provider if self.is_behavior_reward_enabled() else None

    def log_behavior_reward_status(self):
        print(
            "[BehaviorReward] enabled={}, mode={}, log_components={}, "
            "reward adjustment is optional and keeps original reward when disabled.".format(
                self.is_behavior_reward_enabled(),
                self.behavior_reward_config.get('mode', 'risk_weighted_queue'),
                self.behavior_reward_config.get('log_components', True),
            )
        )

    def generate_valid_phase(self):
        '''
        # 从 SUMO 信号灯程序中提取所有绿灯相位,并转换为 Python 对象供后续控制使用
        generate_valid_phase
        Generate valid phases that will be executed by intersections later.
        
        :param: None
        :return valid_phases: valid phases that will be executed by intersections later.
        '''
        valid_phases = dict()
        for i in range(0, 500):    # TODO grab info. directly from tllogic python interface
            for lightID in self.intersection_ids:
                current_phase = self.eng.trafficlight.getRedYellowGreenState(lightID)
                if not lightID in valid_phases:
                    valid_phases[lightID] = []
                has_phase = False
                for phase in valid_phases[lightID]:
                    if phase == current_phase:
                        has_phase = True
                if not has_phase:
                    valid_phases[lightID].append(current_phase)
            self.step_sim()
        for ts in valid_phases:
            green_phases = []
            for phase in valid_phases[ts]:     # Convert to SUMO phase type
                if 'y' not in phase:
                    if phase.count('r') + phase.count('s') != len(phase):
                        green_phases.append(self.eng.trafficlight.Phase(self.step_length, phase))
            valid_phases[ts] = green_phases
        return valid_phases

    def step_sim(self):
        '''
        step_sim
        Simulate 1s. The monaco scenario expects .25s steps instead of 1s, account for that here.
        
        :param: None
        :return: None
        '''
        # 
        for _ in range(self.step_ratio):
            self.eng.simulationStep()

    def step(self, action=None):
        '''
        step
        Take relative actions and update information.
        
        :param actions: actions list to be executed at all intersections at the next step
        :return: None
        '''
        # TODO: support interval != 1
        # ---------- Emergency Vehicle Injection trigger ----------
        # 放在每次仿真推进前检查：当仿真时间达到设定值（如 1200s）时注入一次应急车。
        # 失败（例如起点堵死 cannot insert）会在后续 step 自动重试，不会中断训练。
        if getattr(self, 'ev_enable', False):
            self._maybe_inject_emergency_vehicle()
            # 在仿真推进前缓存一次 EV 的速度/等待时间。
            # 这样即便 EV 在本次 simulationStep 内到达并被移除，也能保留“到达前一刻”的统计。
            self._cache_emv_state(accumulate=False)
        # --- EMV route guidance tick (static once / dynamic periodic) ---
        self._emv_routing_tick()
        # --------------------------------------------------------

        if action is not None:

            # --- EMV preemption: override agent actions if enabled ---

            if getattr(self, 'emv_preemption', None) is not None:
                overridden = self.emv_preemption.override_actions(action)
                if overridden is not None:
                    action = overridden
            # ---------------------------------------------------------
            for i, intersection in enumerate(self.intersections):
                intersection.pseudo_step(action[i])
            self.step_sim()
            if getattr(self, 'ev_enable', False):
                # 仿真推进后再缓存一次，给测试阶段 step-level 指标取“当前时刻”的值用。
                self._cache_emv_state(accumulate=True)
        for intsec in self.intersections:
            intsec.observe(self.step_length, self.max_distance)
        # TODO: register vehicles here
        entering_v = self.eng.simulation.getDepartedIDList()
        for v in entering_v:
            self.inside_vehicles.update({v: self.get_current_time()})
        exiting_v = self.eng.simulation.getArrivedIDList()
        for v in exiting_v:
            # inside_vehicles 只在车辆真正出发后才会登记；防御性写法避免 KeyError
            if v in self.inside_vehicles:
                self.vehicles.update({v: self.get_current_time() - self.inside_vehicles[v]})
            # EV 到达后，保存 episode-level 指标
            if getattr(self, 'ev_enable', False) and v == getattr(self, 'ev_id', None):
                self.ev_arrive_time = self.get_current_time()
                self.ev_finished = True
                # 到达时车辆已被移除，使用上一步缓存值作为最终等待时间
                self.ev_final_waiting_time = float(getattr(self, 'ev_cum_waiting_time', getattr(self, 'ev_last_waiting_time', 0.0)))
                self.ev_final_travel_time = self.vehicles.get(v, None)
                # 平均速度：用累计 ∫v dt / ∫dt
                denom = float(getattr(self, 'ev_cum_travel_time', 0.0) or 0.0)
                if denom > 1e-6:
                    self.ev_final_avg_speed = float(getattr(self, 'ev_cum_speed_time', 0.0) or 0.0) / denom
                else:
                    self.ev_final_avg_speed = None
        self._update_infos()
        self.vehicle_trajectory, self.vehicle_maxspeed = self.get_vehicle_trajectory()
        self.run += 1

    def reset(self):
        '''
        reset
        reset information, including vehicles, vehicle_trajectory, etc.
       
        :param: None
        :return: None
        '''
        # ========== 关键：先让路由器“结算上一回合” ==========
        # 必须在：1) traci/libsumo.close() 之前；2) EV 指标清零之前
        if self.run != 0 and getattr(self, 'ev_enable', False):
            if getattr(self, '_emv_router', None) is not None:
                try:
                    self._emv_router.reset_episode()
                except Exception:
                    pass
        # ====================================================


        if self.run != 0:
            # TODO: test why need switch in original code
            if self.interface_flag:
                libsumo.close()
            else:
                traci.close()
        self.run = 0
        self.vehicles = dict()
        self.inside_vehicles = dict()
        # TODO: check when to close traci
        if self.interface_flag:
            libsumo.start(self.sumo_cmd)
            # TODO: set trip info output
            self.eng = libsumo
        else:
            traci.start(self.sumo_cmd, label=self.connection_name)
            self.eng = traci.getConnection(self.connection_name)
        self.id2intersection = dict()
        self.intersections = []
        for ts in self.eng.trafficlight.getIDList():
            self.id2intersection[ts] = Intersection(ts, self, self.green_phases[ts])  # this IntSec has different phases
            self.intersections.append(self.id2intersection[ts])
        self.id2idx = {i: idx for idx,i in enumerate(self.id2intersection)}

        for intsec in self.intersections:
            intsec.observe(self.step_length, self.max_distance)
        self._update_infos()
        # TODO: check if its the problem
        entering_v = self.eng.simulation.getDepartedIDList()
        for v in entering_v:
            self.inside_vehicles.update({v: self.get_current_time()})
        self.vehicle_trajectory = {}
        self.vehicle_maxspeed = {}
        self.real_delay= {}

        # reset EV injection state each episode
        if getattr(self, 'ev_enable', False):
            self.ev_injected = False
            self._ev_inject_fail_logged = False
            # episode-level EV metrics (用于 TRAIN 每个 episode 的输出)
            self.ev_depart_simtime = None
            self.ev_arrive_time = None
            self.ev_finished = False
            self.ev_final_travel_time = None
            self.ev_final_waiting_time = None
            # step-level cache (用于 TEST 每个 step 的输出)
            self.ev_last_speed = 0.0
            self.ev_last_waiting_time = 0.0
            self.ev_cum_waiting_time = 0.0

            self.ev_cum_speed_time = 0.0
            self.ev_cum_travel_time = 0.0
            self.ev_final_avg_speed = None

            self.ev_pre_speed = None
            self.ev_pre_time = None

            # reset EMV routing state each episode
            self.ev_last_reroute_time = None
            self.ev_route_applied = False


            # # 同步重置路径诱导控制器的 episode 状态
            # if getattr(self, '_emv_router', None) is not None:
            #     try:
            #         self._emv_router.reset_episode()
            #     except Exception:
            #         pass

        # reset EMV preemption state each episode
        if getattr(self, 'emv_preemption', None) is not None:
            self.emv_preemption.reset()

    # ===================== EMV Signal Preemption helpers =====================
    def _init_emv_preemption(self):
        """初始化应急车辆信号抢占模块。

        通过 YAML 的 world 参数控制（无需改 configs/sim/*.cfg）：
          - emv_preemption: none | intrusive
          - emv_preemption_distance: 200   # 触发抢占的检测距离（m）
          - emv_preemption_release: 3      # EV 通过路口后，继续保持抢占相位的时间（s）
          - emv_preemption_debug: false
        """
        # 默认不启用
        self.emv_preemption = None
        if getattr(self, 'disable_emv_preemption', False):
            return
        if build_preemption_controller is None:
            return

        # 优先从 yml 的 world 区块读取（base.yml/agent.yml 合并后的参数）
        wparam = {}
        try:
            wparam = Registry.mapping['world_mapping']['yaml_setting'].param
        except Exception:
            wparam = {}

        # 兜底：如果没注册 yaml_setting，才回退到 sim cfg（configs/sim/*.cfg）
        if not wparam:
            try:
                wparam = Registry.mapping['world_mapping']['setting'].param
            except Exception:
                wparam = {}

        mode = str(wparam.get('emv_preemption', 'none')).lower()
        if mode in ['0', 'false', 'none', 'off', 'disable', 'disabled', '']:
            return

        detection_distance = float(wparam.get('emv_preemption_distance', 200))
        release_time = float(wparam.get('emv_preemption_release', 3))
        debug = bool(wparam.get('emv_preemption_debug', False))

        # build controller
        self.emv_preemption = build_preemption_controller(
            mode=mode,
            world=self,
            detection_distance=detection_distance,
            release_time=release_time,
            debug=debug
        )

    # ===================== EMV Route Guidance helpers =====================
    def _init_emv_routing(self):
        """初始化应急车辆路径诱导（Route Guidance）。

        参数来自 YAML 的 world 区块（Registry.mapping['world_mapping']['yaml_setting']）:
          - emv_routing_mode: none | static | dynamic | rl
          - emv_routing_period: 30      # dynamic/rl 可用：重规划周期（秒）
          - emv_routing_debug: false

        约定：
          - none: 不做任何诱导（使用 SUMO 默认路线 / changeTarget 的结果）
          - static: EV 注入后仅诱导一次（findRoute + setRoute）
          - dynamic: 启用 SUMO rerouting device（SUMO 将按 period 自动重路由）
          - rl: 预留自定义诱导（从项目 route 包加载控制器）

        注意：
          - dynamic 模式不再在 World 中手动周期调用 rerouteTraveltime（之前那套逻辑已移除），
            这里只负责“给 EV 开启 rerouting device + 设置 period”。
        """
        # 优先从 yml 的 world 区块读取（base.yml/agent.yml 合并后的参数）
        wparam = {}
        try:
            wparam = Registry.mapping['world_mapping']['yaml_setting'].param
        except Exception:
            wparam = {}

        # 兜底：如果没注册 yaml_setting，才回退到 sim cfg（configs/sim/*.cfg）
        if not wparam:
            try:
                wparam = Registry.mapping['world_mapping']['setting'].param
            except Exception:
                wparam = {}

        mode = str(wparam.get('emv_routing_mode', 'none')).strip().lower()
        if mode in ('', '0', 'false', 'off', 'disable', 'disabled'):
            mode = 'none'
        # 兼容历史写法
        if mode in ('static_dijkstra', 'static_astar', 'dijkstra', 'astar'):
            mode = 'static'
        if mode in ('dynamic_astar', 'dynamic_reroute', 'reroute', 'rerouting', 'device'):
            mode = 'dynamic'

        self.emv_routing_mode = mode
        self.emv_routing_period = float(wparam.get('emv_routing_period', 30))
        self.emv_routing_debug = bool(wparam.get('emv_routing_debug', False))

        # 兼容旧字段（外部日志/调试可能读取这些字段）
        self.ev_last_reroute_time = None
        self.ev_route_applied = False

        if getattr(self, 'disable_route_guidance', False):
            self.emv_routing_mode = 'none'
            self.emv_routing_period = 0.0
            self.emv_routing_debug = False
            self._emv_router = None
            return

        # 构建控制器（none 也构建：tick 内部会 no-op）
        self._emv_router = EMVRouteGuidance(
            world=self,
            mode=self.emv_routing_mode,
            period=self.emv_routing_period,
            debug=self.emv_routing_debug,
            yaml_param=wparam,
        )


    def _emv_routing_tick(self):
        """每个仿真 step 调用一次：驱动 EMV 路径诱导控制器。"""
        if getattr(self, 'disable_route_guidance', False):
            return
        router = getattr(self, '_emv_router', None)
        if router is None:
            return
        try:
            router.tick()
        except Exception as e:
            if getattr(self, 'emv_routing_debug', False):
                print(f"[EMVRoute] tick error: {e}")


    def _emv_on_ev_injected(self):
        """EV 注入成功后：通知路径诱导模块（重置内部状态）。"""
        router = getattr(self, '_emv_router', None)
        if router is None:
            return
        try:
            router.on_ev_injected(getattr(self, 'ev_id', None))
        except Exception:
            pass


    def _emv_apply_static_route_once(self):
        """注入成功后：计算一次性最短路径并应用给 EMV（静态路由）。

        说明：
          - 默认用车辆“当前所在 edge”作为起点（更稳健），若取不到则回退到 ev_start_edge。
          - findRoute 的具体算法由 SUMO 的启动参数 --routing-algorithm 决定（dijkstra/astar 等）。
        """
        if getattr(self, 'disable_route_guidance', False):
            return
        if getattr(self, 'ev_route_applied', False):
            return
        if not getattr(self, 'ev_injected', False):
            return
        ev_id = getattr(self, 'ev_id', None)
        if not self._vehicle_exists(ev_id):
            return
        end_edge = getattr(self, 'ev_end_edge', None)
        if not end_edge:
            return

        # 起点优先用车辆当前 edge（避免 start_edge 与实际不一致）
        from_edge = getattr(self, 'ev_start_edge', None)
        try:
            cur_edge = self.eng.vehicle.getRoadID(ev_id)
            # SUMO 内部边以 ':' 开头，不适合作为 findRoute 起点
            if cur_edge and not str(cur_edge).startswith(':'):
                from_edge = cur_edge
        except Exception:
            pass

        if not from_edge:
            return

        # vType 优先从车辆读取
        vtype = getattr(self, 'ev_type', None)
        try:
            vtype = self.eng.vehicle.getTypeID(ev_id)
        except Exception:
            pass

        try:
            try:
                stage = self.eng.simulation.findRoute(from_edge, end_edge, vType=vtype)
            except Exception:
                stage = self.eng.simulation.findRoute(from_edge, end_edge)

            edges = list(getattr(stage, 'edges', []) or [])
            tt = getattr(stage, 'travelTime', None)
            if edges:
                self.eng.vehicle.setRoute(ev_id, edges)
                self.ev_route_applied = True
                if getattr(self, 'emv_routing_debug', False):
                    rt = ' '.join(edges)
                    print(f"[EMVRoute] static applied, tt={tt}, nEdges={len(edges)}")
                    print(f"  route: {rt}")
        except Exception as e:
            if getattr(self, 'emv_routing_debug', False):
                print(f"[EMVRoute] static findRoute/setRoute failed: {e}")

    # ========================================================================

# ===================== Emergency Vehicle Injection helpers =====================
    def _init_emergency_vehicle_config(self, sumo_dict):
        """
        初始化应急车辆注入参数。
        注意：不修改 configs/sim/*.cfg(JSON)，参数写在本 py 文件的 EV_CONFIGS 中。
        """
        if getattr(self, 'disable_emv_injection', False):
            self.ev_enable = False
            return
        net_key = sumo_dict.get('network', None)
        cfg = EV_CONFIGS.get(net_key, None)
        if not cfg or not cfg.get('enable', False):
            self.ev_enable = False
            return
        self.ev_enable = True
        self.ev_depart_time = int(cfg.get('depart_time', 1200))
        self.ev_id = str(cfg.get('id', 'ev0'))
        self.ev_type = str(cfg.get('type', 'emergency'))
        self.ev_start_edge = cfg.get('start_edge', None)
        self.ev_end_edge = cfg.get('end_edge', None)
        self.ev_auto_pick_corners = bool(cfg.get('auto_pick_corners', False))
        self.ev_depart_lane = str(cfg.get('departLane', 'best'))
        self.ev_depart_pos = str(cfg.get('departPos', 'free'))
        self.ev_depart_speed = str(cfg.get('departSpeed', 'max'))
        # 下面两个开关关系到后续“路径诱导”模块：
        # - use_change_target=True：注入后设置终点（不锁死路线），你后续仍可 setRoute/changeTarget 覆盖
        # - use_reroute_traveltime=False：默认不调用，避免与自定义路径诱导抢控制权
        self.ev_use_change_target = bool(cfg.get('use_change_target', True)) and not getattr(self, 'disable_route_guidance', False)
        self.ev_use_reroute_traveltime = bool(cfg.get('use_reroute_traveltime', False)) and not getattr(self, 'disable_route_guidance', False)
        # runtime state
        self.ev_injected = False
        self._ev_inject_fail_logged = False
        # episode-level EV metrics
        self.ev_depart_simtime = None
        self.ev_arrive_time = None
        self.ev_finished = False
        self.ev_final_travel_time = None
        self.ev_final_waiting_time = None
        # step-level cache
        self.ev_last_speed = 0.0
        self.ev_last_waiting_time = 0.0
        self.ev_cum_waiting_time = 0.0

        self.ev_cum_speed_time = 0.0
        self.ev_cum_travel_time = 0.0
        self.ev_final_avg_speed = None

        self.ev_pre_speed = None
        self.ev_pre_time = None

        # routing runtime state
        self.ev_last_reroute_time = None
        self.ev_route_applied = False
    def _pick_corner_edges(self):
        """
        如果用户没有手动指定 start_edge/end_edge，则按几何坐标粗略选“左上角/右下角”边。
        这只是兜底方案；更推荐你用 rou 实验确定后把 edge id 填到 EV_CONFIGS['hz4x4'] 里。
        """
        try:
            net = sumolib.net.readNet(self.net)
            edges = [e for e in net.getEdges() if not e.getID().startswith(':')]
            if not edges:
                return None, None
            def center(edge):
                shp = edge.getShape()
                xs = [p[0] for p in shp]
                ys = [p[1] for p in shp]
                return (sum(xs)/len(xs), sum(ys)/len(ys))
            centers = [(e.getID(),) + center(e) for e in edges]
            # 左上：x最小且y最大；右下：x最大且y最小
            start_edge = min(centers, key=lambda t: (t[1], -t[2]))[0]
            end_edge = max(centers, key=lambda t: (t[1], -t[2]))[0]
            return start_edge, end_edge
        except Exception:
            return None, None

    def _maybe_inject_emergency_vehicle(self):
        """
        在仿真运行过程中按时间触发注入应急车辆。
        - 达到 depart_time 后仅注入一次（成功后 ev_injected=True）
        - 若注入失败（例如拥堵导致 cannot insert），不置位，后续 step 会自动重试
        """
        if getattr(self, 'disable_emv_injection', False):
            return
        if not getattr(self, 'ev_enable', False):
            return
        if getattr(self, 'ev_injected', False):
            return

        cur_t = self.get_current_time()
        if cur_t < self.ev_depart_time:
            return

        # ensure start/end edges
        if (self.ev_start_edge is None or self.ev_end_edge is None) and getattr(self, 'ev_auto_pick_corners', False):
            s, e = self._pick_corner_edges()
            self.ev_start_edge = self.ev_start_edge or s
            self.ev_end_edge = self.ev_end_edge or e

        if not self.ev_start_edge or not self.ev_end_edge:
            # 未提供 edge 且自动选择失败，直接停用以免刷屏
            if not getattr(self, '_ev_inject_fail_logged', False):
                print(f"[EV] start_edge/end_edge not set for network={getattr(self, 'map', '')}, skip injection")
                self._ev_inject_fail_logged = True
            # 置 True：防止后续每秒都尝试注入刷屏
            self.ev_injected = True
            return

        # 1) 创建 route（vehicle.add 需要 routeID 已存在）
        self.ev_route_id = f"route_{self.ev_id}"

        try:
            # 兼容不同 traci/libsumo 版本：有的支持 getIDList，有的不支持
            try:
                if self.ev_route_id not in self.eng.route.getIDList():
                    self.eng.route.add(self.ev_route_id, [self.ev_start_edge])
            except Exception:
                # 不支持 getIDList 就直接 add；已存在可能异常，忽略
                try:
                    self.eng.route.add(self.ev_route_id, [self.ev_start_edge])
                except Exception:
                    pass

            # 2) 注入车辆（depart="now" 表示当前时刻）
            self.eng.vehicle.add(
                self.ev_id,
                self.ev_route_id,
                typeID=self.ev_type,
                depart="now",
                departLane=self.ev_depart_lane,
                departPos=self.ev_depart_pos,
                departSpeed=self.ev_depart_speed
            )

            # ========= 关键修复：add 成功后立刻置位，后续路由模块不会提前 return =========
            self.ev_injected = True
            self._ev_inject_fail_logged = False
            # ======================================================================

            # 记录 EV 实际出发仿真时间（注入成功才会写入）
            self.ev_depart_simtime = self.get_current_time()
            self.ev_finished = False

            # 指标/缓存清零
            self.ev_cum_waiting_time = 0.0
            # 如果你有平均速度积分
            if hasattr(self, 'ev_cum_speed_time'):
                self.ev_cum_speed_time = 0.0
            if hasattr(self, 'ev_cum_travel_time'):
                self.ev_cum_travel_time = 0.0
            if hasattr(self, 'ev_final_avg_speed'):
                self.ev_final_avg_speed = None

            self.ev_pre_speed = None
            self.ev_pre_time = None

            # 路由模块状态清零：只在“注入成功时”初始化一次（不要每步重置）
            if hasattr(self, 'ev_last_reroute_time'):
                self.ev_last_reroute_time = None
            else:
                self.ev_last_reroute_time = None
            if hasattr(self, 'ev_route_applied'):
                self.ev_route_applied = False
            else:
                self.ev_route_applied = False

            # 尝试订阅 EV 的速度（订阅失败不影响运行）
            try:
                from traci import constants as tc
                self.eng.vehicle.subscribe(self.ev_id, [tc.VAR_SPEED])
            except Exception:
                pass

            # 3) 设置终点（可选）：让 SUMO 自动规划到 end_edge
            if getattr(self, 'ev_use_change_target', False):
                try:
                    self.eng.vehicle.changeTarget(self.ev_id, self.ev_end_edge)
                except Exception:
                    pass

            # 4) 可选：按旅行时间重路由一次
            if getattr(self, 'ev_use_reroute_traveltime', False):
                try:
                    self.eng.vehicle.rerouteTraveltime(self.ev_id)
                except Exception:
                    pass

            # 5) EMV 路径诱导（Route Guidance）
            # 说明：
            #   - 不在“注入当步”强制调用诱导：部分 SUMO 版本中，vehicle.add() 后同一时刻 vehicle.exists 可能仍为 False，
            #     此时调用 findRoute/setRoute 会因为车辆不可见而提前返回。
            #   - 从下一步开始，在 step() 中每个仿真步调用 _emv_routing_tick()：
            #       * static: 若尚未应用过路线（ev_route_applied=False），则尝试应用一次静态路线（成功后置 True）
            #       * dynamic: 每隔 emv_routing_period 秒重规划一次，直到 EV 到达
            self.ev_route_applied = False
            self.ev_last_reroute_time = None

            # 通知路径诱导模块：EV 已注入（重置内部状态）
            try:
                self._emv_on_ev_injected()
            except Exception:
                pass
            # 6) 通知抢占控制器：EV 已注入（可选）
            if getattr(self, 'emv_preemption', None) is not None:
                try:
                    self.emv_preemption.on_ev_injected(self.ev_id)
                except Exception:
                    pass

            print(f"[EMV] injected {self.ev_id} at t={cur_t}, start={self.ev_start_edge}, end={self.ev_end_edge}")

        except Exception as e:
            # 注入可能因拥堵导致失败（cannot insert vehicle），此时不置 ev_injected，下一秒继续尝试
            # 注意：这里要把 ev_injected 复位为 False（因为我们只在 add 成功后才置 True）
            self.ev_injected = False
            if not getattr(self, '_ev_inject_fail_logged', False):
                print(f"[EV] injection failed at t={cur_t}, will retry. reason={e}")
                self._ev_inject_fail_logged = True

    def _vehicle_exists(self, veh_id):
        """兼容 traci/libsumo 的 vehicle.exists 行为。

        注意：在部分 SUMO 版本中，vehicle.add() 成功后的同一仿真时刻内，
        vehicle.exists(veh_id) 可能返回 False；此处使用 getIDList 兜底。
        """
        if veh_id is None:
            return False

        # 先尝试 exists（有的版本支持）
        try:
            if bool(self.eng.vehicle.exists(veh_id)):
                return True
        except Exception:
            pass

        # 兜底：查 IDList
        try:
            return veh_id in set(self.eng.vehicle.getIDList())
        except Exception:
            return False

    def _cache_emv_state(self, accumulate=False):
        """缓存 EV 的速度，并按你的定义累计等待时长（speed < 0.1m/s 的累计时间，单位秒）。

        两种模式：
        - accumulate=False: 记录“本次 step_sim() 推进前”的 EV 速度与时间戳（不累计）。
        - accumulate=True : 结算本步贡献：用推进前记录的速度与时间戳，结合真实 dt，
                           对等待时间与平均速度积分做一次累计，然后清空推进前缓存，避免重复结算。

        说明：accumulate=True 模式下不再在函数末尾进行“推进前缓存”，由下一次 accumulate=False 负责记录。
        """
        if not getattr(self, 'ev_enable', False):
            return
        if not getattr(self, 'ev_injected', False):
            return

        ev_id = getattr(self, 'ev_id', None)

        # -------- accumulate: 结算本步贡献（即使 EV 在 step_sim 中到达并被移除也能结算）--------
        if accumulate:
            pre_speed = getattr(self, 'ev_pre_speed', None)
            pre_time = getattr(self, 'ev_pre_time', None)

            if pre_speed is not None:
                if not hasattr(self, 'ev_cum_waiting_time') or self.ev_cum_waiting_time is None:
                    self.ev_cum_waiting_time = 0.0

                # 用真实 dt（当前时间 - 推进前时间）；兜底为 step_length
                try:
                    cur_t = float(self.get_current_time())
                except Exception:
                    cur_t = None

                dt = None
                if cur_t is not None and pre_time is not None:
                    dt = float(cur_t - float(pre_time))
                if dt is None or dt <= 0:
                    dt = float(getattr(self, 'step_length', 1.0))

                # waiting time: speed < 0.1
                if float(pre_speed) < 0.1:
                    self.ev_cum_waiting_time += dt
                self.ev_last_waiting_time = float(self.ev_cum_waiting_time)

                # ---- average speed integration: accumulate ∫v dt / ∫dt ----
                if not hasattr(self, 'ev_cum_speed_time') or self.ev_cum_speed_time is None:
                    self.ev_cum_speed_time = 0.0
                if not hasattr(self, 'ev_cum_travel_time') or self.ev_cum_travel_time is None:
                    self.ev_cum_travel_time = 0.0

                # post_speed: speed at end of this step (if EV still exists); otherwise use pre_speed
                post_speed = None
                if self._vehicle_exists(ev_id):
                    try:
                        post_speed = float(self.eng.vehicle.getSpeed(ev_id))
                    except Exception:
                        post_speed = None
                if post_speed is None:
                    post_speed = float(pre_speed)

                # trapezoidal integration for stability
                self.ev_cum_speed_time += 0.5 * (float(pre_speed) + float(post_speed)) * float(dt)
                self.ev_cum_travel_time += float(dt)

            # 更新当前速度（若仍存在）
            if self._vehicle_exists(ev_id):
                try:
                    self.ev_last_speed = float(self.eng.vehicle.getSpeed(ev_id))
                except Exception:
                    pass

            # 清空本步推进前缓存，防止重复 accumulate
            self.ev_pre_speed = None
            self.ev_pre_time = None

            return

        # -------- pre-cache: 记录推进前速度与时间戳（不做累计）--------
        if not self._vehicle_exists(ev_id):
            return

        speed = None
        # 1) 优先用订阅值
        try:
            sub = self.eng.vehicle.getSubscriptionResults(ev_id)
            if sub:
                try:
                    from traci import constants as tc
                    speed = sub.get(tc.VAR_SPEED, None)
                except Exception:
                    pass
        except Exception:
            pass

        # 2) 兜底：直接 getSpeed
        try:
            if speed is None:
                speed = self.eng.vehicle.getSpeed(ev_id)
        except Exception:
            return

        self.ev_last_speed = float(speed)
        self.ev_pre_speed = float(speed)
        try:
            self.ev_pre_time = float(self.get_current_time())
        except Exception:
            self.ev_pre_time = None

    # ================================================================================
    def get_current_time(self):
        '''
        get_current_time
        Get simulation time (in seconds).
        
        :param: None
        :return result: current time
        '''
        result = self.eng.simulation.getTime()
        return result

    def get_vehicles(self):
        '''
        get_vehicles
        Get all vehicle ids.
        
        :param: None
        :return: None
        '''
        result = 0
        count = 0
        for v in self.vehicles.keys():
            count += 1
            result += self.vehicles[v]
        if count == 0:
            return 0
        else:
            return result/count

    def subscribe(self, fns):
        '''
        subscribe
        Subscribe information you want to get when training the model.
        
        :param fns: information name you want to get
        :return: None
        '''
        if isinstance(fns, str):
            fns = [fns]
        for fn in fns:
            if fn in self.info_functions:
                if fn not in self.fns:
                    self.fns.append(fn)
            else:
                raise Exception(f'Info function {fn} not implemented')

    def get_info(self, info):
        '''
        get_info
        Get specific information.
        
        :param info: the name of the specific information
        :return _info: specific information
        '''
        _info = self.info[info]
        return _info

    def _update_infos(self):
        '''
        _update_infos
        Update global information after reset or each step.
        
        :param: None
        :return: None
        '''
        self.info = {}
        for fn in self.fns:
            self.info[fn] = self.info_functions[fn]()

    def get_lane_vehicle_count(self):
        '''
        get_lane_vehicle_count
        Get number of vehicles in each lane.
        
        :param: None
        :return result: number of vehicles in each lane
        '''
        result = dict()
        for intsec in self.intersections:
            for lane in intsec.lanes:
                result.update({lane: intsec.full_observation[lane]['lane_count']})
        return result

    def get_pressure(self):
        '''
        get_pressure
        Get pressure of each intersection. 
        Pressure of an intersection equals to number of vehicles that in in_lanes minus number of vehicles that in out_lanes.
        
        :param: None
        :return pressures: pressure of each intersection
        '''
        pressures = dict()
        lane_vehicles = self.get_lane_vehicle_count()
        for i in self.intersections:
            pressure = 0
            for road in i.in_roads:
                for k in i.road_lane_mapping[road]:
                    pressure += lane_vehicles[k]
            for road in i.out_roads:
                for k in i.road_lane_mapping[road]:
                    pressure -= lane_vehicles[k]
            pressures[i.id] = pressure
        return pressures
        
    def get_in_out_lanes(self):
        in_lanes = []
        out_lanes = []
        for i in self.intersections:
            for road in i.in_roads:
                for lane in i.road_lane_mapping[road]:
                    in_lanes.append(lane)
            for road in i.out_roads:
                for lane in i.road_lane_mapping[road]:
                    out_lanes.append(lane)
        # add in_lanes of virtual intersections which can be regarded as out_lanes of non-virtual intersections.
        for lane in self.all_lanes:
            if lane not in out_lanes:
                out_lanes.append(lane)
        return in_lanes, out_lanes

    def get_lane_pressure(self):
        '''
        get_lane_pressure
        Get pressure of each lane in an intersection. 
        Pressure of each lane equals to number of vehicles that in the in_lane minus number of vehicles that in out_lane.
        
        :param: None
        :return pressures: pressure of each lane
        '''
        lvc = self.get_lane_vehicle_count()
        pressures = {}
        pressures = {x:0 for x in self.in_lanes}
        for inter_obj in self.intersections:
            for lanelink in inter_obj.lanelinks:
                start, end = lanelink[0][0], lanelink[0][1]
                pressures[start] += lvc[start]
                pressures[start] -= lvc[end]
        return pressures

    def get_lane_waiting_time_count(self):
        '''
        get_lane_waiting_time_count
        Get waiting time of vehicles in each lane.
        
        :param: None
        :return result: waiting time of vehicles in each lane
        '''
        result = dict()
        for intsec in self.intersections:
            for lane in intsec.lanes:
                result.update({lane: intsec.full_observation[lane]['lane_waiting_time_count']})
        return result

    def get_lane_waiting_vehicle_count(self):
        '''
        get_lane_waiting_vehicle_count
        Get number of waiting vehicles in each lane.
        
        :param: None
        :return result: number of waiting vehicles in each lane
        '''
        result = dict()
        for intsec in self.intersections:
            for lane in intsec.lanes:
                result.update({lane: intsec.full_observation[lane]['lane_waiting_count']})
        return result

    def get_cur_phase(self):
        '''
        get_cur_phase
        Get current phase of each intersection.

        :param: None
        :return result: current phase of each intersection
        '''
        result = []
        for intsec in self.intersections:
            result.append(intsec.get_current_phase())
        return result

    def get_average_travel_time(self):
        '''
        get_average_travel_time
        Get average travel time of all vehicles.
        
        :param: None
        :return tvg_time: average travel time of all vehicles
        '''
        tvg_time = self.get_vehicles()
        return tvg_time

    def get_lane_vehicles(self):
        '''
        get_lane_vehicles
        Get vehicles' id of each lane.

        :param: None
        :return vehicle_lane: vehicles' id of each lane
        '''
        result = dict()
        for inter in self.intersections:
            for key in inter.full_observation.keys():
                result.update({key: inter.full_observation[key]})
        return result

    def get_lane_queue_length(self):
        '''
        get_lane_queue_length
        Get queue length of all lanes in the traffic network.
        
        :param: None
        :return result: queue length of all lanes
        '''
        #TODO: CHECK DEFINATION
        result = dict()
        for inter in self.intersections:
            for key in inter.full_observation.keys():
                result.update({key: inter.full_observation[key]['queue_length']})
        return result

    def get_lane_delay(self):
        '''
        get_lane_delay
        Get approximate delay of each lane. 
        Approximate delay of each lane equals to (1 - lane_avg_speed)/lane_speed_limit.
        
        :param: None
        :return lane_delay: approximate delay of each lane
        '''
        # the delay of each lane: 1 - lane_avg_speed/speed_limit
        # set speed limit to 11.11 by default
        lane_vehicles = self.get_lane_vehicles()
        lane_delay = dict()
        for key in lane_vehicles.keys():
            vehicles = lane_vehicles[key]['vehicles']
            lane_vehicle_count = len(vehicles)
            lane_avg_speed = 0.0
            speed_limit = self.eng.lane.getMaxSpeed(key)
            for vehicle in vehicles:
                speed = vehicle['speed']
                lane_avg_speed += speed
            if lane_vehicle_count == 0:
                lane_avg_speed = speed_limit
            else:
                lane_avg_speed /= lane_vehicle_count
            lane_delay[key] = 1 - lane_avg_speed / speed_limit
        return lane_delay

    # def get_plan_depart_time(self):
    #     """
    #     Get planned depart time for all vehicles appeared in sumo.rou.xml file.
    #     In SUMO and Cityflow, travel time = arriving time-planned depart time.
    #     Note: Not real depart time, but planned depart time.
    #     return: planned depart time of all vehicles.
    #     """
    #     vehicles_all = dict()
    #     tree = ET.parse(self.route)
    #     root = tree.getroot()
    #     vehicles_all.update({obj.attrib['id']: int(float(obj.attrib['depart'])) \
    #         for obj in root.iter('vehicle')})
    #     return vehicles_all

    def get_cur_throughput(self):
        '''
        get_cur_throughput
        Get vehicles' count in the whole roadnet at current step.

        :param: None
        :return throughput: throughput in the whole roadnet at current step
        '''
        throughput = len(self.vehicles)
        # TODO: check if only trach left cars
        return throughput

    def get_vehicle_lane(self):
        '''
        get_vehicle_lane
        Get current lane id and max speed of each vehicle that is running.

        :param: None
        :return vehicle_lane: current lane id of each vehicle
        :return vehicle_maxspeed: max speed of each vehicle
        '''
        # get the current lane of each vehicle. {vehicle_id: lane_id}
        vehicle_lane = {}
        for lane in self.all_lanes:
            vehicles =     self.eng.lane.getLastStepVehicleIDs(lane)
            for vehicle in vehicles:
                vehicle_lane[vehicle] = lane
                self.vehicle_maxspeed[(vehicle,lane)] = self.eng.vehicle.getAllowedSpeed(vehicle)
        return vehicle_lane, self.vehicle_maxspeed

    def get_vehicle_trajectory(self):
        '''
        get_vehicle_trajectory
        Get trajectory of vehicles that have entered in roadnet, including vehicle_id, enter time, leave time or current time.
        
        :param: None
        :return vehicle_trajectory: trajectory of vehicles that have entered in roadnet
        :return vehicle_maxspeed: max speed of each vehicle that have entered in roadnet
        '''
        # lane_id and time spent on the corresponding lane that each vehicle went through
        vehicle_lane, self.vehicle_maxspeed = self.get_vehicle_lane() # get vehicles on tne roads except turning
        vehicles = list(self.eng.vehicle.getIDList())
        # vehicles = [x for x in vehicle_lane]
        for vehicle in vehicles:
            if vehicle not in self.vehicle_trajectory:
                self.vehicle_trajectory[vehicle] = [[vehicle_lane[vehicle], int(self.eng.simulation.getTime()), 0]]
            else:
                if vehicle not in vehicle_lane.keys(): # vehicle is turning
                    continue
                if vehicle_lane[vehicle] == self.vehicle_trajectory[vehicle][-1][0]: # vehicle is running on the same lane 
                    self.vehicle_trajectory[vehicle][-1][2] += 1
                else: # vehicle has changed the lane
                    self.vehicle_trajectory[vehicle].append(
                        [vehicle_lane[vehicle], int(self.eng.simulation.getTime()), 0])
        return self.vehicle_trajectory, self.vehicle_maxspeed

    def get_real_delay(self):
        '''
        get_real_delay
        Calculate average real delay. 
        Real delay of a vehicle is defined as the time a vehicle has traveled within the environment minus the expected travel time.
        
        :param: None
        :return avg_delay: average real delay of all vehicles
        '''
        self.vehicle_trajectory, self.vehicle_maxspeed = self.get_vehicle_trajectory()
        for v in self.vehicle_trajectory:
            # get road level routes of vehicle
            routes = self.vehicle_trajectory[v] # lane_level
            for idx, lane in enumerate(routes):
                speed = min(self.eng.lane.getMaxSpeed(lane[0]), self.vehicle_maxspeed[(v,lane[0])])
                lane_length = self.eng.lane.getLength(lane[0])
                if idx == len(routes)-1: # the last lane
                    # judge whether the vehicle run over the whole lane.
                    lane_length = self.eng.vehicle.getLanePosition(v) if v in self.eng.vehicle.getIDList() else lane_length
                planned_tt = float(lane_length)/speed
                real_delay = lane[-1] - planned_tt if lane[-1]>planned_tt else 0.
                if v not in self.real_delay.keys():
                    self.real_delay[v] = real_delay
                else:
                    self.real_delay[v] += real_delay

        avg_delay = 0.
        count = 0
        for dic in self.real_delay.items():
            avg_delay += dic[1]
            count += 1
        avg_delay = avg_delay / count
        return avg_delay


    # ===================== Custom metrics for EMV experiment =====================
    def get_emv_speed(self):
        """返回当前 step 缓存的 EMV 速度（m/s）。若 EMV 不存在则返回 0。"""
        if not getattr(self, 'ev_enable', False):
            return 0.0
        return float(getattr(self, 'ev_last_speed', 0.0))

    def get_emv_waiting_time(self):
        """返回 EMV 的累计等待时间（速度<0.1 的累计秒数）。

        - 若已到达：返回 episode 内最终等待时间
        - 若在路网中：返回当前 step 的缓存等待时间
        - 若未注入/不存在：返回 None
        """
        if not getattr(self, 'ev_enable', False):
            return None
        if getattr(self, 'ev_finished', False) and getattr(self, 'ev_final_waiting_time', None) is not None:
            return float(self.ev_final_waiting_time)
        if getattr(self, 'ev_injected', False) and self._vehicle_exists(getattr(self, 'ev_id', None)):
            return float(getattr(self, 'ev_last_waiting_time', 0.0))
        return None

    def get_emv_travel_time(self):
        """返回 EMV 的行程时间（秒）。

        - 若已到达：返回最终 travel time
        - 若在路网中：返回当前时间 - 实际注入时间
        - 若未注入：返回 None
        """
        if not getattr(self, 'ev_enable', False):
            return None
        if getattr(self, 'ev_finished', False) and getattr(self, 'ev_final_travel_time', None) is not None:
            return float(self.ev_final_travel_time)
        if getattr(self, 'ev_injected', False) and getattr(self, 'ev_depart_simtime', None) is not None:
            return float(self.get_current_time() - self.ev_depart_simtime)
        return None


    def get_emv_avg_speed(self):
        """返回 EMV 的平均速度（m/s），按 ∫v dt / ∫dt 计算。

        - 若已到达：返回 episode 内最终平均速度
        - 若在路网中：返回当前累计平均速度
        - 若未注入/无数据：返回 None
        """
        if not getattr(self, 'ev_enable', False):
            return None
        if getattr(self, 'ev_finished', False) and getattr(self, 'ev_final_avg_speed', None) is not None:
            return float(self.ev_final_avg_speed)
        denom = float(getattr(self, 'ev_cum_travel_time', 0.0) or 0.0)
        if denom > 1e-6:
            return float(getattr(self, 'ev_cum_speed_time', 0.0) or 0.0) / denom
        return None

    def _iter_network_vehicle_ids(self, include_internal=False):
        """返回当前 step 在路网中的车辆集合（去重）。"""
        veh_ids = set()
        for lane in self.all_lanes:
            if (not include_internal) and str(lane).startswith(':'):
                continue
            try:
                for v in self.eng.lane.getLastStepVehicleIDs(lane):
                    veh_ids.add(v)
            except Exception:
                continue
        return veh_ids

    def get_step_stopped_vehicle_count(self, speed_threshold=0.1):
        """每个 step：全网停驶车辆数（速度 < speed_threshold）。"""
        stopped = 0
        for v in self._iter_network_vehicle_ids(include_internal=False):
            try:
                if self.eng.vehicle.getSpeed(v) < speed_threshold:
                    stopped += 1
            except Exception:
                continue
        return int(stopped)

    def get_step_total_waiting_time(self):
        """每个 step：全网累计等待时长之和（sum(waitingTime)）。"""
        total = 0.0
        for v in self._iter_network_vehicle_ids(include_internal=False):
            try:
                total += float(self.eng.vehicle.getWaitingTime(v))
            except Exception:
                continue
        return float(total)

    def get_step_lane_density(self, per_km=True, include_internal=False):
        """每个 step：每条车道的交通密度。

        默认输出单位为 veh/km（更直观）；若 per_km=False，则为 veh/m。
        """
        density = {}
        for lane in self.all_lanes:
            if (not include_internal) and str(lane).startswith(':'):
                continue
            try:
                cnt = int(self.eng.lane.getLastStepVehicleNumber(lane))
            except Exception:
                try:
                    cnt = len(self.eng.lane.getLastStepVehicleIDs(lane))
                except Exception:
                    continue
            try:
                length_m = float(self.eng.lane.getLength(lane))
            except Exception:
                length_m = 0.0
            if length_m <= 1e-6:
                density[lane] = 0.0
            else:
                denom = (length_m / 1000.0) if per_km else length_m
                density[lane] = float(cnt) / denom
        return density

    def get_step_emv_speed(self):
        """每个 step：EMV 速度（m/s），仅用于测试阶段日志。"""
        return self.get_emv_speed()

    def get_step_debug_metrics(self):
        """汇总测试阶段需要的 step-level 指标，方便外部一次性写入日志。"""
        result = {
            't': float(self.get_current_time()),
            'emv_speed': float(self.get_emv_speed()),
            'emv_travel_time': self.get_emv_travel_time(),
            'emv_waiting_time': self.get_emv_waiting_time(),
            'emv_avg_speed': self.get_emv_avg_speed(),
            'stopped_vehicle_count': int(self.get_step_stopped_vehicle_count()),
            'total_waiting_time': float(self.get_step_total_waiting_time()),
            'lane_density_veh_per_km': self.get_step_lane_density(per_km=True, include_internal=False),
        }
        if self.safety_diagnostics_enabled:
            result['signal_safety'] = self.get_signal_safety_debug_metrics()
        return result

    def get_signal_safety_debug_metrics(self):
        """Return direct current-step SUMO safety telemetry without changing control."""
        return {
            'simulation_step_seconds': float(self.eng.simulation.getDeltaT()),
            'collision_ids': sorted(map(str, self.eng.simulation.getCollidingVehiclesIDList())),
            'teleport_start_ids': sorted(map(str, self.eng.simulation.getStartingTeleportIDList())),
            'departed_ids': sorted(map(str, self.eng.simulation.getDepartedIDList())),
            'signal_states': [
                self.eng.trafficlight.getRedYellowGreenState(intersection.id)
                for intersection in self.intersections
            ],
            'signal_phase_indices': [
                int(self.eng.trafficlight.getPhase(intersection.id))
                for intersection in self.intersections
            ],
            'strict_signal_transition': bool(self.strict_signal_transition),
            'only_signal_control': bool(self.only_signal_control),
            'disable_route_guidance': bool(self.disable_route_guidance),
        }
    # ============================================================================

class EMVRouteGuidance:
    """应急车辆路径诱导控制器（轻量版）。

    - none: no-op
    - static: 注入后 findRoute + setRoute 一次（由 world._emv_apply_static_route_once 执行）
    - dynamic: 给 EV 开启 rerouting device，并设置 device.rerouting.period；后续由 SUMO 内部自动重路由
    - rl: 预留自定义诱导：尝试从 `route` 包加载控制器（如果不存在则 no-op）

    说明：
      - 该类的职责是“调度/启用”，而不是在 World 里写一堆 if/else。
      - dynamic 模式下不再每步手动调用 rerouteTraveltime（SUMO 自带 device 会做）。
    """

    def __init__(self, world, mode: str = 'none', period: float = 30.0, debug: bool = False, yaml_param=None):
        self.world = world
        self.mode = 'none' if getattr(world, 'disable_route_guidance', False) else (mode or 'none').lower()
        self.period = float(period or 0.0)
        self.debug = bool(debug)
        self.yaml_param = yaml_param or {}

        self._ev_id = None
        self._static_done = False
        self._dynamic_enabled = False
        self._rl_controller = None
        self._rl_warned = False
        self._rl_last_t = None

    def reset_episode(self):
        self._ev_id = None
        self._static_done = False
        self._dynamic_enabled = False
        self._rl_last_t = None
        # RL 控制器是否跨 episode 保留由其自身决定；这里不强行清掉


        # forward to underlying rl controller (if it defines reset_episode)
        if self._rl_controller is not None and hasattr(self._rl_controller, 'reset_episode'):
            try:
                self._rl_controller.reset_episode()
            except Exception:
                pass

    def on_ev_injected(self, ev_id: str):
        self._ev_id = ev_id
        self._static_done = False
        self._dynamic_enabled = False
        self._rl_last_t = None

        # rl 模式下尝试懒加载（避免在没有 route 包时 import 失败影响主流程）
        if self.mode == 'rl':
            self._ensure_rl_controller()

            if self._rl_controller is not None and hasattr(self._rl_controller, 'on_ev_injected'):
                try:
                    self._rl_controller.on_ev_injected(ev_id)
                except Exception:
                    pass

    def tick(self):
        if getattr(self.world, 'disable_route_guidance', False):
            return
        mode = self.mode
        if not mode or mode == 'none':
            return

        w = self.world
        if not getattr(w, 'ev_enable', False):
            return
        if not getattr(w, 'ev_injected', False):
            return
        if getattr(w, 'ev_finished', False):
            return

        ev_id = self._ev_id or getattr(w, 'ev_id', None)
        if not ev_id:
            return
        if not w._vehicle_exists(ev_id):
            return

        if mode == 'static':
            if not self._static_done:
                w._emv_apply_static_route_once()
                self._static_done = bool(getattr(w, 'ev_route_applied', False))
            return

        if mode == 'dynamic':
            if not self._dynamic_enabled:
                self._enable_rerouting_device(ev_id)
                self._dynamic_enabled = True
            return

        if mode == 'rl':
            self._tick_rl(ev_id)
            return

    def _enable_rerouting_device(self, ev_id: str):
        w = self.world
        if getattr(w, 'disable_route_guidance', False):
            return
        try:
            w.eng.vehicle.setParameter(ev_id, 'has.rerouting.device', 'true')
            w.eng.vehicle.setParameter(ev_id, 'device.rerouting.period', str(self.period))

            # 可选：额外 per-vehicle rerouting 参数（如果你在 YAML 里提供）
            extra = self.yaml_param.get('emv_rerouting_params', None)
            if isinstance(extra, dict):
                for k, v in extra.items():
                    try:
                        w.eng.vehicle.setParameter(ev_id, str(k), str(v))
                    except Exception:
                        pass

            # 兼容旧字段：表示“路由模块已生效过”
            try:
                w.ev_route_applied = True
            except Exception:
                pass

            if self.debug:
                print(f"[EMVRoute] dynamic: rerouting device enabled for {ev_id}, period={self.period}s")
        except Exception as e:
            if self.debug:
                print(f"[EMVRoute] dynamic: enable rerouting device failed: {e}")

    def _ensure_rl_controller(self):
        if self._rl_controller is not None:
            return
        # 尝试从项目的 route 包加载一个控制器（你后续实现时只要提供 build_router(...) 或 build_route_guidance(...) 即可）
        import importlib
        candidates = [
            # Project-local EMV routing package
            ('EMVroute', 'build_router'),
            ('EMVroute', 'build_route_guidance'),
            ('EMVroute', 'build_emv_router'),
            ('EMVroute.ppo_route', 'build_router'),
            ('EMVroute.ppo_route', 'build_route_guidance'),

            ('route', 'build_router'),
            ('route', 'build_route_guidance'),
            ('route', 'build_emv_router'),
            ('route.router', 'build_router'),
            ('route.routing', 'build_router'),
        ]
        for mod_name, fn_name in candidates:
            try:
                mod = importlib.import_module(mod_name)
            except Exception:
                continue
            fn = getattr(mod, fn_name, None)
            if fn is None:
                continue
            # 尝试若干常见签名
            for kwargs in (
                {'world': self.world, 'cfg': self.yaml_param},
                {'world': self.world, 'config': self.yaml_param},
                {'cfg': self.yaml_param},
                {'config': self.yaml_param},
                {},
            ):
                try:
                    self._rl_controller = fn(**kwargs)
                    if self.debug:
                        print(f"[EMVRoute] rl: loaded controller via {mod_name}.{fn_name}")
                    return
                except TypeError:
                    continue
                except Exception:
                    continue
        # 没找到就保持 None

    def _tick_rl(self, ev_id: str):
        w = self.world
        if getattr(w, 'disable_route_guidance', False):
            return
        self._ensure_rl_controller()
        if self._rl_controller is None:
            if self.debug and not self._rl_warned:
                self._rl_warned = True
                print("[EMVRoute] rl: route package/controller not found (no-op).")
            return

        # 控制调用频率（默认按 period 秒一次；period<=0 则每步）
        t = float(getattr(w, 'get_current_time')())
        if self.period and self.period > 1e-6:
            if self._rl_last_t is not None and (t - float(self._rl_last_t)) + 1e-9 < float(self.period):
                return
        self._rl_last_t = t

        ctl = self._rl_controller
        # 允许多种接口：tick/step/get_route
        try:
            if hasattr(ctl, 'tick'):
                ctl.tick(ev_id=ev_id, t=t)
                return
            if hasattr(ctl, 'step'):
                ctl.step(ev_id=ev_id, t=t)
                return
            if hasattr(ctl, 'get_route'):
                edges = ctl.get_route(ev_id=ev_id, t=t)
            elif hasattr(ctl, 'plan'):
                edges = ctl.plan(ev_id=ev_id, t=t)
            else:
                edges = None
            if edges:
                w.eng.vehicle.setRoute(ev_id, list(edges))
                if self.debug:
                    print(f"[EMVRoute] rl: setRoute applied, nEdges={len(edges)}")
        except Exception as e:
            if self.debug:
                print(f"[EMVRoute] rl: controller error: {e}")
