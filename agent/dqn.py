from . import RLAgent
from common.registry import Registry
from agent import utils
import numpy as np
import os
import gym

from generator import LaneVehicleGenerator, IntersectionPhaseGenerator, IntersectionVehicleGenerator, CustomRewardGenerator
from agent.replay_buffer import RingReplayBuffer

import torch
from torch import nn
import torch.nn.functional as F
import torch.optim as optim
from torch.nn.utils import clip_grad_norm_


@Registry.register_model('preflight_changsha_5_dqn_behavior_state_reward')
@Registry.register_model('preflight_changsha_4_dqn_behavior_state')
@Registry.register_model('preflight_changsha_3_dqn_signal_only')
@Registry.register_model('smoke_screen_1_dqn_bs')
@Registry.register_model('exp_screen_1_dqn_bs')
@Registry.register_model('exp_top_200ep_1_dqn_bs')
@Registry.register_model('exp_changsha_gpu_filtered_smoke_5_dqn_behavior_state_reward')
@Registry.register_model('exp_changsha_gpu_filtered_smoke_4_dqn_behavior_state')
@Registry.register_model('exp_changsha_gpu_filtered_5_dqn_behavior_state_reward')
@Registry.register_model('exp_changsha_gpu_filtered_4_dqn_behavior_state')
@Registry.register_model('exp_changsha_gpu_formal_subset_5_dqn_behavior_state_reward')
@Registry.register_model('exp_changsha_gpu_formal_subset_4_dqn_behavior_state')
@Registry.register_model('exp_changsha_gpu_formal_main_preflight_5_dqn_behavior_state_reward')
@Registry.register_model('exp_changsha_gpu_formal_main_preflight_4_dqn_behavior_state')
@Registry.register_model('exp_changsha_gpu_formal_main_preflight_3_dqn_signal_only')
@Registry.register_model('exp_changsha_gpu_formal_main_libsumo_preflight_5_dqn_behavior_state_reward')
@Registry.register_model('exp_changsha_gpu_formal_main_libsumo_preflight_4_dqn_behavior_state')
@Registry.register_model('exp_changsha_gpu_formal_main_libsumo_preflight_3_dqn_signal_only')
@Registry.register_model('exp_changsha_gpu_formal_main_libsumo_5_dqn_behavior_state_reward')
@Registry.register_model('exp_changsha_gpu_formal_main_libsumo_4_dqn_behavior_state')
@Registry.register_model('exp_changsha_gpu_formal_main_libsumo_3_dqn_signal_only')
@Registry.register_model('exp_changsha_gpu_formal_main_libsumo_extend_200ep_5_dqn_behavior_state_reward')
@Registry.register_model('exp_changsha_gpu_formal_main_libsumo_extend_200ep_4_dqn_behavior_state')
@Registry.register_model('exp_changsha_gpu_formal_main_libsumo_extend_200ep_3_dqn_signal_only')
@Registry.register_model('exp_changsha_gpu_formal_main_fast_5_dqn_behavior_state_reward')
@Registry.register_model('exp_changsha_gpu_formal_main_fast_4_dqn_behavior_state')
@Registry.register_model('exp_changsha_gpu_formal_main_fast_3_dqn_signal_only')
@Registry.register_model('exp_changsha_gpu_formal_main_5_dqn_behavior_state_reward')
@Registry.register_model('exp_changsha_gpu_formal_main_4_dqn_behavior_state')
@Registry.register_model('exp_changsha_gpu_formal_main_3_dqn_signal_only')
@Registry.register_model('exp_changsha_gpu_5_dqn_behavior_state_reward')
@Registry.register_model('exp_changsha_gpu_4_dqn_behavior_state')
@Registry.register_model('exp_changsha_gpu_3_dqn_signal_only')
@Registry.register_model('exp_changsha_gpu_benchmark_3_dqn')
@Registry.register_model('exp_changsha_gpu_smoke_3_dqn')
@Registry.register_model('gpu_benchmark_changsha_3_dqn')
@Registry.register_model('gpu_smoke_changsha_3_dqn')
@Registry.register_model('exp_changsha_5_dqn_behavior_state_reward')
@Registry.register_model('exp_changsha_4_dqn_behavior_state')
@Registry.register_model('exp_changsha_3_dqn_signal_only')
@Registry.register_model('exp_5_dqn_behavior_state_reward')
@Registry.register_model('exp_4_dqn_behavior_state')
@Registry.register_model('exp_3_dqn_signal_only')
@Registry.register_model('dqn')
class DQNAgent(RLAgent):
    '''
    DQNAgent determines each intersection's action with its own intersection information.
    '''
    def __init__(self, world, rank):
        super().__init__(world, world.intersection_ids[rank])
        self.buffer_size = Registry.mapping['trainer_mapping']['setting'].param['buffer_size']
        self.replay_buffer = RingReplayBuffer(self.buffer_size)

        self.world = world
        self.sub_agents = 1
        self.rank = rank

        self.phase = Registry.mapping['model_mapping']['setting'].param['phase']
        self.one_hot = Registry.mapping['model_mapping']['setting'].param['one_hot']

        # get generator for each DQNAgent
        inter_id = self.world.intersection_ids[self.rank]
        inter_obj = self.world.id2intersection[inter_id]
        self.inter = inter_obj
        self.ob_generator = LaneVehicleGenerator(self.world,  self.inter, ['lane_count'], in_only=True, average=None)

        self.phase_generator = IntersectionPhaseGenerator(world,  self.inter, ["phase"],
                                                          targets=["cur_phase"], negative=False)

        self.reward_generator = CustomRewardGenerator(self.world, inter_obj, scheme="scheme_a")

        self.action_space = gym.spaces.Discrete(len(self.world.id2intersection[inter_id].phases))

        if self.phase:
            if self.one_hot:
                self.ob_length = self.ob_generator.ob_length + len(self.world.id2intersection[inter_id].phases)
            else:
                self.ob_length = self.ob_generator.ob_length + 1
        else:
            self.ob_length = self.ob_generator.ob_length

        self.gamma = Registry.mapping['model_mapping']['setting'].param['gamma']
        self.grad_clip = Registry.mapping['model_mapping']['setting'].param['grad_clip']
        self.epsilon = Registry.mapping['model_mapping']['setting'].param['epsilon']
        self.epsilon_decay = Registry.mapping['model_mapping']['setting'].param['epsilon_decay']
        self.epsilon_min = Registry.mapping['model_mapping']['setting'].param['epsilon_min']
        self.learning_rate = Registry.mapping['model_mapping']['setting'].param['learning_rate']
        self.vehicle_max = Registry.mapping['model_mapping']['setting'].param['vehicle_max']
        self.batch_size = Registry.mapping['model_mapping']['setting'].param['batch_size']
        self.device = self._resolve_device()

        self.model = self._build_model().to(self.device)
        self.target_model = self._build_model().to(self.device)
        self.update_target_network()
        self.criterion = nn.MSELoss(reduction='mean')
        self.optimizer = optim.RMSprop(self.model.parameters(),
                                       lr=self.learning_rate,
                                       alpha=0.9, centered=False, eps=1e-7)

    def _resolve_device(self):
        model_param = Registry.mapping['model_mapping']['setting'].param
        use_gpu = bool(model_param.get('use_gpu', False))
        configured_device = str(model_param.get('device', 'cuda' if use_gpu else 'cpu')).lower()
        if use_gpu and torch.cuda.is_available():
            device_name = configured_device if configured_device.startswith('cuda') else 'cuda'
        else:
            if use_gpu and not torch.cuda.is_available():
                print('[DQNDevice] use_gpu=true but CUDA is unavailable; falling back to cpu.')
            device_name = 'cpu'
        device = torch.device(device_name)
        print('[DQNDevice] rank={} use_gpu={} device={}'.format(self.rank, use_gpu, device))
        return device

    def __repr__(self):
        return self.model.__repr__()

    def reset(self):
        '''
        reset
        Reset information, including ob_generator, phase_generator, queue, delay, etc.

        :param: None
        :return: None
        '''
        inter_id = self.world.intersection_ids[self.rank]
        inter_obj = self.world.id2intersection[inter_id]
        self.ob_generator = LaneVehicleGenerator(self.world, inter_obj, ['lane_count'], in_only=True, average=None)
        self.phase_generator = IntersectionPhaseGenerator(self.world, inter_obj, ["phase"],
                                                          targets=["cur_phase"], negative=False)

        self.reward_generator = CustomRewardGenerator(self.world, inter_obj, scheme="scheme_a")

        self.queue = LaneVehicleGenerator(self.world, inter_obj,
                                                     ["lane_waiting_count"], in_only=True,
                                                     negative=False)
        self.delay = LaneVehicleGenerator(self.world, inter_obj,
                                                     ["lane_delay"], in_only=True, average="all",
                                                     negative=False)

    def get_ob(self):
        '''
        get_ob
        Get observation from environment.

        :param: None
        :return x_obs: observation generated by ob_generator
        '''
        x_obs = []
        x_obs.append(self.ob_generator.generate())
        x_obs = np.array(x_obs, dtype=np.float32)
        return x_obs

    def get_reward(self):
        '''
        get_reward
        Get reward from environment.

        :param: None
        :return rewards: rewards generated by reward_generator
        '''
        rewards = []
        rewards.append(self.reward_generator.generate())
        rewards = np.squeeze(np.array(rewards))
        return rewards

    def get_phase(self):
        '''
        get_phase
        Get current phase of intersection(s) from environment.

        :param: None
        :return phase: current phase generated by phase_generator
        '''
        phase = []
        phase.append(self.phase_generator.generate())
        # phase = np.concatenate(phase, dtype=np.int8)
        phase = (np.concatenate(phase)).astype(np.int8)
        return phase

    def get_action(self, ob, phase, test=False):
        '''
        get_action
        Generate action.

        :param ob: observation
        :param phase: current phase
        :param test: boolean, decide whether is test process
        :return action: action that has the highest score
        '''
        if not test:
            if np.random.rand() <= self.epsilon:
                return self.sample()
        if self.phase:
            if self.one_hot:
                feature = np.concatenate([ob, utils.idx2onehot(phase, self.action_space.n)], axis=1)
            else:
                feature = np.concatenate([ob, phase], axis=1)
        else:
            feature = ob
        observation = torch.as_tensor(feature, dtype=torch.float32, device=self.device)
        # TODO: no need to calculate gradient when interacting with environment
        actions = self.model(observation, train=False)
        actions = actions.detach().cpu().numpy()
        return np.argmax(actions, axis=1)

    def sample(self):
        '''
        sample
        Sample action randomly.

        :param: None
        :return: action generated randomly.
        '''
        return np.random.randint(0, self.action_space.n, self.sub_agents)

    def _build_model(self):
        '''
        _build_model
        Build a DQN model.

        :param: None
        :return model: DQN model
        '''
        model = DQNNet(self.ob_length, self.action_space.n)
        return model

    def remember(self, last_obs, last_phase, actions, actions_prob, rewards, obs, cur_phase, done, key):
        '''
        remember
        Put current step information into replay buffer for training agent later.

        :param last_obs: last step observation
        :param last_phase: last step phase
        :param actions: actions executed by intersections
        :param actions_prob: the probability that the intersections execute the actions
        :param rewards: current step rewards
        :param obs: current step observation
        :param cur_phase: current step phase
        :param done: boolean, decide whether the process is done
        :param key: key to store this record, e.g., episode_step_agentid
        :return: None
        '''
        self.replay_buffer.append((key, (last_obs, last_phase, actions, rewards, obs, cur_phase)))

    def _batchwise(self, samples):
        '''
        _batchwise
        Reconstruct the samples into batch form(last state, current state, reward, action).

        :param samples: original samples record in replay buffer
        :return state_t, state_tp, rewards, actions: information with batch form
        '''
        obs_t = np.concatenate([item[1][0] for item in samples])
        obs_tp = np.concatenate([item[1][4] for item in samples])
        if self.phase:
            if self.one_hot:
                phase_t = np.concatenate([utils.idx2onehot(item[1][1], self.action_space.n) for item in samples])
                phase_tp = np.concatenate([utils.idx2onehot(item[1][5], self.action_space.n) for item in samples])
            else:
                phase_t = np.concatenate([item[1][1] for item in samples])
                phase_tp = np.concatenate([item[1][5] for item in samples])
            feature_t = np.concatenate([obs_t, phase_t], axis=1)
            feature_tp = np.concatenate([obs_tp, phase_tp], axis=1)
        else:
            feature_t = obs_t
            feature_tp = obs_tp
        state_t = torch.as_tensor(feature_t, dtype=torch.float32, device=self.device)
        state_tp = torch.as_tensor(feature_tp, dtype=torch.float32, device=self.device)
        rewards = torch.as_tensor(np.array([item[1][3] for item in samples]), dtype=torch.float32, device=self.device)  # TODO: BETTER WA
        actions = torch.as_tensor(np.array([item[1][2] for item in samples]), dtype=torch.long, device=self.device)
        return state_t, state_tp, rewards, actions

    def train(self):
        '''
        train
        Train the agent, optimize the action generated by agent.

        :param: None
        :return: value of loss
        '''
        samples = self.replay_buffer.sample(self.batch_size)
        b_t, b_tp, rewards, actions = self._batchwise(samples)
        out = self.target_model(b_tp, train=False)
        target = rewards + self.gamma * torch.max(out, dim=1)[0]
        target_f = self.model(b_t, train=False).clone()
        for i, action in enumerate(actions):
            target_f[i][action.item()] = target[i]
        loss = self.criterion(self.model(b_t, train=True), target_f)
        self.optimizer.zero_grad()
        loss.backward()
        clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.optimizer.step()
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        return loss.detach().cpu().numpy()

    def update_target_network(self):
        '''
        update_target_network
        Update params of target network.

        :param: None
        :return: None
        '''
        weights = self.model.state_dict()
        self.target_model.load_state_dict(weights)

    def load_model(self, e):
        '''
        load_model
        Load model params of an episode.

        :param e: specified episode
        :return: None
        '''
        model_name = os.path.join(Registry.mapping['logger_mapping']['path'].path,
                                  'model', f'{e}_{self.rank}.pt')
        self.model = self._build_model().to(self.device)
        self.model.load_state_dict(torch.load(model_name, map_location=self.device))
        self.target_model = self._build_model().to(self.device)
        self.target_model.load_state_dict(torch.load(model_name, map_location=self.device))

    def save_model(self, e):
        '''
        save_model
        Save model params of an episode.

        :param e: specified episode, used for file name
        :return: None
        '''
        path = os.path.join(Registry.mapping['logger_mapping']['path'].path, 'model')
        if not os.path.exists(path):
            os.makedirs(path)
        model_name = os.path.join(path, f'{e}_{self.rank}.pt')
        torch.save(self.target_model.state_dict(), model_name)


class DQNNet(nn.Module):
    '''
    DQNNet consists of 3 dense layers.
    '''
    def __init__(self, input_dim, output_dim):
        super(DQNNet, self).__init__()
        self.dense_1 = nn.Linear(input_dim, 20)
        self.dense_2 = nn.Linear(20, 20)
        self.dense_3 = nn.Linear(20, output_dim)

    def _forward(self, x):
        x = F.relu(self.dense_1(x))
        x = F.relu(self.dense_2(x))
        x = self.dense_3(x)
        return x

    def forward(self, x, train=True):
        if train:
            return self._forward(x)
        else:
            with torch.no_grad():
                return self._forward(x)
