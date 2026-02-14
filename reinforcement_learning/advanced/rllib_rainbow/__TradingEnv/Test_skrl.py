from Env import TradingEnv, Strategy

import pandas as pd
import numpy as np
import pandas_ta as ta

import torch
import torch.nn as nn

from gymnasium.spaces import Discrete, Box


# Import the skrl components to build the RL system
from skrl.models.torch import Model, CategoricalMixin, DeterministicMixin
from skrl.memories.torch import RandomMemory
from skrl.agents.torch.ppo import PPO, PPO_DEFAULT_CONFIG
from skrl.resources.schedulers.torch import KLAdaptiveRL
from skrl.resources.preprocessors.torch import RunningStandardScaler
from skrl.trainers.torch import SequentialTrainer
from skrl.envs.torch import wrap_env
from skrl.utils import set_seed



# Set the seed for reproducibility
seed = set_seed(42)



# Define the shared model (stochastic and deterministic models) for the agent using mixins.
class Shared(CategoricalMixin, DeterministicMixin, Model):
    def __init__(self, observation_space, action_space, device, clip_actions=False,
                 unnormalized_log_prob=True):
        Model.__init__(self, observation_space, action_space, device)
        CategoricalMixin.__init__(self, unnormalized_log_prob)
        DeterministicMixin.__init__(self, clip_actions)

        self.net = nn.Sequential(
            nn.Linear(self.num_observations, 10),
            nn.ELU(),
            nn.Linear(10, 5),
            nn.ELU()
        )

        # Separated layers ('policy')
        self.policy_layer = nn.Linear(5, self.num_actions)
        
        # Separated layers ('value')
        self.value_layer = nn.Linear(5, 1)

    def act(self, inputs, role):
        if role == 'policy':
            return CategoricalMixin.act(self, inputs, role)
        elif role == 'value':
            return DeterministicMixin.act(self, inputs, role)
        
    def compute(self, inputs, role):
        if role == 'policy':
            return self.policy_layer(self.net(inputs['states'])), {}
        elif role == 'value':
            return self.value_layer(self.net(inputs['states'])), {}
        


# Load and wrap the Trading environment
data = pd.read_parquet('./EURUSD_M1.parquet')
data = data[-200_000:-100_000]

data['RSI'] = ta.rsi(data.Close, 14)

class strat1(Strategy):
    
    def init(self):
        
        self.prev_closed_count = 0
        self.steps_done = 0
        self.prev_equity = self.equity

        low = self.data.Low.min()
        high = self.data.High.max()

        obserbation_shape = (4,)

        self.action_space = Discrete(2)
        self.observation_space = Box(
            low=np.full(obserbation_shape, low),
            high=np.full(obserbation_shape, high),
            shape=obserbation_shape,
            dtype=np.float32
        )
        self.start = 1
    
    def precompute_state(self, data):
        pass

    def reset(self):
        self.prev_closed_count = 0

    def step(self, action):
        self.steps_done +=1

        # close trade
        if len(self.trades) == 1:
            if self.trades[-1].is_long and action != 2:
                self.trades[-1].close()
            if self.trades[-1].is_short and action != 1:
                self.trades[-1].close()
        
        # open_trade
        if len(self.trades) == 0:
            if action == 2:
                self.buy(size=0.5)
            elif action == 1:
                self.sell(size=0.5)

    def get_state(self, pre_state):
        idx = self.data.index[-1]
        op = self.data.Open[-1]
        hi = self.data.High[-1]
        lo = self.data.Low[-1]
        cl = self.data.Close[-1]
        return np.array([op, hi, lo, cl])

    def get_reward(self):
        reward = 0
        # reward += return in pl_pct of trade when closed
        if len(self.closed_trades) > self.prev_closed_count:
            reward += self.closed_trades[-1].pl_pct
            self.prev_closed_count = len(self.closed_trades)


        # reward += log_return of equity
        log_equity = np.log(self.equity / self.prev_equity)
        reward += log_equity
        self.prev_equity = self.equity

        return reward

    def get_done(self):
        pass

    def get_truncated(self):
        pass

    def get_info(self):
        return {
            'equity': self.equity,           
        }
    
env = TradingEnv(
    data=data,
    strategy=strat1,
    cash=10_000,
    margin=1/10,
    commission={
        'spread': 0.0002,
        'commission': 0,
    },
    pair_info={
        'price_per_lot': 100_000,
        'max_lots': 100.,
        'min_lots': .01
    }
)
env = wrap_env(env)

device = env.device



# Instantiate a RandomMemory as rollout buffer (any memory can be used for this)
memory = RandomMemory(memory_size=800, num_envs=env.num_envs, device=device)



# Instantiate the agent's models (function approximators).
# PPO requires 2 models, visit its documentation for more details
# https://skrl.readthedocs.io/en/latest/modules/skrl.agents.ppo.html#spaces-and-models
models_ppo = {}
models_ppo['policy'] = Shared(env.observation_space, env.action_space, device)
models_ppo['value'] = models_ppo['policy']



# Configure and instantiate the agent.
# Only modify some of the default configuration, visit its documentation to see all the options
# https://skrl.readthedocs.io/en/latest/modules/skrl.agents.ppo.html#configuration-and-hyperparameters
cfg_ppo = PPO_DEFAULT_CONFIG.copy()
cfg_ppo['rollouts'] = memory.memory_size     # memory size
cfg_ppo['learning_epochs'] = 5
cfg_ppo['min_batches'] = 200     
cfg_ppo['discount_factor'] = 0.99
cfg_ppo['lambda'] = 0.95
cfg_ppo['learning_rate'] = 5e-5
cfg_ppo['learning_rate_scheduler'] = KLAdaptiveRL
cfg_ppo['learning_rate_scheduler_kwargs'] = {'kl_threshold': 0.002}
cfg_ppo['random_timesteps'] = 0
cfg_ppo['learning_starts'] = 0
cfg_ppo['grad_norm_clip'] = 1.0
cfg_ppo['ratio_clip'] = 0.5
cfg_ppo['value_clip'] = 0.2
cfg_ppo['clip_predicted_values'] = True
cfg_ppo['entropy_loss_scale'] = 0.0
cfg_ppo['value_loss_scale'] = 2.0
cfg_ppo['kl_threshold'] = 0
cfg_ppo['rewards_shaper'] = lambda rewards, timestep, timesteps: rewards
cfg_ppo['state_preprocessor'] = RunningStandardScaler
cfg_ppo['state_preprocessor_kwargs'] = {'size': env.observation_space, 'device': device}
cfg_ppo['value_preprocessor'] = RunningStandardScaler
cfg_ppo['value_preprocessor_kwargs'] = {'size': 1, 'device': device}
# logging to Tensorboard and write checkpoints each 200 and 2000 timesteps respectively
cfg_ppo['experiment']['directory'] = 'skrl/runs'
cfg_ppo['experiment']['experiment_name'] = 'train'
cfg_ppo['experiment']['write_interval'] = 200
cfg_ppo['experiment']['checkpoint_interval'] = 2000


agent = PPO(
    models=models_ppo,
    memory=memory,
    cfg=cfg_ppo,
    observation_space=env.observation_space,
    action_space=env.action_space,
    device=device
)


# Configure and instantiate the RL trainer
cfg_trainer = {
    'timesteps': len(data) * 10, 
    'headless': True        # whether to use headless mode (no rendering)
    }
trainer = SequentialTrainer(cfg=cfg_trainer, env=env, agents=agent)



# Start training
trainer.train()




