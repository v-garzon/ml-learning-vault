import os
import sys
import math
from typing import Any, SupportsFloat

import torch
import gymnasium as gym

import ray
from ray import air, tune
from ray.air.integrations.wandb import WandbLoggerCallback
from ray.tune.registry import register_env
from ray.rllib.utils import check_env
from ray.tune.logger import pretty_print

# import algorithm config
from ray.rllib.algorithms.dqn import DQNConfig

# Import environment getter
from Env import get_environment, TradingEnv, MyEnv
from _strategies import *

# Initialize Ray, restart in case is already running
if ray.is_initialized():
    ray.shutdown()
ray.init(
    num_cpus=16, 
    num_gpus=1,
    dashboard_host='localhost',
    dashboard_port=8000)
print(ray.available_resources(), '\n')


# Setup environment config
env_config = {
    'market': 'eurusd',
    'timeframe': 'm5',
    'train_eval': 0.8,
    'date_from': 200_000, # here was the issue
    'strat': 'BuyAndHold',
    'clean_data': False,
    'spread': 0.0, 
    'commission_per_lot': 0.0,
    'deviation_by_time': 0.0,
    'cash': 200,
    'margin': 0.033,
    'trade_on_close': False,
    'hedging': False,
    'exclusive_orders': False,
    'training': True
}

# Setup ReplayBuffer config
replay_buffer_config = {
    'type': 'MultiAgentPrioritizedReplayBuffer',
    'capacity': 50000,
    'prioritized_replay_buffer': 0.5,
}


# Set up Exploration config
exploration_config = {
    'epsilon_timesteps': 2000,
    'final_epsilon': 0.0
}


# Setup Algorithm config
layers_mul = 2
layers_len = 3
layers = [int(math.pow(2, i+2+layers_mul)) for i in range(layers_len)] # [math.pow(2*layers_mul, (i+2)) for i in range(3)]
layers.reverse()

config = (
    DQNConfig()
    # .callbacks()
    .debugging(
        seed=42, 
        log_level='ERROR'
    )
    .environment(
        env=MyEnv, 
        env_config=env_config,
    )
    .evaluation(
        evaluation_interval=1, # evaluate every 10 training iterations
        evaluation_duration=1, # run evaluation for 1 episode
        evaluation_duration_unit='episodes', 
        evaluation_num_workers=1,
        evaluation_parallel_to_training=True,
        evaluation_config={
            'env_config': {
                'training': False
            },
            'explore': False
        }
    )
    # .experimental()       # usage of experimental settings
    # .fault_tolerance()    # handle workers failures
    .framework(
        framework='torch'
    )
    # .multi_agent()        # for running multiple policies
    # .offline_data()       # IDK
    .python_environment(    # The extra python environments need to set for worker processes.
        extra_python_environs_for_worker={
            'CUBLAS_WORKSPACE_CONFIG': ':4096:2'    # this does not work
        }
    )
    # .reporting()          # Control custom metrics and control when Algorithm.training_step() is called by Algorithm.train()
    .resources(
        num_gpus=1,
        num_cpus_per_worker=1
    )
    # .rl_module()          # for enabling RLModule API and using rl_modules; see: https://docs.ray.io/en/latest/rllib/package_ref/rl_modules.html
    .exploration(
        explore=True, 
        exploration_config=exploration_config
    )
    .rollouts(num_rollout_workers=6,
              rollout_fragment_length=3,
            #   num_envs_per_worker=4
              )
    .training(
        num_atoms=51,
        noisy=True,
        gamma=0.99,
        lr=1e-4,
        hiddens=layers,
        n_step=3,
        double_q=True,
        dueling=True,
        replay_buffer_config=replay_buffer_config
    )
)
dqn_algo = config.build()
# from torchinfo import summary
# summary(dqn_algo.get_policy().model)

tune.run('DQN', 
         config=config.to_dict(), 
         local_dir='Library/', 
         stop={'timesteps_total': env_config['date_from']*config.num_rollout_workers*config.num_envs_per_worker*10},
         callbacks=[
             WandbLoggerCallback(
                project='RLlib_trading', 
                group='Rainbow', 
                save_checkpoints=True,
                upload_checkpoints=True,
                # name='First try',
                notes='This is a first try.',
                config=config.to_dict())
         ])




