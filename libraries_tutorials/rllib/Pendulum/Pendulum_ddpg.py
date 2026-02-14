import os
import sys
import time
import warnings
import numpy as np
import pandas as pd

# Import gymnasium for environment
import gymnasium as gym

# Import ray
import ray
from ray import air, tune
from ray.air.integrations.wandb import WandbLoggerCallback
from ray.tune.registry import register_env
from ray.tune.logger import pretty_print

# Import algorithm config
from ray.rllib.algorithms.ddpg import DDPGConfig
from ray.rllib.algorithms.callbacks import DefaultCallbacks
# print(pretty_print(DDPGConfig().to_dict()))

# warnings.simplefilter('ignore', UserWarning)   # only works when training in loops


# Initialize Ray, restart in case is already running
if ray.is_initialized():
    ray.shutdown()
ray.init()


# Create Gym environment and register it.
def env_creator(env_config):
    return gym.make('Pendulum-v1')

register_env('my_env', env_creator)


# Replay buffer config
replay_buffer_config = {
    "type": "MultiAgentPrioritizedReplayBuffer",
    'capacity': 10000,
    'worker_side_prioritization': False
}

# Create a config object
config = (
    DDPGConfig()
    .environment(env='my_env', env_config={})
    .framework('torch')
    .debugging(seed=42, log_level='ERROR')
    .exploration(explore=True, exploration_config={
        'type': 'OrnsteinUhlenbeckNoise',
        'scale_timesteps': 10000,
        'initial_scale': 1.0,
        'final_scale': 0.02,
        'ou_base_scale': 0.1,
        'ou_theta': 0.15,
        'ou_sigma': 0.2
    })
    .training(
        # === Model ===
        actor_hiddens=[64, 64],
        critic_hiddens=[64, 64],
        n_step=1,
        gamma=0.99,
        target_network_update_freq=0,
        tau=0.001,
        # === Replay buffer ===
        replay_buffer_config=replay_buffer_config,
        num_steps_sampled_before_learning_starts=500,
        # === Optimization ===
        actor_lr=0.001,
        critic_lr=0.001,
        use_huber=True,
        huber_threshold=1.0,
        l2_reg=1e-6,
        train_batch_size=64,
    )
    .rollouts(num_rollout_workers=1, 
              rollout_fragment_length=1,
              )
    .resources(num_gpus=int(os.environ.get('RLLIB_NUM_GPUS', '1')))
    
)

# Build algo
algo = config.build()


# Run
# num_episodes = 30
# for ep in range(num_episodes):
    # results = algo.train()
    # print(pretty_print(results))
    # print('episode_reward_mean: ', results['episode_reward_mean'])
tune.run('DDPG', 
         config=config, 
         local_dir='Pendulum/Pendulum_v1', 
         stop={'timesteps_total': 30000},
         callbacks=[
             WandbLoggerCallback(project='RLlib_tutorial', group='Pendulum_DDPG')
         ])



 

