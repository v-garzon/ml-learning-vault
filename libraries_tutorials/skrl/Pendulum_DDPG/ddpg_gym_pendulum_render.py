import time

import gymnasium as gym

import torch
import torch.nn as nn
import torch.nn.functional as F

# Import the skrl components to build the RL system
from skrl.models.torch import Model, DeterministicMixin
from skrl.agents.torch.ddpg import DDPG, DDPG_DEFAULT_CONFIG
from skrl.trainers.torch import SequentialTrainer
from skrl.envs.torch import wrap_env



# Define only the policy for evaluation
class DeterministicActor(DeterministicMixin, Model):
    def __init__(self, observation_space, action_space, device, clip_actions=False):
        Model.__init__(self, observation_space, action_space, device)
        DeterministicMixin.__init__(self, clip_actions)

        self.linear_layer_1 = nn.Linear(self.num_observations, 400)
        self.linear_layer_2 = nn.Linear(400, 300)
        self.action_layer = nn.Linear(300, self.num_actions)

    def compute(self, inputs, role):
        x = F.relu(self.linear_layer_1(inputs['states']))
        x = F.relu(self.linear_layer_2(x))
        return 2 * torch.tanh(self.action_layer(x)), {}     # Pendulum-v1 action_space is -2 to 2
    


# Load and wrap the Gym environment
env = gym.make('Pendulum-v1', render_mode='human')
env = wrap_env(env)

device = env.device



# Instantiate the agent's policy
models_ddpg = {}
models_ddpg['policy'] = DeterministicActor(env.observation_space, env.action_space, device)



# Configure and instantiate the agent
cfg_ddpg = DDPG_DEFAULT_CONFIG.copy()
cfg_ddpg['random_timesteps'] = 0
# logging to Tensorboard each 300 timesteps and ignore checkpoints
cfg_ddpg['experiment']['directory'] = 'Pendulum_DDPG/runs'
cfg_ddpg['experiment']['experiment_name'] = 'eval'
cfg_ddpg['experiment']['write_interval'] = 300
cfg_ddpg['experiment']['checkpoint_interval'] = 0

agent_ddpg = DDPG(
    models=models_ddpg,
    memory=None,
    cfg=cfg_ddpg,
    observation_space=env.observation_space,
    action_space=env.action_space,
    device=device
)



# Load checkpoint
agent_ddpg.load('./Pendulum_DDPG/runs/train/checkpoints/best_agent.pt')



n_games = 1

for i in range(n_games):
    done = False
    score = 0
    state, info = env.reset()
    while not done:
        action, _, _ = agent_ddpg.policy.act({'states': state})
        action = action.detach()
        state_, reward, done, truncated, info = env.step(action)
        score += reward
        state = state_
        time.sleep(0.01)
        env.render()
    env.close()

