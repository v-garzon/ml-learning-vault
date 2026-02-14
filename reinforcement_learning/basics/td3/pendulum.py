import gymnasium as gym

import torch
import torch.nn as nn
import torch.nn.functional as F

# import the skrl components to build the RL system
from skrl.agents.torch.td3 import TD3, TD3_DEFAULT_CONFIG
from skrl.envs.wrappers.torch import wrap_env
from skrl.memories.torch import RandomMemory
from skrl.models.torch import DeterministicMixin, Model
from skrl.resources.noises.torch import GaussianNoise
from skrl.trainers.torch import SequentialTrainer
from skrl.utils import set_seed

from copy import deepcopy


# seed for reproducibility
set_seed(42)  


# define models (deterministic models) using mixin
class Actor(DeterministicMixin, Model):
    def __init__(self, observation_space, action_space, device, clip_actions=False):
        Model.__init__(self, observation_space, action_space, device)
        DeterministicMixin.__init__(self, clip_actions)

        self.linear_layer_1 = nn.Linear(self.num_observations, 400)
        self.linear_layer_2 = nn.Linear(400, 300)
        self.action_layer = nn.Linear(300, self.num_actions)

    def compute(self, inputs, role):
        x = F.relu(self.linear_layer_1(inputs["states"]))
        x = F.relu(self.linear_layer_2(x))
        # Pendulum-v1 action_space is -2 to 2
        return 2 * torch.tanh(self.action_layer(x)), {}

class Critic(DeterministicMixin, Model):
    def __init__(self, observation_space, action_space, device, clip_actions=False):
        Model.__init__(self, observation_space, action_space, device)
        DeterministicMixin.__init__(self, clip_actions)

        self.linear_layer_1 = nn.Linear(self.num_observations + self.num_actions, 400)
        self.linear_layer_2 = nn.Linear(400, 300)
        self.linear_layer_3 = nn.Linear(300, 1)

    def compute(self, inputs, role):
        x = F.relu(self.linear_layer_1(torch.cat([inputs["states"], inputs["taken_actions"]], dim=1)))
        x = F.relu(self.linear_layer_2(x))
        return self.linear_layer_3(x), {}

setattr(Actor, 'copy', lambda self: deepcopy(self))
setattr(Critic, 'copy', lambda self: deepcopy(self))

# load and wrap the gymnasium environment
env = gym.make("Pendulum-v1")
env = wrap_env(env)
device = env.device

# instantiate a memory as experience replay
memory = RandomMemory(
    memory_size=20000,
    num_envs=env.num_envs,
    device=device,
    replacement=False
)


# instantiate the models
actor = Actor(
    observation_space=env.observation_space,
    action_space=env.action_space,
    device=device)
critic = Critic(
    observation_space=env.observation_space,
    action_space=env.action_space,
    device=device)

models = {
    "policy": actor.copy(),
    "target_policy": actor.copy(),
    "critic_1": critic.copy(),
    "critic_2": critic.copy(),
    "target_critic_1": critic.copy(),
    "target_critic_2": critic.copy()
}

for model in models.values():
    model.init_parameters(method_name='normal_', mean=0.0, std=0.1)


# configure and instantiate the agent
config = TD3_DEFAULT_CONFIG.copy()
config['exploration']['noise'] = GaussianNoise(0, 0.1, device=device)
config['smooth_regularization_noise'] = GaussianNoise(0, 0.2, device=device)
config['smooth_regularization_clip'] = 0.5
config['discount_factor'] = 0.98
config['batch_size'] = 100
config['random_timesteps'] = 1000
config['learning_starts'] = 1000
# logging to TensorBoard and write checkpoints (in timesteps)
config['experiment'] = {
    'write_interval': 75,
    'checkpoint_interval': 750,
    'directory': 'runs/torch/Pendulum'
}

agent = TD3(
    models=models,
    memory=memory,
    cfg=config,
    observation_space=env.observation_space,
    action_space=env.action_space,
    device=device
)


# configure and instantiate the RL trainer
config_trainer = {
    'timesteps': 15000,
    'headless': True
}
trainer = SequentialTrainer(
    cfg=config_trainer,
    env=env,
    agents=[agent]
)

# start training
trainer.train()

