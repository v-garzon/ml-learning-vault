from copy import deepcopy
import pandas as pd
import os 

import gymnasium as gym

import torch 
import torch.nn as nn
import torch.nn.functional as F

from torchinfo import summary

# import the skrl components to build the RL system
from skrl.agents.torch.td3 import TD3, TD3_DEFAULT_CONFIG
from skrl.envs.wrappers.torch import wrap_env
from skrl.memories.torch import RandomMemory
from skrl.models.torch import DeterministicMixin, Model
from skrl.resources.noises.torch import GaussianNoise
from skrl.resources.schedulers.torch import KLAdaptiveLR
from skrl.trainers.torch import SequentialTrainer
from skrl.utils import set_seed

HARDCORE = False

LAYERS = [400, 300]
ACTIVATION = nn.LeakyReLU

MEMORY_SIZE = 20_000
BATCH_SIZE = 100
LR = 1e-4
EXPLORATION_TIME = 1

TRAINER_STEPS = 1000_000

# seed for reproducibility
set_seed(42)


# define models (deterministic models) using mixin
class Actor(DeterministicMixin, Model):
    def __init__(self, observation_space, action_space, device, clip_actions=False):
        Model.__init__(self, observation_space, action_space, device)
        DeterministicMixin.__init__(self, clip_actions)

        layers_list = []
        for i, layer in enumerate(LAYERS[:]):
            if i == 0:
                layers_list.append(
                    nn.Linear(self.num_observations, layer)
                )
            else:
                layers_list.append(
                    nn.Linear(LAYERS[i-1], layer)
                )
            
            layers_list.append(ACTIVATION())

        layers_list.append(nn.Linear(LAYERS[-1], self.num_actions))
            
        self.net = nn.Sequential(*layers_list)

    def compute(self, inputs, role):
        return 1 * torch.tanh(self.net(inputs['states'])), {}
    
class Critic(DeterministicMixin, Model):
    def __init__(self, observation_space, action_space, device, clip_actions=False):
        Model.__init__(self, observation_space, action_space, device)
        DeterministicMixin.__init__(self, clip_actions)

        layers_list = []
        for i, layer in enumerate(LAYERS[:]):
            if i == 0:
                layers_list.append(
                    nn.Linear(self.num_observations + self.num_actions, layer)
                )
            else:
                layers_list.append(
                    nn.Linear(LAYERS[i-1], layer)
                )
            
            layers_list.append(ACTIVATION())

        layers_list.append(nn.Linear(LAYERS[-1], 1))
            
        self.net = nn.Sequential(*layers_list)
        print(self.net)

    def compute(self, inputs, role):
        return self.net(torch.cat([inputs["states"], inputs["taken_actions"]], dim=1)), {}
    
setattr(Actor, 'copy', lambda self: deepcopy(self))
setattr(Critic, 'copy', lambda self: deepcopy(self))

# load and wrap the gymnasium environment
env = gym.make("BipedalWalker-v3", hardcore=HARDCORE)
env = wrap_env(env)
device = env.device


# instantiate a memory as experience replay
memory = RandomMemory(
    memory_size=MEMORY_SIZE,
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
print(actor)
print(critic)
summary(actor, 
        input_data=({'states': torch.rand((1, 24))},))
summary(critic, 
        input_data=({'states': torch.rand((1, 24)), 'taken_actions': torch.rand((1, 4))},))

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
agent_config = {
    "gradient_steps": 1,            # gradient steps
    "batch_size": BATCH_SIZE,               # training batch size

    "discount_factor": 0.99,        # discount factor (gamma)
    "polyak": 0.005,                # soft update hyperparameter (tau)

    "actor_learning_rate": LR,    # actor learning rate
    "critic_learning_rate": LR,   # critic learning rate
    "learning_rate_scheduler": None,        # learning rate scheduler class (see torch.optim.lr_scheduler)
    "learning_rate_scheduler_kwargs": {},   # learning rate scheduler's kwargs (e.g. {"step_size": 1e-3})

    "state_preprocessor": None,             # state preprocessor class (see skrl.resources.preprocessors)
    "state_preprocessor_kwargs": {},        # state preprocessor's kwargs (e.g. {"size": env.observation_space})

    "random_timesteps": 1000,          # random exploration steps
    "learning_starts": 1000,           # learning starts after this many steps

    "grad_norm_clip": 0,            # clipping coefficient for the norm of the gradients

    "exploration": {
        "noise": GaussianNoise(0, 0.1, device=device),              # exploration noise
        "initial_scale": 1.0,       # initial scale for the noise
        "final_scale": 1e-3,        # final scale for the noise
        "timesteps": TRAINER_STEPS * EXPLORATION_TIME,          # timesteps for the noise decay
    },

    "policy_delay": 2,                      # policy delay update with respect to critic update
    "smooth_regularization_noise": GaussianNoise(0, 0.2, device=device),    # smooth noise for regularization
    "smooth_regularization_clip": 0.5,      # clip for smooth regularization

    "rewards_shaper": None,         # rewards shaping function: Callable(reward, timestep, timesteps) -> reward

    "experiment": {
        "directory": "/media/vgarzoon/HD2/Machine_Learning/TD3-Tutorial/runs/torch/BipedalWalker-v3" + ('_Hardcore' if HARDCORE else ''),            # experiment's parent directory
        "experiment_name": "",      # experiment name
        "write_interval": 100,      # TensorBoard writing interval (timesteps)

        "checkpoint_interval": 1000,        # interval for checkpoints (timesteps)
        "store_separately": False,          # whether to store checkpoints separately

        "wandb": False,             # whether to use Weights & Biases
        "wandb_kwargs": {}          # wandb kwargs (see https://docs.wandb.ai/ref/python/init)
    }
}

agent = TD3(
    models=models,
    memory=memory,
    cfg=agent_config,
    observation_space=env.observation_space,
    action_space=env.action_space,
    device=device
)


# configure and instantiate the RL trainer
trainer_config = {
    "timesteps": TRAINER_STEPS,
    "headless": True
}

trainer = SequentialTrainer(
    cfg=trainer_config,
    env=env,
    agents=[agent]
)

if not os.path.exists(os.path.join(agent.cfg["experiment"]["directory"], 'history.csv')):
    history = pd.DataFrame(columns=agent_config.keys())
else:
    history = pd.read_csv(os.path.join(agent.cfg["experiment"]["directory"], 'history.csv'))

history = pd.concat([history, pd.DataFrame(agent_config)], axis=0, ignore_index=True)
history.to_csv(os.path.join(agent.cfg["experiment"]["directory"], 'history.csv'))
# start training
trainer.train()