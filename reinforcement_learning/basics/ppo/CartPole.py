import gymnasium as gym

import torch
import torch.nn as nn
import torch.nn.functional as F

# import the skrl components to build the RL system
from skrl.agents.torch.ppo import PPO, PPO_DEFAULT_CONFIG
from skrl.envs.wrappers.torch import wrap_env
from skrl.memories.torch import RandomMemory
from skrl.models.torch import DeterministicMixin, GaussianMixin, Model, CategoricalMixin
from skrl.resources.preprocessors.torch import RunningStandardScaler
from skrl.resources.schedulers.torch import KLAdaptiveRL
from skrl.trainers.torch.sequential import SequentialTrainer, SEQUENTIAL_TRAINER_DEFAULT_CONFIG
from skrl.utils import set_seed



# seed for reproducibility
set_seed(42)


# load and wrap the gymnasium environment.
env = gym.make("CartPole-v1")
env = wrap_env(env)

# memory
memory = RandomMemory(100, num_envs=env.num_envs, device=env.device, replacement=False)

# define models (stochastic and deterministic models) using mixins
class Policy(CategoricalMixin, Model):
    def __init__(self, observation_space, action_space, device, unnormalized_log_probs) -> None:
        Model.__init__(self, observation_space, action_space, device)
        CategoricalMixin.__init__(self, unnormalized_log_probs)

        self.net = nn.Sequential(nn.Linear(self.num_observations, 64),
                                 nn.ReLU(),
                                 nn.Linear(64, 64),
                                 nn.ReLU(),
                                 nn.Linear(64, self.num_actions))
        
    def compute(self, inputs, role):
        # return self.net(inputs["states"]), {}
        return F.softmax(self.net(inputs["states"])), {}

    
class Value(DeterministicMixin, Model):
    def __init__(self, observation_space, action_space, device, clip_actions=False):
        Model.__init__(self, observation_space, action_space, device)
        DeterministicMixin.__init__(self, clip_actions)

        self.net = nn.Sequential(nn.Linear(self.num_observations, 64),
                                 nn.ReLU(),
                                 nn.Linear(64, 64),
                                 nn.ReLU(),
                                 nn.Linear(64, 1))

    def compute(self, inputs, role):
        return self.net(inputs["states"]), {}

policy = Policy(observation_space=env.observation_space,
                action_space=env.action_space,
                device=env.device,
                unnormalized_log_probs=False)
value = Value(observation_space=env.observation_space,
              action_space=env.action_space,
              device=env.device)

models = {"policy": policy, "value": value}

# define the PPO agent
config = PPO_DEFAULT_CONFIG.copy()
config['learning_starts'] = 100

agent = PPO(models=models,
            memory=memory,
            observation_space=env.observation_space,
            action_space=env.action_space,
            device=env.device,
            cfg=config)

# define the trainer
trainer_config = SEQUENTIAL_TRAINER_DEFAULT_CONFIG.copy()
trainer_config['timesteps'] = 100_000

trainer = SequentialTrainer(env=env,
                            agents=agent,
                            cfg=trainer_config)

# train the agent
trainer.train()
        