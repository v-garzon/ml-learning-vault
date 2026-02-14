import time
import random
from IPython import display

from Env import TradingEnv, Strategy

import pandas as pd
import numpy as np
import pandas_ta as ta
import torch

from gymnasium.spaces import Discrete, Box




data = pd.read_parquet('/home/vgarzoon/Documents/RL_Trading/SKRL/_MARKET/EURUSD/EURUSD_M1.parquet')
data = data[-1_000_000:]

class strat(Strategy):
    
    def precompute_state(self, data):

        self.prev_closed_count = 0
        self.steps_done = 0

        low = self.data.Low.min()
        high = self.data.High.max()

        obserbation_shape = (6,)

        self.start = 1

        self.action_space = Discrete(2)
        self.observation_space = Box(
            low=np.full(obserbation_shape, low),
            high=np.full(obserbation_shape, high),
            shape=obserbation_shape,
            dtype=np.float32
        )

        n = np.arange(len(data))
        return n.reshape((-1, 1))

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


        # if len(self.trades) == 0:
        #     if self.data.RSI[-1] > 70:
        #         self.buy(size=0.5)
        #     if self.data.RSI[-1] < 30:
        #         self.sell(size=0.5)

        # if len(self.trades) > 0:
        #     if self.data.RSI[-1] > 70:
        #         self.trades[-1].close()
        #     if self.data.RSI[-1] < 30:
        #         self.trades[-1].close()
                
            

    def get_state(self, pre_state):
        # idx = self.data.index[-1]
        n = len(self.data.df) - 1
        op = self.data.Open[-1]
        hi = self.data.High[-1]
        lo = self.data.Low[-1]
        cl = self.data.Close[-1]
        return np.concatenate([pre_state, np.array([n, op, hi, lo, cl])])

    def get_reward(self):
        reward = 0
        if len(self.closed_trades) > self.prev_closed_count:
            reward = self.closed_trades[-1].pl_pct
            self.prev_closed_count = len(self.closed_trades)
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
    strategy=strat,
    margin=1/10,
    commission={
        'spread': 0.0000,
        'commission': 0,
    },
    pair_info={
        'price_per_lot': 100_000,
        'max_lots': 100.,
        'min_lots': .01
    }
)


episodes = 1

for ep in range(episodes):
    done = False
    score = 0
    before = time.time()
    obs, info = env.reset()
    while not done:
        action = random.randint(0, 2)
        action = torch.tensor([action], dtype=torch.int32)
        print('Index from prestate:', int(obs[0]))
        print('Index from self.data: ', int(obs[1]))
        print('Open: ', obs[2])
        print('High: ', obs[3])
        print('low: ', obs[4])
        print('Close: ', obs[5])
        
        # action must be a tensor
        obs_, reward, done, trunc, info = env.step(action)
        break
        obs = obs_
        score += reward
    after = time.time()
    env.render()
    print(info)
    print(score)
    print(after - before)



# TODO BIEN TODO CORRECTO
# FALTA PASAR env_checker(update: solo disponible en stable baselines)



# FALTA STREAMING PLOT PARA RENDER
