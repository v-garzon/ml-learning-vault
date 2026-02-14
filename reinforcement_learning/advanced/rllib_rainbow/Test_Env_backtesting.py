import pandas as pd

from backtesting import Backtest
from backtesting import Strategy as backtestingStrategy
import pandas_ta as ta
from gym.spaces import Box, Discrete


from __TradingEnv.Env import TradingEnv
from __TradingEnv.Env import Strategy as EnvStrategy

"""
ENV MATCHES PERFECTLY TO BACKTESTING RESULTS
"""

data = pd.read_parquet('./_MARKET/EURUSD/EURUSD_M5.parquet')
data = data[-100_000:]

class EnvStrat(EnvStrategy):
    def precompute_state(self, data):
        rsi = ta.rsi(data.Close, 14)
        self.action_space = Discrete(3)
        self.observation_space = Box(low=rsi.min(), high=rsi.max(), shape=(1,))
        self.start = 1
        return rsi.values
    
    def reset(self):
       pass

    def step(self, action):
        # close trade 
        if len(self.trades) == 1:
            trade = self.trades[-1]
            if trade.is_long and action != 1:
                trade.close()
            elif trade.is_short and action !=2:
                trade.close()

        # open trade 
        elif len(self.trades) == 0:
            if action == 1:
                self.buy(size=0.5)
            elif action == 2:
                self.sell(size=0.5)
        
        else:
            raise Exception('more than 1 trade open')


    def get_state(self, pre_state):
        return pre_state
    
    def get_reward(self):
        return 1
    
    def get_done(self):
        pass

    def get_info(self):
        return {}

    def get_truncated(self):
        pass


class backtestingStrat(backtestingStrategy):
    def init(self):
        pass

    def next(self):
        rsi = self.data.RSI[-1]

        # close trade
        if len(self.trades) == 1:
            trade = self.trades[-1]
            if trade.is_long and rsi < 70:
                trade.close()
            elif trade.is_short and rsi > 30:
                trade.close()
        
        # open trade
        elif len(self.trades) == 0:
            if rsi > 70:
                self.buy(size=0.5)
            elif rsi < 30:
                self.sell(size=0.5)

        else:
            raise Exception('more than 1 trade open')
        
# backtesting run
data_backtesting = data.copy()
data_backtesting['RSI'] = ta.rsi(data_backtesting.Close, 14)

bt = Backtest(data_backtesting, backtestingStrat)
stats = bt.run()
print(stats)
# bt.plot(resample=False)


# Env run
from _strategies import BuyAndHold_ as BuyAndHold
import random
# env = TradingEnv(data.copy(), EnvStrat)
env = TradingEnv(data.copy(), BuyAndHold)


done = False
obs, info = env.reset()
while not done:
    # if obs > 70:
    #     action = 1
    # elif obs < 30:
    #     action = 2
    # else:
    #     action = 0
    action = random.choice([0, 1])
    print(env.step_cntr+1, '/', env.end)
    obs_, reward, done, truncated, info = env.step(action)
    obs = obs_

print(info['results'])
env.render(resample=False)