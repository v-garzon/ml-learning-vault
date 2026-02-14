from __TradingEnv.Env import Strategy
# from gym.spaces import Box, Discrete
from gymnasium.spaces import Box, Discrete
import numpy as np
import pandas as pd


# STRATEGY 
# raw OHLC
class BuyAndHold_(Strategy):
    description = """
    rules:
    state:
        raw [open, high, low, close]
    reward:
        linear_combination(
            -instant log_return*0.2
            -hourly log_return*0.4
            -daily log_return*0.4
        )
    """
    def precompute_state(self, data):
        self.init_equity = self._broker._init_cash

        minimum = data.Low.min()
        maximum = data.High.max()
        shape = (4,)

        self.action_space = Discrete(2)
        self.observation_space = Box(
            low=minimum,
            high=maximum,
            shape=shape
        )
        self.start = 1

    def reset(self):
        # REWARD
            # instant reward
        self.prev_eq = self.equity
            # hour reward
        self.prev_hour_eq = self.equity
        self.prev_hour = self.data.index[-1].hour
            # day reward
        self.prev_day_eq = self.equity
        self.prev_day = self.data.index[-1].day

    def get_state(self, pre_state):
        op = self.data.Open[-1]
        hi = self.data.High[-1]
        lo = self.data.Low[-1]
        cl = self.data.Close[-1]

        return np.array([op, hi, lo, cl])
    
    def step(self, action):
        if len(self.trades) > 1:
            raise Exception('More than 1 trades opened!')

        if action == 1 and len(self.trades) == 0:
            self.buy(size=0.5)
        elif action == 0 and len(self.trades) == 1:
            self.trades[-1].close()
    
    def get_reward(self):
        reward = 0
        # instant reward
        reward += np.log(self.equity/self.prev_eq) *0.2
        # hour reward
        if self.data.index[-1].hour != self.prev_hour:
            reward += np.log(self.equity/self.prev_hour_eq) *0.4
        # day reward
        if self.data.index[-1].day != self.prev_day:
            reward += np.log(self.equity/self.prev_day_eq) *0.4

        # update previous values
        self.prev_eq, self.prev_hour_eq, self.prev_day_eq = [self.equity for _ in range(3)]
        self.prev_hour, self.prev_day = self.data.index[-1].hour, self.data.index[-1].day

        # to keep reward range always the same despite changing margin
        # https://quant.stackexchange.com/questions/47537/convert-arithmetic-returns-to-log-returns
        arithmetic_reward = np.exp(reward) - 1
        arithmetic_reward /= self._broker._leverage
        log_reward = np.log(arithmetic_reward + 1)

        return log_reward
    
    def get_done(self):
        if self.equity < self.init_equity*0.05:
            return True
        else:
            return False
        
    def get_info(self):
        return {
            'equity [$]': round(self.equity),
            'return [%]': round((self.equity - self.init_equity) / self.init_equity * 100, 2),
            'N Trades': len(self.closed_trades),
            'GmtTime_init': self.data.index[0],
            'GmtTime': self.data.index[-1],
        }
    
    def get_truncated(self):
        return 
