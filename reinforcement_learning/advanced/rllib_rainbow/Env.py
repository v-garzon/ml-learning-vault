import os, sys
from copy import copy, deepcopy
from typing import Type, Optional, NamedTuple, Any, SupportsFloat
from datetime import datetime
from collections import namedtuple

import numpy as np
import pandas as pd
import gymnasium as gym


from __TradingEnv.Env import TradingEnv, Strategy


def get_environment(
        market: Type[str], # 'EURUSD'
        timeframe: Type[str], # 'M5'
        train_eval: Type[float], # 0.8
        date_from: Type[datetime | int], # 200_000
        strat: Type[str], # BuyAndHold
        clean_data: Optional[bool] = False, # False
        spread: Optional[float] = 0.0, # 2
        commission_per_lot: Optional[float] = 0.0, # 0.0
        deviation_by_time: Optional[float] = 0.0, # 0
        cash: Optional[float] = 10_000, # 200
        margin: Optional[float] = 1, # 1/30
        trade_on_close: Optional[bool] = False, # False
        hedging: Optional[bool] = False, # False
        exclusive_orders: Optional[bool] = False, # True
        training: Optional[bool] = True,
        ) -> TradingEnv:
    # print(market, timeframe,train_eval, date_from,strat, spread, cash, margin, exclusive_orders)
    market = market.upper()
    timeframe = timeframe.upper()
    assert train_eval <= 1 and train_eval > 0
    assert isinstance(date_from, datetime) or isinstance(date_from, int)


    # DATA
    def get_data(timeframe: Type[str], 
                market: Type[str], 
                train_eval: Type[float],
                date_from: Optional[datetime|int],
                clean_data: Optional[bool] = False
                ) -> NamedTuple('Data', train=pd.DataFrame, eval=pd.DataFrame):

        data = pd.read_parquet(f'/home/vgarzoon/Documents/RL_Trading/RAY-RLLIB/DQN-RAINBOW/_MARKET/{market}/{market}_{timeframe}.parquet')
        
        if isinstance(date_from, datetime):
            data = data[data.index >= date_from]
        elif isinstance(date_from, int):
            data = data[-int(date_from):]
        
        if clean_data:
            data = data[data.High > data.Low]

        cut = round(len(data)*train_eval)
        data_train = data[:cut]
        data_eval = data[cut:]
        
        res = namedtuple('Data', ['train', 'eval'])
        res.train = data_train
        res.eval = data_eval
        
        return res
    

    # STRATEGY
    def get_strategy(strat: str):
        path = '/home/vgarzoon/Documents/RL_Trading/RAY-RLLIB/DQN-RAINBOW/_strategies.py'
        with open(path) as f:
            code = compile(f.read(), path, 'exec')
            # execute the contents of the file in a separate namespace
            namespace = {}
            exec(code, namespace)
        
        available = {}
        for name in namespace:
            if name.endswith('_') and not name.endswith('__'):
                name_ = name[:-1]
                available = available | {name_: namespace[name].description}
                if name_ == strat:
                    return namespace[name]
        for name, description in available.items():
            print(f'{name}: ', description)
        raise ValueError(f'{strat} does not match any of available strats : {[name for name in available.keys()]}, see above to see in more detail')

    # COMMISSION
    def get_commission(spread: Optional[int] = 0,
                    commission_per_lot: Optional[int] = 0,
                    deviation_by_time: Optional[int] = 0
                    ) -> dict:
        return dict(
            commission=commission_per_lot,
            spread=spread*0.0001,
            dev_by_time=deviation_by_time*0.0001
        )


    # PAIR INFO
    def get_pair_info(market: Type[str]) -> dict:
        if market == 'EURUSD':
            return dict(
                price_per_lot=100000,
                max_lots=100,
                min_lots=0.01
            )

    data = get_data(timeframe, market, train_eval, date_from, clean_data)

    return TradingEnv(
        data=(data.train if training else data.eval),
        strategy=get_strategy(strat),
        cash=cash,
        commission=get_commission(spread, commission_per_lot, deviation_by_time),
        pair_info=get_pair_info(market),
        margin=margin,
        trade_on_close=trade_on_close,
        hedging=hedging,
        exclusive_orders=exclusive_orders
    )



# OTHER OPTION
class MyEnv(gym.Env):
    def __init__(self, config) -> None:
        print(config)
        self.training = config['training']
        self.env = get_environment(**config)
        self.observation_space = self.env.observation_space
        self.action_space = self.env.action_space
        self.reset()

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any]]:
        return self.env.reset(seed, options)
    
    def step(self, action: Any) -> tuple[Any, SupportsFloat, bool, bool, dict[str, Any]]:
        return self.env.step(action)
