import sys
import warnings
import random
from copy import copy
from functools import partial
from math import copysign
from numbers import Number
from typing import List, Optional, Tuple, Type, Union, Dict
from collections import namedtuple
import uuid
from abc import ABCMeta, abstractmethod

import numpy as np
import pandas as pd
# import gym
import gymnasium as gym

from ._stats import compute_stats
from ._utils import _Data, try_, _as_str
from ._trade import Position, Order, Trade, _Broker, _OutOfMoneyError
from ._plotting import plot


__pdoc__ = {
    'TradingEnv.__init__': False,
    'Strategy.__init__': False,
}





class Strategy(metaclass=ABCMeta):
    """
    A trading strategy base class. Extend this class and
    override methods
    `backtesting.backtesting.Strategy.init` and
    `backtesting.backtesting.Strategy.next` to define
    your own strategy.
    """
    def __init__(self, broker, data, params):
        self._indicators = []
        self._broker: _Broker = broker
        self._data: _Data = data
        self._params = self._check_params(params)

    def __repr__(self):
        return '<Strategy ' + str(self) + '>'

    def __str__(self):
        params = ','.join(f'{i[0]}={i[1]}' for i in zip(self._params.keys(),
                                                        map(_as_str, self._params.values())))
        if params:
            params = '(' + params + ')'
        return f'{self.__class__.__name__}{params}'

    def _check_params(self, params):
        for k, v in params.items():
            if not hasattr(self, k):
                raise AttributeError(
                    f"Strategy '{self.__class__.__name__}' is missing parameter '{k}'."
                    "Strategy class should define parameters as class variables before they "
                    "can be optimized or run with.")
            setattr(self, k, v)
        return params

    # @abstractmethod
    # def init(self):
    #     """
    #     Init here all variables that you want.
    #     Here you must declare:
    #         self.obserbation_space = Box()
    #         self.action_space = Discrete()

    #     Override this method.
    #     """

    @abstractmethod
    def precompute_state(self, data):
        """
        Precompute state to save computing time.
        Return it as np.ndarray of shape: (len(data), *)

        Arguments:
            data 
        Must return:
            pre_state

        Override this method.
        """

    @abstractmethod
    def reset(self):
        """
        Code to run every time env.reset() is triggered.

        Override this method.
        """
    
    @abstractmethod
    def get_state(self, pre_state):
        """
        Compute state here if you want to add something to 
        precomputed state

        Arguments:
            pre_state(at index current_step) 
        Must return:
            state

        Override this method.
        """
        
    @abstractmethod
    def step(self, action):
        """
        Logic to follow when action is recieved.

        Arguments:
            action

        Override this method
        """

    @abstractmethod
    def get_reward(self):
        """
        Compute the reward here.

        Must return: 
            reward

        Override this method
        """

    @abstractmethod
    def get_info(self):
        """
        Compute info to return here.

        Must return: 
            info(dict)

        Override this method
        """

    @abstractmethod
    def get_done(self):
        """
        Compute if game terminated here.

        Must return: 
            done(bool)

        Override this method
        """

    @abstractmethod
    def get_truncated(self):
        """
        Compute if game truncated here.

        Must return: 
            truncated(bool)

        Override this method
        """
    


    class __FULL_EQUITY(float):  # noqa: N801
        def __repr__(self): return '.9999'
    _FULL_EQUITY = __FULL_EQUITY(1 - sys.float_info.epsilon)

    def buy(self, *,
            size: float = _FULL_EQUITY,
            limit: Optional[float] = None,
            stop: Optional[float] = None,
            sl: Optional[float] = None,
            tp: Optional[float] = None,
            tag: object = None):
        """
        Place a new long order. For explanation of parameters, see `Order` and its properties.

        See `Position.close()` and `Trade.close()` for closing existing positions.

        See also `Strategy.sell()`.
        """
        assert 0 < size < 1 or round(size) == size, \
            "size must be a positive fraction of equity, or a positive whole number of units"
        return self._broker.new_order(size, limit, stop, sl, tp, tag)

    def sell(self, *,
             size: float = _FULL_EQUITY,
             limit: Optional[float] = None,
             stop: Optional[float] = None,
             sl: Optional[float] = None,
             tp: Optional[float] = None,
             tag: object = None):
        """
        Place a new short order. For explanation of parameters, see `Order` and its properties.

        See also `Strategy.buy()`.

        .. note::
            If you merely want to close an existing long position,
            use `Position.close()` or `Trade.close()`.
        """
        assert 0 < size < 1 or round(size) == size, \
            "size must be a positive fraction of equity, or a positive whole number of units"
        return self._broker.new_order(-size, limit, stop, sl, tp, tag)

    @property
    def equity(self) -> float:
        """Current account equity (cash plus assets)."""
        return self._broker.equity

    @property
    def data(self) -> _Data:
        """
        Price data, roughly as passed into
        `backtesting.backtesting.Backtest.__init__`,
        but with two significant exceptions:

        * `data` is _not_ a DataFrame, but a custom structure
          that serves customized numpy arrays for reasons of performance
          and convenience. Besides OHLCV columns, `.index` and length,
          it offers `.pip` property, the smallest price unit of change.
        * Within `backtesting.backtesting.Strategy.init`, `data` arrays
          are available in full length, as passed into
          `backtesting.backtesting.Backtest.__init__`
          (for precomputing indicators and such). However, within
          `backtesting.backtesting.Strategy.next`, `data` arrays are
          only as long as the current iteration, simulating gradual
          price point revelation. In each call of
          `backtesting.backtesting.Strategy.next` (iteratively called by
          `backtesting.backtesting.Backtest` internally),
          the last array value (e.g. `data.Close[-1]`)
          is always the _most recent_ value.
        * If you need data arrays (e.g. `data.Close`) to be indexed
          **Pandas series**, you can call their `.s` accessor
          (e.g. `data.Close.s`). If you need the whole of data
          as a **DataFrame**, use `.df` accessor (i.e. `data.df`).
        """
        return self._data

    @property
    def position(self) -> 'Position':
        """Instance of `backtesting.backtesting.Position`."""
        return self._broker.position

    @property
    def orders(self) -> 'Tuple[Order, ...]':
        """List of orders (see `Order`) waiting for execution."""
        return tuple(self._broker.orders)

    @property
    def trades(self) -> 'Tuple[Trade, ...]':
        """List of active trades (see `Trade`)."""
        return tuple(self._broker.trades)

    @property
    def closed_trades(self) -> 'Tuple[Trade, ...]':
        """List of settled trades (see `Trade`)."""
        return tuple(self._broker.closed_trades)







class TradingEnv(gym.Env):
    metadata = {
        'render_modes': ['human', 'rgb_array'], 
        'render_fps': 4}
    
    def __init__(self, 
                 data: pd.DataFrame,
                 strategy: Type[Strategy],
                 *,
                 cash: float = 10_000,
                 commission: dict = {
                    'commission': .0,
                    'spread': .0,
                    'dev_by_time': .0
                 },
                 pair_info: dict = {
                    'price_per_lot': 100_000,
                    'max_lots': 100.,
                    'min_lots': .01  
                 },
                 margin: float = 1.,
                 trade_on_close=False,
                 hedging=False,
                 exclusive_orders=False,
                 **kwargs
                 ):
        
        if not isinstance(data, pd.DataFrame):
            raise TypeError("`data` must be a pandas.DataFrame with columns")
        if not isinstance(commission, dict):
            raise TypeError('`commission` must be a dict and can contain:  '
                            ,'`spread`, `commission` and `cev_by_time`')
        
        data = data.copy(deep=False)
        data = self._check_data(data, cash)
            
        self._data: pd.DataFrame = data
        self._broker = partial(
            _Broker, cash=cash, commission=commission, pair_info=pair_info, margin=margin,
            trade_on_close=trade_on_close, hedging=hedging,
            exclusive_orders=exclusive_orders, index=data.index
        )
        self._strategy = strategy
        self._results: Optional[pd.Series] = None



        # entering run method
        self.data: _Data = _Data(self._data.copy(deep=False))
        self.broker: _Broker = self._broker(data=self.data)
        self.strategy: Strategy = self._strategy(self.broker, self.data, kwargs)


        # precompute state
        self.pre_state = self.strategy.precompute_state(self._data.copy(deep=False))
        if not isinstance(self.pre_state, np.ndarray):
            self.pre_state = np.full(len(data), np.nan)
            warnings.warn('pre_state is set to a numpy array of len(data) filled with np.nan', 
                          stacklevel=2)

        # declare action_space and observation_space
        self.action_space = self.strategy.action_space
        self.observation_space = self.strategy.observation_space
            
        # counter, start, end
        self.start = (self.strategy.start or 1)
        self.end = len(self._data)
        self.step_cntr = self.start

        # specifications
        self.spec = namedtuple('spec', ['max_episode_steps', 'id'])
        self.spec.max_episode_steps = self.end - self.start
        self.spec.id = 122#uuid.uuid4()

        # record
        self.rec_actions = []
        self.rec_rewards = []
        self.rec_dones = []
        self.rec_states = []
        self.rec_truncs = []
        self.rec_infos = []

        self.reset()

    
    def reset(self, seed=None, options=None):
        self.rec_actions = []
        self.rec_rewards = []
        self.rec_dones = []
        self.rec_truncs = []

        self.step_cntr = self.start
        self.data._set_length(self.step_cntr)
        self.broker.reset()
        self.strategy.reset()

        state = self.strategy.get_state(self.pre_state[self.step_cntr-1])
        info = self.strategy.get_info()

        self.rec_states = [state]
        self.rec_infos = [info]

        return state, info
    

    def step(self, action):
        self.strategy.step(action)
        self.step_cntr += 1
        self.data._set_length(self.step_cntr)
        done = False
        trunc = False

        # Handle orders processing and broker stuff
        try:
            self.broker.next()
        except _OutOfMoneyError:
            done = True

        # compute done
        if self.step_cntr == self.end:
            done = True

        done_ = self.strategy.get_done()
        if done_:
            done = done_
                
        # compute truncated
        trunc_ = self.strategy.get_truncated()
        if trunc_:
            trunc = trunc_

        if done:
            # Close any remaining open trades so they produce some stats
            for trade in self.broker.trades:
                trade.close()
            # Re-run broker one last time to handle orders placed in the last strategy
            # iteration. Use the same OHLC values as in the last broker iteration.
            if self.start < len(self._data):
                try_(self.broker.next, exception=_OutOfMoneyError)

            # set data back to full length
            self.data._set_length(len(self._data))

            equity = pd.Series(self.broker._equity).bfill().fillna(self.broker._cash).values
            self._results = compute_stats(
                trades=self.broker.closed_trades,
                equity=equity,
                ohlc_data=self._data,
                risk_free_rate=0.0,
                strategy_instance=self.strategy
            )

        # compute reward
        reward = self.strategy.get_reward()

        # compute state to return
        try:
            pre_state = self.pre_state[self.step_cntr-1]
        except:
            pre_state = np.full_like(self.pre_state[-1], np.nan)
        new_state = self.strategy.get_state(pre_state)

        # compute info to return
        info = self.strategy.get_info()
        info['results'] = self._results
        
        # rec
        self.rec_actions.append(action)
        self.rec_states.append(new_state)
        self.rec_rewards.append(reward)
        self.rec_dones.append(done)
        self.rec_truncs.append(trunc)
        self.rec_infos.append(info)



        return new_state, reward, done, trunc, info



    def _check_data(self, data, cash):
        # Convert index to datetime index
        if (not isinstance(data.index, pd.DatetimeIndex) and
            not isinstance(data.index, pd.RangeIndex) and
            # Numeric index with most large numbers
            (data.index.is_numeric() and
             (data.index > pd.Timestamp('1975').timestamp()).mean() > .8)):
            try:
                data.index = pd.to_datetime(data.index, infer_datetime_format=True)
            except ValueError:
                pass

        if 'Volume' not in data:
            data['Volume'] = np.nan

        if len(data) == 0:
            raise ValueError('OHLC `data` is empty')
        if len(data.columns.intersection({'Open', 'High', 'Low', 'Close', 'Volume'})) != 5:
            raise ValueError("`data` must be a pandas.DataFrame with columns "
                             "'Open', 'High', 'Low', 'Close', and (optionally) 'Volume'")
        if data[['Open', 'High', 'Low', 'Close']].isnull().values.any():
            raise ValueError('Some OHLC values are missing (NaN). '
                             'Please strip those lines with `df.dropna()` or '
                             'fill them in with `df.interpolate()` or whatever.')
        if np.any(data['Close'] > cash):
            warnings.warn('Some prices are larger than initial cash value. Note that fractional '
                          'trading is not supported. If you want to trade Bitcoin, '
                          'increase initial cash, or trade μBTC or satoshis instead (GH-134).',
                          stacklevel=2)
        if not data.index.is_monotonic_increasing:
            warnings.warn('Data index is not sorted in ascending order. Sorting.',
                          stacklevel=2)
            data = data.sort_index()
        if not isinstance(data.index, pd.DatetimeIndex):
            warnings.warn('Data index is not datetime. Assuming simple periods, '
                          'but `pd.DateTimeIndex` is advised.',
                          stacklevel=2)
            
        return data
    

    def render(self, *, results: pd.Series = None, filename=None, plot_width=None,
             plot_equity=True, plot_return=False, plot_pl=True,
             plot_volume=True, plot_drawdown=False, plot_trades=True,
             smooth_equity=False, relative_equity=True,
             superimpose: Union[bool, str] = True,
             resample=True, reverse_indicators=False,
             show_legend=True, open_browser=True):
        """
        Plot the progression of the last backtest run.

        If `results` is provided, it should be a particular result
        `pd.Series` such as returned by
        `backtesting.backtesting.Backtest.run` or
        `backtesting.backtesting.Backtest.optimize`, otherwise the last
        run's results are used.

        `filename` is the path to save the interactive HTML plot to.
        By default, a strategy/parameter-dependent file is created in the
        current working directory.

        `plot_width` is the width of the plot in pixels. If None (default),
        the plot is made to span 100% of browser width. The height is
        currently non-adjustable.

        If `plot_equity` is `True`, the resulting plot will contain
        an equity (initial cash plus assets) graph section. This is the same
        as `plot_return` plus initial 100%.

        If `plot_return` is `True`, the resulting plot will contain
        a cumulative return graph section. This is the same
        as `plot_equity` minus initial 100%.

        If `plot_pl` is `True`, the resulting plot will contain
        a profit/loss (P/L) indicator section.

        If `plot_volume` is `True`, the resulting plot will contain
        a trade volume section.

        If `plot_drawdown` is `True`, the resulting plot will contain
        a separate drawdown graph section.

        If `plot_trades` is `True`, the stretches between trade entries
        and trade exits are marked by hash-marked tractor beams.

        If `smooth_equity` is `True`, the equity graph will be
        interpolated between fixed points at trade closing times,
        unaffected by any interim asset volatility.

        If `relative_equity` is `True`, scale and label equity graph axis
        with return percent, not absolute cash-equivalent values.

        If `superimpose` is `True`, superimpose larger-timeframe candlesticks
        over the original candlestick chart. Default downsampling rule is:
        monthly for daily data, daily for hourly data, hourly for minute data,
        and minute for (sub-)second data.
        `superimpose` can also be a valid [Pandas offset string],
        such as `'5T'` or `'5min'`, in which case this frequency will be
        used to superimpose.
        Note, this only works for data with a datetime index.

        If `resample` is `True`, the OHLC data is resampled in a way that
        makes the upper number of candles for Bokeh to plot limited to 10_000.
        This may, in situations of overabundant data,
        improve plot's interactive performance and avoid browser's
        `Javascript Error: Maximum call stack size exceeded` or similar.
        Equity & dropdown curves and individual trades data is,
        likewise, [reasonably _aggregated_][TRADES_AGG].
        `resample` can also be a [Pandas offset string],
        such as `'5T'` or `'5min'`, in which case this frequency will be
        used to resample, overriding above numeric limitation.
        Note, all this only works for data with a datetime index.

        If `reverse_indicators` is `True`, the indicators below the OHLC chart
        are plotted in reverse order of declaration.

        [Pandas offset string]: \
            https://pandas.pydata.org/pandas-docs/stable/user_guide/timeseries.html#dateoffset-objects

        [TRADES_AGG]: lib.html#backtesting.lib.TRADES_AGG

        If `show_legend` is `True`, the resulting plot graphs will contain
        labeled legends.

        If `open_browser` is `True`, the resulting `filename` will be
        opened in the default web browser.
        """
        if results is None:
            if self._results is None:
                raise RuntimeError('First issue `backtest.run()` to obtain results.')
            results = self._results

        return plot(
            results=results,
            df=self._data,
            indicators=results._strategy._indicators,
            filename=filename,
            plot_width=plot_width,
            plot_equity=plot_equity,
            plot_return=plot_return,
            plot_pl=plot_pl,
            plot_volume=plot_volume,
            plot_drawdown=plot_drawdown,
            plot_trades=plot_trades,
            smooth_equity=smooth_equity,
            relative_equity=relative_equity,
            superimpose=superimpose,
            resample=resample,
            reverse_indicators=reverse_indicators,
            show_legend=show_legend,
            open_browser=open_browser)
    





