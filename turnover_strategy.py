# -*- coding: utf-8 -*-
"""
A股小市值换手率加权轮动策略（聚宽 JoinQuant / Python3）

选股：流通市值 < 45亿、营收 > 3亿、PB > 0.5、股价 2–15元，
      按「换手率 × 技术乘数（量比/MACD/CCI）」排序，持有得分最高的 3 只。
调仓：每周第一个交易日开盘补仓；每日开盘执行 +15% 止盈 / −8% 止损。
基准：中证1000（000852.XSHG）
"""
from jqdata import *
import numpy as np
import pandas as pd
import talib


def initialize(context):
    """参数、费用与调度设置。"""
    set_benchmark('000852.XSHG')          # 中证1000
    set_option('use_real_price', True)
    log.set_level('order', 'error')
    set_order_cost(OrderCost(close_tax=0.001,
                             open_commission=0.0003,
                             close_commission=0.0003,
                             min_commission=5), type='stock')

    g.max_slots = 3          # 最大持仓只数
    g.max_price = 15.0       # 股价上限（元）
    g.cap_limit = 45         # 流通市值上限（亿元）
    g.stop_loss = -0.08      # 止损线
    g.take_profit = 0.15     # 止盈线

    run_daily(ultimate_risk_control, time='open')
    run_weekly(ultimate_rebalance, 1, time='open')   # 每周第一个交易日


def ultimate_risk_control(context):
    """每日开盘检查持仓盈亏，触及止盈/止损线即清仓该标的。"""
    for stock in list(context.portfolio.positions.keys()):
        cost = context.portfolio.positions[stock].avg_cost
        if cost == 0:
            continue
        curr_price = context.portfolio.positions[stock].price
        pnl = (curr_price - cost) / cost

        if pnl >= g.take_profit:
            log.info("止盈 %s %.2f%%" % (stock, pnl * 100))
            order_target_value(stock, 0)
        elif pnl <= g.stop_loss:
            log.info("止损 %s %.2f%%" % (stock, pnl * 100))
            order_target_value(stock, 0)


def ultimate_rebalance(context):
    """每周调仓：构建股票池、计分排序、补足空余仓位。"""
    current_holdings = list(context.portfolio.positions.keys())
    empty_slots = g.max_slots - len(current_holdings)
    if empty_slots <= 0:
        return

    # 股票池清洗：剔除科创板、北交所、ST、退市、上市不足一年
    all_stocks = get_all_securities(['stock'])
    valid_stocks = [code for code in all_stocks.index
                    if not code.startswith(('688', '8', '4'))
                    and 'ST' not in all_stocks.loc[code].display_name
                    and '退' not in all_stocks.loc[code].display_name
                    and (context.current_dt.date()
                         - all_stocks.loc[code].start_date).days > 365]

    # 基本面过滤：营收 > 3亿（规避退市红线）、PB > 0.5、流通市值 < 45亿
    q = query(
        valuation.code,
        valuation.circulating_market_cap,
        valuation.turnover_ratio,
        income.operating_revenue
    ).filter(
        valuation.code.in_(valid_stocks),
        valuation.circulating_market_cap < g.cap_limit,
        valuation.pb_ratio > 0.5,
        income.operating_revenue > 3e8
    ).order_by(valuation.circulating_market_cap.asc()).limit(200)

    df = get_fundamentals(q)
    if df is None or len(df) == 0:
        return
    pool = list(df['code'])

    # 取过去 35 个交易日价量数据（覆盖 MACD 26+9 与量比窗口）
    prices = get_price(pool, end_date=context.previous_date, frequency='daily',
                       fields=['close', 'high', 'low', 'volume'],
                       count=35, panel=False)

    final_scores = []

    # 计分：换手率作基础分，技术指标作乘数
    for stock in pool:
        s_data = prices[prices['code'] == stock]
        if len(s_data) < 30:
            continue

        closes = s_data['close'].values
        highs = s_data['high'].values
        lows = s_data['low'].values
        vols = s_data['volume'].values
        curr_p = closes[-1]

        if curr_p > g.max_price or curr_p < 2.0:
            continue

        base_score = df[df['code'] == stock]['turnover_ratio'].values[0]
        if base_score < 1.0:
            continue

        multiplier = 1.0

        # 量比 > 1.5
        vol_ma5 = np.mean(vols[-6:-1]) if np.mean(vols[-6:-1]) > 0 else 1
        vol_ratio = vols[-1] / vol_ma5
        if vol_ratio > 1.5:
            multiplier *= 1.5

        # MACD 多头排列
        dif, dea, macd = talib.MACD(closes, fastperiod=12,
                                    slowperiod=26, signalperiod=9)
        if dif[-1] > 0 and dea[-1] > 0:
            multiplier *= 1.2

        # CCI(14) > 100
        cci = talib.CCI(highs, lows, closes, timeperiod=14)[-1]
        if cci > 100:
            multiplier *= 1.2

        final_scores.append((stock, base_score * multiplier))

    # 按得分降序，补足空余仓位
    final_scores.sort(key=lambda x: x[1], reverse=True)

    buy_list = []
    for item in final_scores:
        if empty_slots <= 0:
            break
        if item[0] not in current_holdings:
            buy_list.append(item[0])
            empty_slots -= 1

    if buy_list:
        execute_buy(context, buy_list)


def execute_buy(context, buy_list):
    """等权买入，跳过停牌与已涨停标的。"""
    available_cash = context.portfolio.available_cash * 0.98
    if available_cash < 3000:
        return

    val_per_target = available_cash / len(buy_list)
    curr_data = get_current_data()

    for target in buy_list:
        if (curr_data[target].paused
                or curr_data[target].last_price >= curr_data[target].high_limit):
            log.warning("%s 停牌或涨停，跳过" % target)
            continue
        order_target_value(target, val_per_target)
        log.info("买入 %s" % target)
