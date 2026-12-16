# -*- coding: utf-8 -*-
"""模糊推理模块：用隶属度函数刻画「威胁程度」等模糊概念。

流程：
1. 计算威胁评估输入值（对手手牌数、激进行为次数、贝叶斯后验 P(C|E) 合成）；
2. 用梯形/三角形隶属度函数计算「威胁 = {低, 中, 高}」三个模糊集合的隶属度；
3. 用模糊规则（Mamdani，取 min）推导「防守倾向」；
4. 重心法（COG）解模糊，输出 0~1 的风险值（越接近 1 越需要防守）。
"""
from bayesian_reasoner import BayesianReasoner


def _trapezoid(x, a, b, c, d):
    """梯形隶属度函数：a,b 为上升沿，c,d 为下降沿。"""
    if x <= a or x >= d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if a < x < b:
        return (x - a) / (b - a)
    # c < x < d
    return (d - x) / (d - c)


def _triangle(x, a, b, c):
    """三角形隶属度函数（梯形特例）。"""
    if x <= a or x >= c:
        return 0.0
    if x == b:
        return 1.0
    if a < x < b:
        return (x - a) / (b - a)
    return (c - x) / (c - b)


class FuzzyReasoner:
    """基于模糊规则的威胁/风险估计。"""

    def __init__(self, bayes=None):
        self.bayes = bayes or BayesianReasoner()

    def threat_input(self, state) -> float:
        """威胁评估输入值（0~1）。由手牌数、激进行为、贝叶斯后验合成。"""
        p = self.bayes.infer(state)
        hand = min(state.enemy_hand_count / 8.0, 1.0)
        aggressive = min(state.enemy_aggressive_count / 4.0, 1.0)
        # 加权合成：手牌 30% + 激进行为 30% + 反制牌后验 40%
        return 0.3 * hand + 0.3 * aggressive + 0.4 * p.p_C

    def risk(self, state) -> float:
        """输出 0~1 的风险值（防守倾向，越接近 1 越危险、越需要防守）。"""
        x = self.threat_input(state)

        # 威胁程度的三个模糊集合隶属度
        low = _trapezoid(x, -0.2, 0.0, 0.3, 0.5)
        mid = _triangle(x, 0.3, 0.5, 0.7)
        high = _trapezoid(x, 0.5, 0.7, 1.0, 1.2)

        # 模糊规则（Mamdani，AND 用 min）：
        # R1: IF 威胁低 THEN 防守倾向低（单点值 0.2）
        # R2: IF 威胁中 THEN 防守倾向中（单点值 0.5）
        # R3: IF 威胁高 THEN 防守倾向高（单点值 0.8）
        # 重心法解模糊：sum(mu_i * y_i) / sum(mu_i)
        numerator = low * 0.2 + mid * 0.5 + high * 0.8
        denominator = low + mid + high
        if denominator == 0.0:
            return 0.5
        return numerator / denominator
