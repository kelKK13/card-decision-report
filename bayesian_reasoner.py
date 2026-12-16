# -*- coding: utf-8 -*-
"""贝叶斯推理模块：估计对手隐藏信息（隐变量）的后验概率。

隐变量：
- C：对手是否持有反制牌
- K：对手下回合是否具备斩杀能力
- A：对手当前策略是否激进

观测证据 E 取自对局状态：
- 对手剩余手牌数
- 对手是否保留资源
- 对手激进行为次数
- 对手已公开使用的牌

采用贝叶斯更新 P(C|E) = P(E|C) * P(C) / P(E)。
实现上用「先验胜率(odds) × 似然比」的方式，把多条证据的似然比逐条相乘后
归一化，保证数值稳定，且每条证据对后验的贡献可单独解释。
"""
from dataclasses import dataclass

from game_env import CardType


@dataclass
class Posterior:
    """后验概率集合。"""
    p_C: float  # 对手持有反制牌概率
    p_K: float  # 对手下回合具备斩杀能力概率
    p_A: float  # 对手策略激进概率


class BayesianReasoner:
    """对隐藏状态做概率估计。"""

    # 先验概率（经验设定，实验中可作为超参数调整）
    PRIOR_C = 0.30
    PRIOR_K = 0.20
    PRIOR_A = 0.30

    @staticmethod
    def _odds_update(prior: float, ratio: float) -> float:
        """先验概率按似然比 ratio 更新为后验概率。"""
        odd = prior / (1.0 - prior) * ratio
        return odd / (1.0 + odd)

    def infer(self, state) -> Posterior:
        """根据当前状态估计三个隐变量的后验概率。"""
        # ---- C：对手是否持有反制牌 ----
        ratio_C = 1.0
        # 证据1：对手手牌数越多，越可能藏着反制牌
        if state.enemy_hand_count >= 6:
            ratio_C *= 2.0
        elif state.enemy_hand_count >= 4:
            ratio_C *= 1.3
        elif state.enemy_hand_count <= 1:
            ratio_C *= 0.6
        # 证据2：对手刻意保留资源（可能在攒反制/斩杀）
        if state.enemy_reserved_rounds >= 2:
            ratio_C *= 1.5
        # 证据3：对手至今未公开任何防御/控制牌且手牌不少，可能仍握在手中
        played = set(state.enemy_played)
        if (CardType.CONTROL not in played and CardType.DEFENSE not in played
                and state.enemy_hand_count >= 3):
            ratio_C *= 1.2

        # ---- K：对手下回合斩杀能力 ----
        ratio_K = 1.0
        # 己方血量越低，越容易被斩杀
        if state.self_hp <= 10:
            ratio_K *= 2.0
        elif state.self_hp <= 15:
            ratio_K *= 1.4
        # 对手保留资源越多，越可能在攒高爆发
        if state.enemy_reserved_rounds >= 1:
            ratio_K *= 1.6
        # 回合数越大，斩杀牌越可能出现
        if state.turn >= 8:
            ratio_K *= 1.3

        # ---- A：对手策略激进倾向 ----
        ratio_A = 1.0
        if state.enemy_aggressive_count >= 3:
            ratio_A *= 2.5
        elif state.enemy_aggressive_count >= 1:
            ratio_A *= 1.6
        elif state.enemy_aggressive_count == 0 and state.turn >= 3:
            ratio_A *= 0.7

        return Posterior(
            p_C=self._odds_update(self.PRIOR_C, ratio_C),
            p_K=self._odds_update(self.PRIOR_K, ratio_K),
            p_A=self._odds_update(self.PRIOR_A, ratio_A),
        )
