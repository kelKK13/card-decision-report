# -*- coding: utf-8 -*-
"""决策模块：四种决策方法 + 期望净收益评分。

评分模型（Score = Reward − Risk，本质是期望净收益）：
- 进攻（普通/强力）：Reward = 伤害（若一击斩杀则 Reward = 获胜效用 V_WIN），
  Risk = 对手持反制牌概率 × 被反制损失；
- 防守：Reward = 基础 + 威胁越高价值越大（含对手斩杀威胁），Risk ≈ 0；
- 治疗：Reward = 治疗量 + 对手斩杀威胁加成，Risk ≈ 0；
- 保留：Reward = 保留价值，Risk ≈ 0。

四种方法：
- rule   ：纯规则——按规则优先级选最高优先级候选动作；
- bayes  ：纯贝叶斯——只按期望净收益选动作，不做规则层剔除；
- fuzzy  ：纯模糊——按模糊威胁度阈值决定攻/防/留；
- hybrid ：规则筛选 + 期望净收益评分（先剔除不合理动作，再按期望选最优）。
"""
from dataclasses import dataclass

from game_env import (Action, ACTION_COST, ACTION_DAMAGE,
                      ACTION_COUNTER_DAMAGE)
from rule_reasoner import forward_chain
from bayesian_reasoner import BayesianReasoner
from fuzzy_reasoner import FuzzyReasoner

# 获胜效用（一击斩杀对手的直接收益）
V_WIN = 20.0
# 混合推理中规则优先级的加权系数（Score_final = 期望净收益 + λ·优先级）
LAMBDA = 5.0


@dataclass
class Decision:
    """一次出牌决策。"""
    action: str
    reward: float
    risk: float
    score: float
    reason: str
    explain: str = ""


def can_play(state, action) -> bool:
    """物理约束：资源足够、有治疗牌才能治疗。"""
    if state.self_resource < ACTION_COST[action]:
        return False
    if action == Action.HEAL and not state.has_heal:
        return False
    return True


def reward_of(state, action, posterior, fuzzy_risk) -> float:
    """动作的预期收益。"""
    p_K = posterior.p_K
    dmg = ACTION_DAMAGE[action]
    if action in (Action.NORMAL_ATTACK, Action.STRONG_ATTACK):
        if dmg >= state.enemy_hp:
            return V_WIN  # 一击斩杀
        return float(dmg)
    if action == Action.DEFEND:
        base = 3.0 + 4.0 * fuzzy_risk + 3.0 * p_K  # 威胁/斩杀威胁越高防守价值越大
        if state.hp_ratio < 0.45:
            base += 3.0
        return base
    if action == Action.HEAL:
        base = 5.0 + 3.0 * p_K
        if state.hp_ratio < 0.45:
            base += 3.0
        return base
    return 2.0  # KEEP


def risk_of(state, action, posterior, fuzzy_risk) -> float:
    """动作的风险（对手持反制牌造成的期望损失）。"""
    p_C = posterior.p_C
    if action in (Action.NORMAL_ATTACK, Action.STRONG_ATTACK):
        counter = ACTION_COUNTER_DAMAGE[action]
        if ACTION_DAMAGE[action] >= state.enemy_hp:
            # 斩杀失败时损失反伤 + 错失斩杀机会
            return p_C * (V_WIN + counter)
        return p_C * counter
    # 防守/治疗/保留的风险可忽略（机会成本已含在收益中）
    return 0.0


def score_of(state, action, posterior, fuzzy_risk) -> float:
    """Score = Reward − Risk（期望净收益）。"""
    return reward_of(state, action, posterior, fuzzy_risk) \
        - risk_of(state, action, posterior, fuzzy_risk)


class Decider:
    """出牌决策器，支持四种方法。"""

    def __init__(self):
        self.bayes = BayesianReasoner()
        self.fuzzy = FuzzyReasoner(self.bayes)

    def _ctx(self, state):
        posterior = self.bayes.infer(state)
        fuzzy_risk = self.fuzzy.risk(state)
        return posterior, fuzzy_risk

    def decide(self, state, method="hybrid") -> Decision:
        posterior, fuzzy_risk = self._ctx(state)
        if method == "rule":
            return self._decide_rule(state, posterior, fuzzy_risk)
        if method == "bayes":
            return self._decide_bayes(state, posterior, fuzzy_risk)
        if method == "fuzzy":
            return self._decide_fuzzy(state, posterior, fuzzy_risk)
        return self._decide_hybrid(state, posterior, fuzzy_risk)

    def _make(self, state, action, posterior, fuzzy_risk, reason, explain="") -> Decision:
        return Decision(
            action=action,
            reward=reward_of(state, action, posterior, fuzzy_risk),
            risk=risk_of(state, action, posterior, fuzzy_risk),
            score=score_of(state, action, posterior, fuzzy_risk),
            reason=reason, explain=explain)

    # ---- 纯规则 ----
    def _decide_rule(self, state, posterior, fuzzy_risk) -> Decision:
        fr = forward_chain(state)
        # 按规则优先级取第一个物理可执行动作；规则候选若不可执行则跳过。
        action = Action.KEEP
        for a, _ in fr.candidates:
            if can_play(state, a):
                action = a
                break
        return self._make(state, action, posterior, fuzzy_risk,
                          reason=f"规则优先级最高：{action}",
                          explain="；".join(fr.trace[:4]) or "无规则触发，默认 keep")

    # ---- 纯贝叶斯（不做规则层剔除）----
    def _decide_bayes(self, state, posterior, fuzzy_risk) -> Decision:
        best_action, best_score = None, float("-inf")
        for a in Action.ALL:
            if not can_play(state, a):
                continue
            sc = score_of(state, a, posterior, fuzzy_risk)
            if sc > best_score:
                best_score, best_action = sc, a
        if best_action is None:
            best_action = Action.KEEP
        return self._make(state, best_action, posterior, fuzzy_risk,
                          reason=f"期望净收益最大：{best_action}",
                          explain=f"P(反制)={posterior.p_C:.2f}, P(斩杀)={posterior.p_K:.2f}, "
                                  f"P(激进)={posterior.p_A:.2f}")

    # ---- 纯模糊 ----
    def _decide_fuzzy(self, state, posterior, fuzzy_risk) -> Decision:
        if fuzzy_risk >= 0.60:
            if can_play(state, Action.HEAL):
                action = Action.HEAL
            elif can_play(state, Action.DEFEND):
                action = Action.DEFEND
            else:
                action = Action.KEEP
        elif fuzzy_risk <= 0.40:
            if state.enemy_hp <= 10 and can_play(state, Action.STRONG_ATTACK):
                action = Action.STRONG_ATTACK
            elif can_play(state, Action.NORMAL_ATTACK):
                action = Action.NORMAL_ATTACK
            else:
                action = Action.KEEP
        else:
            action = Action.KEEP
        return self._make(state, action, posterior, fuzzy_risk,
                          reason=f"模糊威胁度={fuzzy_risk:.2f} → {action}",
                          explain=f"威胁输入={self.fuzzy.threat_input(state):.2f}")

    # ---- 混合：规则筛选 + 规则优先级加权 + 期望净收益评分 ----
    def _decide_hybrid(self, state, posterior, fuzzy_risk) -> Decision:
        fr = forward_chain(state)
        best_action, best_score = None, float("-inf")
        for a, pri in fr.candidates:
            if not can_play(state, a):
                continue
            # 最终得分 = 期望净收益 + λ·规则优先级（规则推荐获得加成，概率评分做修正）
            sc = score_of(state, a, posterior, fuzzy_risk) + LAMBDA * (pri / 100.0)
            if sc > best_score:
                best_score, best_action = sc, a
        if best_action is None:
            best_action = Action.KEEP
        triggered = "；".join(fr.trace[:4]) or "无规则触发"
        rew = reward_of(state, best_action, posterior, fuzzy_risk)
        rsk = risk_of(state, best_action, posterior, fuzzy_risk)
        d = self._make(state, best_action, posterior, fuzzy_risk,
                       reason=f"规则筛选 + 期望净收益最优：{best_action}")
        d.explain = f"触发规则: {triggered} | P(反制)={posterior.p_C:.2f}, " \
                    f"模糊威胁={fuzzy_risk:.2f} | 收益={rew:.1f}, 风险={rsk:.1f}, 得分={d.score:.2f}"
        return d
