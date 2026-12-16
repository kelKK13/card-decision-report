# -*- coding: utf-8 -*-
"""规则推理模块：产生式规则 + 正向规则演绎。

规则形式：IF Condition THEN Action（产生式规则）。
推理机制：正向规则演绎——从当前对局事实出发，匹配满足条件的规则，
生成候选动作集合，为每个候选动作赋予规则级优先级，
并剔除被规则明确禁止的动作；同时记录完整推理路径（推导链），
满足作业「输出完整推理路径、推理步骤与最终结果」的要求。
"""
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple

from game_env import Action, ACTION_COST


class Rule:
    """产生式规则：IF condition THEN recommend/exclude。"""

    def __init__(self, name, description, condition,
                 recommend=None, exclude=None, priority=50):
        self.name = name
        self.description = description
        self.condition = condition   # (GameState) -> bool
        self.recommend = recommend   # 推荐动作（str 或 None）
        self.exclude = exclude       # 剔除动作（str 或 None）
        self.priority = priority     # 规则级优先级，越大越优先


@dataclass
class ForwardResult:
    """正向推理结果。"""
    recommended: Dict[str, int] = field(default_factory=dict)  # 动作 -> 最高优先级
    excluded: Set[str] = field(default_factory=set)            # 被剔除的动作
    trace: List[str] = field(default_factory=list)             # 推理路径（推导链）
    candidates: List[Tuple[str, int]] = field(default_factory=list)  # 候选动作，按优先级降序


# ---- 规则库（15 条）----
RULE_BASE: List[Rule] = [
    Rule("R1-低血量保命·治疗", "己方血量低于30%且有治疗牌，优先治疗",
         lambda s: s.hp_ratio < 0.30 and s.has_heal,
         recommend=Action.HEAL, priority=100),
    Rule("R2-低血量保命·防守", "己方血量低于30%且无治疗牌但有防御牌，优先防守",
         lambda s: s.hp_ratio < 0.30 and not s.has_heal and s.has_defense,
         recommend=Action.DEFEND, priority=95),
    Rule("R3-斩杀机会", "对手血量进入斩杀线且资源足够释放强力进攻，推荐终结",
         lambda s: s.enemy_hp <= s.max_damage
         and s.self_resource >= ACTION_COST[Action.STRONG_ATTACK],
         recommend=Action.STRONG_ATTACK, priority=90),
    Rule("R4-关键牌保留", "资源不足以形成强力进攻且持有终结牌，保留关键牌",
         lambda s: s.self_resource < ACTION_COST[Action.STRONG_ATTACK] and s.has_finisher,
         recommend=Action.KEEP, priority=85),
    Rule("R5-高风险避冒进", "己方血量低于50%且对手手牌多，禁止强力进攻冒进",
         lambda s: s.hp_ratio < 0.50 and s.enemy_hand_count >= 5,
         exclude=Action.STRONG_ATTACK),
    Rule("R6-资源充足压制", "资源充足、对手手牌少且己方血量健康，普通进攻压制",
         lambda s: s.self_resource >= 5 and s.enemy_hand_count <= 2 and s.hp_ratio >= 0.70,
         recommend=Action.NORMAL_ATTACK, priority=70),
    Rule("R7-应对激进", "对手激进行为明显且己方有防御牌，防守应对",
         lambda s: s.enemy_aggressive_count >= 2 and s.has_defense,
         recommend=Action.DEFEND, priority=75),
    Rule("R8-优势滚雪球", "对手血量低、己方占优且血量健康，普通进攻保持节奏",
         lambda s: s.enemy_hp_ratio < 0.40 and s.hp_ratio >= 0.50 and s.self_hp > s.enemy_hp,
         recommend=Action.NORMAL_ATTACK, priority=72),
    Rule("R9-资源枯竭过渡", "资源极低且手牌多，保留动作过渡",
         lambda s: s.self_resource < 2 and s.hand_count >= 2,
         recommend=Action.KEEP, priority=60),
    Rule("R10-预留防守", "对手手牌多且己方有防御牌、血量未满，预留防守",
         lambda s: s.has_defense and s.enemy_hand_count >= 4 and 0.50 <= s.hp_ratio < 0.85,
         recommend=Action.DEFEND, priority=65),
    Rule("R11-治疗时机", "血量中等偏低、对手手牌多且有治疗牌，及时治疗",
         lambda s: s.has_heal and 0.30 <= s.hp_ratio < 0.60 and s.enemy_hand_count >= 4,
         recommend=Action.HEAL, priority=78),
    Rule("R12-终局保命", "双方血量都极低，优先确保己方不被反杀",
         lambda s: s.enemy_hp_ratio < 0.30 and s.hp_ratio < 0.30,
         recommend=Action.DEFEND, priority=88),
    Rule("R13-试探反制", "对手接近斩杀线但疑似持反制牌，先用普通进攻试探",
         lambda s: s.enemy_hp_ratio < 0.30 and s.enemy_hand_count >= 3 and s.hp_ratio >= 0.50,
         recommend=Action.NORMAL_ATTACK, priority=82),
    Rule("R14-资源积攒", "后期资源不足且持有终结牌，保留资源等待时机",
         lambda s: s.self_resource < ACTION_COST[Action.STRONG_ATTACK]
         and s.turn >= 6 and s.has_finisher,
         recommend=Action.KEEP, priority=68),
    Rule("R15-终结连招", "对手血量低、持有终结牌且资源足够，直接终结进攻",
         lambda s: s.enemy_hp <= 12 and s.has_finisher
         and s.self_resource >= ACTION_COST[Action.STRONG_ATTACK],
         recommend=Action.STRONG_ATTACK, priority=96),
]


def forward_chain(state) -> ForwardResult:
    """正向规则演绎：匹配规则 → 生成候选动作 + 优先级 + 推理路径。"""
    result = ForwardResult()
    for rule in RULE_BASE:
        if not rule.condition(state):
            continue
        if rule.recommend is not None:
            prev = result.recommended.get(rule.recommend, 0)
            result.recommended[rule.recommend] = max(prev, rule.priority)
            result.trace.append(
                f"[{rule.name}] {rule.description} → 推荐 {rule.recommend}（优先级 {rule.priority}）")
        if rule.exclude is not None:
            result.excluded.add(rule.exclude)
            result.trace.append(
                f"[{rule.name}] {rule.description} → 剔除 {rule.exclude}")

    # 候选动作 = 全部动作 - 被剔除动作；未推荐的动作为 0 优先级
    candidates = [(a, result.recommended.get(a, 0))
                  for a in Action.ALL if a not in result.excluded]
    candidates.sort(key=lambda x: (-x[1], x[0]))
    result.candidates = candidates
    return result
