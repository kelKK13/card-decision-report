# -*- coding: utf-8 -*-
"""简化卡牌对战游戏环境定义。

本模块只依赖 Python 标准库，定义：
- 牌类型 CardType（攻击/防御/治疗/控制/终结，共 5 类）
- 候选动作 Action（普通进攻/强力进攻/防守/治疗/保留关键牌，共 5 个）
- 动作基础数值（资源消耗/伤害/治疗量/被反制反伤）
- 对局状态 GameState（8~10 个状态变量）
"""
from dataclasses import dataclass, field
from typing import List


class CardType:
    """牌类型。"""
    ATTACK = "attack"      # 攻击牌
    DEFENSE = "defense"    # 防御牌
    HEAL = "heal"          # 治疗牌
    CONTROL = "control"    # 控制牌
    FINISHER = "finisher"  # 终结牌
    ALL = [ATTACK, DEFENSE, HEAL, CONTROL, FINISHER]


class Action:
    """候选动作集合。"""
    NORMAL_ATTACK = "normal_attack"  # 普通进攻
    STRONG_ATTACK = "strong_attack"  # 强力进攻
    DEFEND = "defend"                # 防守
    HEAL = "heal"                    # 治疗
    KEEP = "keep"                    # 保留关键牌
    ALL = [NORMAL_ATTACK, STRONG_ATTACK, DEFEND, HEAL, KEEP]


# 各动作的资源消耗
ACTION_COST = {
    Action.NORMAL_ATTACK: 2,
    Action.STRONG_ATTACK: 5,
    Action.DEFEND: 2,
    Action.HEAL: 3,
    Action.KEEP: 0,
}

# 各动作对对手造成的伤害
ACTION_DAMAGE = {
    Action.NORMAL_ATTACK: 5,
    Action.STRONG_ATTACK: 10,
    Action.DEFEND: 0,
    Action.HEAL: 0,
    Action.KEEP: 0,
}

# 各动作对己方的治疗量
ACTION_HEAL = {
    Action.NORMAL_ATTACK: 0,
    Action.STRONG_ATTACK: 0,
    Action.DEFEND: 0,
    Action.HEAL: 5,
    Action.KEEP: 0,
}

# 被反制时受到的反伤（强力进攻风险最高）
ACTION_COUNTER_DAMAGE = {
    Action.NORMAL_ATTACK: 2,
    Action.STRONG_ATTACK: 8,
    Action.DEFEND: 0,
    Action.HEAL: 0,
    Action.KEEP: 0,
}

# 对局血量上限 / 每回合资源上限
MAX_HP = 30
MAX_RESOURCE = 6


@dataclass
class GameState:
    """对局状态（状态变量见字段注释）。"""
    self_hp: int = 30                     # 己方血量
    enemy_hp: int = 30                    # 对手血量
    self_resource: int = 6                # 己方资源
    self_hand: List[str] = field(default_factory=list)   # 己方手牌（牌类型列表）
    enemy_hand_count: int = 4             # 对手剩余手牌数
    enemy_aggressive_count: int = 0       # 对手激进行为次数
    enemy_reserved_rounds: int = 0        # 对手连续保留资源的回合数
    enemy_played: List[str] = field(default_factory=list)  # 对手已公开使用过的牌
    turn: int = 1                         # 当前回合数

    # ---- 便捷判断（供规则条件 / 打分使用）----
    @property
    def has_heal(self) -> bool:
        return CardType.HEAL in self.self_hand

    @property
    def has_defense(self) -> bool:
        return CardType.DEFENSE in self.self_hand

    @property
    def has_control(self) -> bool:
        return CardType.CONTROL in self.self_hand

    @property
    def has_finisher(self) -> bool:
        return CardType.FINISHER in self.self_hand

    @property
    def hand_count(self) -> int:
        return len(self.self_hand)

    @property
    def hp_ratio(self) -> float:
        return self.self_hp / float(MAX_HP)

    @property
    def enemy_hp_ratio(self) -> float:
        return self.enemy_hp / float(MAX_HP)

    @property
    def max_damage(self) -> int:
        """己方本回合可造成的理论最大伤害。"""
        d = 0
        if self.self_resource >= ACTION_COST[Action.NORMAL_ATTACK]:
            d = max(d, ACTION_DAMAGE[Action.NORMAL_ATTACK])
        if self.self_resource >= ACTION_COST[Action.STRONG_ATTACK]:
            d = max(d, ACTION_DAMAGE[Action.STRONG_ATTACK])
        if self.has_finisher and self.self_resource >= ACTION_COST[Action.STRONG_ATTACK]:
            d = max(d, 12)  # 终结牌可造成更高伤害
        return d
