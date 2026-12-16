# -*- coding: utf-8 -*-
"""出牌决策系统演示：输入对局状态 → 混合推理 → 输出可解释推荐动作。

运行：py demo.py（或 python demo.py）
本脚本强制 UTF-8 输出，Windows 控制台直接运行也不会中文乱码。
"""
import sys

# 强制标准输出为 UTF-8，避免 Windows 控制台（GBK）中文乱码
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from game_env import GameState, CardType, Action
from decider import Decider

METHODS = ["rule", "bayes", "fuzzy", "hybrid"]
METHOD_CN = {"rule": "纯规则", "bayes": "纯贝叶斯", "fuzzy": "纯模糊", "hybrid": "混合推理"}

# 5 个典型演示场景（覆盖：保命 / 试探反制 / 留牌 / 防守 / 斩杀）
SCENES = [
    ("场景 A：低血量·有治疗牌（应保命治疗）",
     GameState(self_hp=8, self_hand=[CardType.HEAL], enemy_hand_count=3)),
    ("场景 B：斩杀线·疑有反制（应试探而非冒进）",
     GameState(enemy_hp=8, self_resource=6, self_hand=[CardType.ATTACK],
               enemy_hand_count=6, enemy_reserved_rounds=2)),
    ("场景 C：资源不足·有终结牌（应保留关键牌）",
     GameState(self_resource=1, self_hand=[CardType.FINISHER, CardType.ATTACK])),
    ("场景 D：对手激进·有防御牌（应防守应对）",
     GameState(self_hp=25, enemy_aggressive_count=3, self_hand=[CardType.DEFENSE])),
    ("场景 E：优势·可斩杀（应终结进攻）",
     GameState(self_hp=25, enemy_hp=10, self_resource=6,
               self_hand=[CardType.ATTACK], enemy_hand_count=2)),
]

ACTION_CN = {
    Action.NORMAL_ATTACK: "普通进攻",
    Action.STRONG_ATTACK: "强力进攻",
    Action.DEFEND: "防守",
    Action.HEAL: "治疗",
    Action.KEEP: "保留关键牌",
}


def main():
    decider = Decider()
    print("=" * 66)
    print("  卡牌游戏出牌决策系统 · 混合推理演示")
    print("  （规则推理筛选 + 贝叶斯/模糊推理评分）")
    print("=" * 66)

    for title, state in SCENES:
        print()
        print("▍" + title)
        hand = "、".join(state.self_hand) if state.self_hand else "空"
        print(f"   状态：己方HP={state.self_hp}  对手HP={state.enemy_hp}  "
              f"资源={state.self_resource}  手牌=[{hand}]  对手手牌数={state.enemy_hand_count}")
        print("-" * 66)

        # 四种方法决策对比
        print("   四种方法决策对比：")
        for m in METHODS:
            d = decider.decide(state, m)
            print(f"     {METHOD_CN[m]:<6} → {ACTION_CN[d.action]}")

        # 混合推理的可解释输出
        d = decider.decide(state, "hybrid")
        print()
        print(f"   ★ 混合推理推荐：{ACTION_CN[d.action]}")
        print(f"     {d.explain}")

    print()
    print("=" * 66)
    print("  演示结束。完整 30 样本对比实验请运行：py experiment.py")
    print("=" * 66)


if __name__ == "__main__":
    main()
