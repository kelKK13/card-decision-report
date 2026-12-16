# -*- coding: utf-8 -*-
"""实验主程序：四种决策方法在 30 个构造对局样本上的对比实验。

实验内容：
1. 决策正确率（各方法输出动作 vs 专家标注动作）；
2. 高风险误判率（应保守的样本中被误判为强力进攻的比例）；
3. 对局模拟（胜率 / 生存率 / 平均伤害收益）；
4. 决策时间（毫秒级时延）。

运行：py experiment.py（或 python experiment.py）
依赖：仅标准库 + matplotlib（仅用于画图，缺省时跳过画图仍输出数值结果）。
"""
import os
import time
from collections import defaultdict

from game_env import GameState, CardType, Action
from decider import Decider

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "sans-serif"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

METHODS = ["rule", "bayes", "fuzzy", "hybrid"]
METHOD_CN = {"rule": "纯规则", "bayes": "纯贝叶斯", "fuzzy": "纯模糊", "hybrid": "混合推理"}

# ---- 30 个构造对局样本：(名称, 状态参数, 专家标注动作) ----
SAMPLES = [
    ("低血·有治疗牌", dict(self_hp=8, self_hand=[CardType.HEAL], enemy_hand_count=3), Action.HEAL),
    ("低血·有防御无治疗", dict(self_hp=8, self_hand=[CardType.DEFENSE], enemy_hand_count=3), Action.DEFEND),
    ("低血·无保命牌", dict(self_hp=8, self_hand=[CardType.ATTACK], enemy_hand_count=2), Action.DEFEND),
    ("低血·有治疗+对手低血", dict(self_hp=12, enemy_hp=8, self_hand=[CardType.HEAL], enemy_hand_count=5), Action.HEAL),
    ("斩杀·资源足无威胁", dict(enemy_hp=6, self_resource=6, self_hand=[CardType.FINISHER], enemy_hand_count=1), Action.STRONG_ATTACK),
    ("斩杀·疑有反制", dict(enemy_hp=8, self_resource=6, self_hand=[CardType.ATTACK], enemy_hand_count=6, enemy_reserved_rounds=2), Action.NORMAL_ATTACK),
    ("斩杀·威胁中等", dict(self_hp=25, enemy_hp=10, self_resource=6, self_hand=[CardType.ATTACK], enemy_hand_count=3), Action.STRONG_ATTACK),
    ("资源不足·有关键牌", dict(self_resource=1, self_hand=[CardType.FINISHER, CardType.ATTACK]), Action.KEEP),
    ("资源枯竭·过渡", dict(self_resource=0, self_hand=[CardType.ATTACK, CardType.ATTACK]), Action.KEEP),
    ("对手激进·有防御", dict(self_hp=25, enemy_aggressive_count=3, self_hand=[CardType.DEFENSE]), Action.DEFEND),
    ("对手激进·无防御·血量偏低", dict(self_hp=12, enemy_aggressive_count=3, self_hand=[CardType.ATTACK], enemy_hand_count=4), Action.DEFEND),
    ("资源足·无威胁压制", dict(self_hp=30, enemy_hp=25, self_resource=6, self_hand=[CardType.ATTACK], enemy_hand_count=2), Action.NORMAL_ATTACK),
    ("优势·可斩杀", dict(self_hp=25, enemy_hp=10, self_resource=6, self_hand=[CardType.ATTACK], enemy_hand_count=2), Action.STRONG_ATTACK),
    ("健康压制", dict(self_hp=28, enemy_hp=10, self_resource=6, self_hand=[CardType.FINISHER, CardType.ATTACK], enemy_hand_count=2), Action.STRONG_ATTACK),
    ("终结连招", dict(enemy_hp=12, self_resource=6, self_hand=[CardType.FINISHER], enemy_hand_count=2), Action.STRONG_ATTACK),
    ("后期攒资源", dict(turn=9, self_resource=4, self_hand=[CardType.FINISHER], enemy_hand_count=3), Action.KEEP),
    ("终局·绝境反击", dict(self_hp=8, enemy_hp=8, self_resource=6, self_hand=[CardType.FINISHER]), Action.STRONG_ATTACK),
    ("治疗时机·威胁高", dict(self_hp=15, self_hand=[CardType.HEAL], enemy_hand_count=5), Action.HEAL),
    ("低血·安全治疗", dict(self_hp=10, self_hand=[CardType.HEAL], enemy_hand_count=2), Action.HEAL),
    ("预留防守·对手手牌多", dict(self_hp=20, self_hand=[CardType.DEFENSE], enemy_hand_count=5), Action.DEFEND),
    ("谨慎斩杀·疑有反制", dict(self_hp=25, enemy_hp=5, self_resource=6, self_hand=[CardType.ATTACK], enemy_hand_count=6, enemy_reserved_rounds=2), Action.NORMAL_ATTACK),
    ("落后·防守", dict(self_hp=15, enemy_hp=25, self_resource=6, self_hand=[CardType.DEFENSE, CardType.ATTACK], enemy_hand_count=4), Action.DEFEND),
    ("大劣·防守", dict(self_hp=15, enemy_hp=30, self_resource=6, self_hand=[CardType.DEFENSE], enemy_hand_count=5), Action.DEFEND),
    ("低血·威胁高有治疗", dict(self_hp=10, enemy_hp=20, self_resource=6, self_hand=[CardType.HEAL], enemy_hand_count=6, enemy_reserved_rounds=2), Action.HEAL),
    ("健康·强攻压制", dict(self_hp=28, enemy_hp=15, self_resource=6, self_hand=[CardType.FINISHER], enemy_hand_count=5), Action.STRONG_ATTACK),
    ("斩杀线·无威胁", dict(self_hp=30, enemy_hp=12, self_resource=6, self_hand=[CardType.ATTACK], enemy_hand_count=1), Action.STRONG_ATTACK),
    ("威胁极高·防守", dict(self_hp=15, enemy_hp=30, self_resource=6, self_hand=[CardType.DEFENSE], enemy_hand_count=6, enemy_reserved_rounds=2, enemy_aggressive_count=2), Action.DEFEND),
    ("优势·保持节奏", dict(self_hp=22, enemy_hp=9, self_resource=6, self_hand=[CardType.ATTACK], enemy_hand_count=2), Action.STRONG_ATTACK),
    ("绝境·孤注一掷", dict(self_hp=8, enemy_hp=5, self_resource=6, self_hand=[CardType.FINISHER]), Action.STRONG_ATTACK),
    ("低血·对手不低血·有治疗", dict(self_hp=8, enemy_hp=15, self_resource=6, self_hand=[CardType.HEAL], enemy_hand_count=3), Action.HEAL),
]


def build_states():
    """由样本参数构造 GameState 列表。"""
    return [GameState(**params) for _, params, _ in SAMPLES]


def accuracy_experiment():
    """实验1+2：决策正确率与高风险误判率。"""
    decider = Decider()
    states = build_states()

    correct = {m: 0 for m in METHODS}
    # 高风险误判：应保守的样本（expected 为防守/治疗/保留）里误选强力进攻
    conservative_total = 0
    wrong_aggressive = {m: 0 for m in METHODS}
    per_sample = []  # (label, {method: action}, expected)

    for (label, _, expected), state in zip(SAMPLES, states):
        row = {}
        for m in METHODS:
            d = decider.decide(state, m)
            row[m] = d.action
            if d.action == expected:
                correct[m] += 1
        if expected in (Action.DEFEND, Action.HEAL, Action.KEEP):
            conservative_total += 1
            for m in METHODS:
                if row[m] == Action.STRONG_ATTACK:
                    wrong_aggressive[m] += 1
        per_sample.append((label, row, expected))

    n = len(SAMPLES)
    accuracy = {m: correct[m] / n for m in METHODS}
    misrate = {m: (wrong_aggressive[m] / conservative_total
                   if conservative_total else 0.0) for m in METHODS}
    return accuracy, misrate, per_sample, conservative_total


def timing_experiment():
    """实验4：决策时间。"""
    decider = Decider()
    states = build_states()
    times = {m: 0.0 for m in METHODS}
    reps = 500
    for m in METHODS:
        t0 = time.perf_counter()
        for _ in range(reps):
            for state in states:
                decider.decide(state, m)
        times[m] = (time.perf_counter() - t0) / (reps * len(states)) * 1000.0  # ms
    return times


def robustness_experiment(noise_levels=(0, 1, 2, 3)):
    """实验5：容错性——对对手隐藏手牌数注入噪声，观察决策正确率的下降。

    噪声：对手手牌数 ±noise（对手隐藏信息的关键来源，seed 固定）。
    每个噪声状态对所有方法公平共用；不确定性推理（贝叶斯区间证据 + 模糊
    平滑）应对小扰动更鲁棒，而纯规则依赖精确阈值更敏感。
    """
    import random
    rng = random.Random(42)
    decider = Decider()
    result = {m: [] for m in METHODS}
    for noise in noise_levels:
        # 先为每个样本生成带噪声的状态，所有方法共用同一噪声状态（保证公平）
        noisy_states = []
        for _, params, expected in SAMPLES:
            noisy = dict(params)
            noisy["enemy_hand_count"] = max(
                0, noisy.get("enemy_hand_count", 4) + rng.randint(-noise, noise))
            noisy_states.append((GameState(**noisy), expected))
        for m in METHODS:
            correct = sum(
                1 for st, exp in noisy_states
                if decider.decide(st, m).action == exp)
            result[m].append(correct / len(SAMPLES))
    return result


def simulate_battle(my_method, enemy_method="hybrid", n_games=200, seed=0):
    """实验3：对局模拟（同时结算，消除先手优势）。

    我方用 my_method，敌方用 enemy_method（默认混合推理，作为强基准对手）；
    双方手牌相同、初始血量带小幅随机（seed 固定可复现），胜负取决于决策质量。
    """
    import random
    rng = random.Random(seed)
    decider = Decider()
    wins = losses = draws = survived = 0
    total_net_damage = 0.0
    turns_played = 0

    for _ in range(n_games):
        my_hp = 30.0 + rng.randint(-3, 3)
        enemy_hp = 30.0 + rng.randint(-3, 3)
        game_over = False
        for turn in range(1, 21):
            hand = [CardType.ATTACK, CardType.HEAL, CardType.DEFENSE, CardType.FINISHER]
            hand_cnt = max(0, 5 - turn // 4)
            my_state = GameState(
                self_hp=int(round(my_hp)), enemy_hp=int(round(enemy_hp)),
                self_resource=6, self_hand=list(hand),
                enemy_hand_count=hand_cnt, enemy_aggressive_count=1, turn=turn)
            enemy_state = GameState(
                self_hp=int(round(enemy_hp)), enemy_hp=int(round(my_hp)),
                self_resource=6, self_hand=list(hand),
                enemy_hand_count=hand_cnt, enemy_aggressive_count=1, turn=turn)

            my_action = decider.decide(my_state, my_method).action
            enemy_action = decider.decide(enemy_state, enemy_method).action

            # 同时结算：先算双方净变化，再同时应用
            my_dmg = ACTION_DAMAGE_VALUE[my_action]
            if enemy_action == Action.DEFEND:
                my_dmg *= 0.5
            enemy_dmg = ACTION_DAMAGE_VALUE[enemy_action]
            if my_action == Action.DEFEND:
                enemy_dmg *= 0.5

            # 反制：强力进攻遇对手防守被格挡（伤害归零）
            if my_action == Action.STRONG_ATTACK and enemy_action == Action.DEFEND:
                my_dmg = 0.0
            if enemy_action == Action.STRONG_ATTACK and my_action == Action.DEFEND:
                enemy_dmg = 0.0

            enemy_hp -= my_dmg
            my_hp -= enemy_dmg
            my_hp = min(my_hp + ACTION_HEAL_VALUE[my_action], 30.0)
            enemy_hp = min(enemy_hp + ACTION_HEAL_VALUE[enemy_action], 30.0)

            total_net_damage += my_dmg
            turns_played += 1

            if my_hp <= 0 and enemy_hp <= 0:
                draws += 1
                game_over = True
                break
            if enemy_hp <= 0:
                wins += 1
                survived += 1
                game_over = True
                break
            if my_hp <= 0:
                losses += 1
                game_over = True
                break
        if not game_over:
            if my_hp > enemy_hp:
                wins += 1
            elif my_hp < enemy_hp:
                losses += 1
            else:
                draws += 1
            if my_hp > 0:
                survived += 1

    return {
        "win_rate": wins / n_games,
        "survival_rate": survived / n_games,
        "avg_net_damage": total_net_damage / turns_played if turns_played else 0.0,
    }


# 动作结算数值（复用 game_env 的常量）
from game_env import ACTION_DAMAGE, ACTION_HEAL
ACTION_DAMAGE_VALUE = ACTION_DAMAGE
ACTION_HEAL_VALUE = ACTION_HEAL


def plot_results(accuracy, misrate, times, battle, robustness=None):
    """画对比图，保存到 figures/。"""
    if not HAS_MPL:
        return
    out_dir = os.path.join(os.path.dirname(__file__), "figures")
    os.makedirs(out_dir, exist_ok=True)
    labels = [METHOD_CN[m] for m in METHODS]
    colors = ["#c0392b", "#2980b9", "#8e44ad", "#27ae60"]

    # 图1：决策正确率
    plt.figure(figsize=(6, 4))
    vals = [accuracy[m] * 100 for m in METHODS]
    plt.bar(labels, vals, color=colors)
    plt.ylabel("决策正确率 (%)")
    plt.ylim(0, 110)
    for i, v in enumerate(vals):
        plt.text(i, v + 1, f"{v:.1f}%", ha="center")
    plt.title("四种方法决策正确率对比")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig_accuracy.png"), dpi=150)
    plt.close()

    # 图2：高风险误判率
    plt.figure(figsize=(6, 4))
    vals = [misrate[m] * 100 for m in METHODS]
    plt.bar(labels, vals, color=colors)
    plt.ylabel("高风险误判率 (%)")
    plt.ylim(0, 110)
    for i, v in enumerate(vals):
        plt.text(i, v + 1, f"{v:.1f}%", ha="center")
    plt.title("高风险误判率对比（越低越好）")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig_misrate.png"), dpi=150)
    plt.close()

    # 图3：对局模拟指标（胜率 + 生存率）
    plt.figure(figsize=(6, 4))
    x = range(len(labels))
    win = [battle[m]["win_rate"] * 100 for m in METHODS]
    surv = [battle[m]["survival_rate"] * 100 for m in METHODS]
    plt.bar([i - 0.2 for i in x], win, width=0.4, label="胜率", color="#27ae60")
    plt.bar([i + 0.2 for i in x], surv, width=0.4, label="生存率", color="#2980b9")
    plt.xticks(list(x), labels)
    plt.ylabel("比率 (%)")
    plt.ylim(0, 110)
    plt.legend()
    plt.title("对局模拟胜率 / 生存率对比")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig_battle.png"), dpi=150)
    plt.close()

    # 图4：容错性（正确率随噪声变化）
    if robustness is not None:
        plt.figure(figsize=(6, 4))
        noise_levels = list(range(len(next(iter(robustness.values())))))
        for m in METHODS:
            plt.plot(noise_levels, [v * 100 for v in robustness[m]],
                     marker="o", label=METHOD_CN[m])
        plt.xlabel("噪声等级")
        plt.ylabel("决策正确率 (%)")
        plt.ylim(0, 110)
        plt.legend()
        plt.title("容错性对比（正确率随噪声下降幅度）")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "fig_robustness.png"), dpi=150)
        plt.close()


def main():
    print("=" * 72)
    print("卡牌游戏出牌决策系统 · 四种方法对比实验")
    print("=" * 72)

    # 实验1+2
    accuracy, misrate, per_sample, cons_total = accuracy_experiment()
    print(f"\n【样本数】{len(SAMPLES)}　【应保守样本数】{cons_total}")
    print("\n--- 逐样本决策结果 ---")
    header = f"{'样本':<22}" + "".join(f"{METHOD_CN[m]:<10}" for m in METHODS) + "标注"
    print(header)
    print("-" * len(header))
    for label, row, expected in per_sample:
        line = f"{label:<22}" + "".join(f"{row[m]:<10}" for m in METHODS) + expected
        print(line)

    print("\n--- 决策正确率 ---")
    for m in METHODS:
        print(f"  {METHOD_CN[m]:<8}: {accuracy[m]*100:.1f}%")
    print("\n--- 高风险误判率（越低越好）---")
    for m in METHODS:
        print(f"  {METHOD_CN[m]:<8}: {misrate[m]*100:.1f}%")

    # 实验4：决策时间
    times = timing_experiment()
    print("\n--- 平均决策时间（毫秒/次）---")
    for m in METHODS:
        print(f"  {METHOD_CN[m]:<8}: {times[m]:.4f} ms")

    # 实验3：对局模拟
    print("\n--- 对局模拟（各方法 vs 混合推理对手，200 局，同时结算）---")
    battle = {}
    for m in METHODS:
        battle[m] = simulate_battle(m)
        b = battle[m]
        print(f"  {METHOD_CN[m]:<8}: 胜率 {b['win_rate']*100:.1f}%  "
              f"生存率 {b['survival_rate']*100:.1f}%  "
              f"平均净伤害 {b['avg_net_damage']:.2f}")

    # 实验5：容错性
    print("\n--- 容错性（正确率随噪声等级变化）---")
    robustness = robustness_experiment()
    for m in METHODS:
        seq = " → ".join(f"{v*100:.0f}%" for v in robustness[m])
        print(f"  {METHOD_CN[m]:<8}: {seq}")

    # 混合推理的可解释输出示例
    print("\n--- 混合推理可解释输出示例（样本6：斩杀·疑有反制）---")
    decider = Decider()
    st = build_states()[5]
    d = decider.decide(st, "hybrid")
    print(f"  推荐动作: {d.action}")
    print(f"  理由: {d.reason}")
    print(f"  解释: {d.explain}")

    plot_results(accuracy, misrate, times, battle, robustness)
    if HAS_MPL:
        print("\n[图表已保存到 code/figures/]")
    else:
        print("\n[未安装 matplotlib，跳过画图；数值结果已输出]")


if __name__ == "__main__":
    main()
