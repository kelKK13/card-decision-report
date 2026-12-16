# -*- coding: utf-8 -*-
"""论文补充分析：基线可行性回退后的主结果、消融与 λ 敏感性。

运行：
    python paper_analysis.py

说明：
- 主表使用修正后的纯规则/纯模糊基线：所有方法都只输出物理可执行动作。
- “去规则优先级”：保留规则先筛，但令 λ=0。
- “去规则筛选”：全部物理可执行动作进入评分，保留规则推荐优先级。
- 结果与论文表 5—表 7 对应；数值可能因机器负载在时延项上略有浮动。
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

from decider import Decider, can_play, score_of
from experiment import SAMPLES, build_states, robustness_experiment
from game_env import Action, GameState
from rule_reasoner import forward_chain

METHODS = ["rule", "bayes", "fuzzy", "hybrid"]
METHOD_CN = {"rule": "纯规则", "bayes": "纯贝叶斯", "fuzzy": "纯模糊", "hybrid": "混合推理"}

CONSERVATIVE = (Action.DEFEND, Action.HEAL, Action.KEEP)
N_CONSERVATIVE = sum(1 for _, _, e in SAMPLES if e in CONSERVATIVE)
N_NON_STRONG = sum(1 for _, _, e in SAMPLES if e != Action.STRONG_ATTACK)


def _hybrid_variant(state: GameState, lam: float, use_filter: bool, use_priority: bool) -> str:
    """在一个状态上运行混合方法的一个受控变体。"""
    decider = Decider()
    posterior, fuzzy_risk = decider._ctx(state)
    fr = forward_chain(state)

    if use_filter:
        candidates = [(a, pri) for a, pri in fr.candidates if can_play(state, a)]
    else:
        # 全部物理可执行动作；保留规则推荐优先级，但不剔除被规则排除的动作。
        candidates = [(a, fr.recommended.get(a, 0)) for a in Action.ALL if can_play(state, a)]

    best_action, best_score = Action.KEEP, float("-inf")
    for action, priority in candidates:
        score = score_of(state, action, posterior, fuzzy_risk)
        if use_priority:
            score += lam * priority / 100.0
        if score > best_score:
            best_score, best_action = score, action
    return best_action


def _score_predictions(predictions: Iterable[str]) -> Dict[str, float]:
    predictions = list(predictions)
    correct = sum(1 for (_, _, expected), predicted in zip(SAMPLES, predictions) if predicted == expected)
    high_risk = sum(
        1 for (_, _, expected), predicted in zip(SAMPLES, predictions)
        if expected in CONSERVATIVE and predicted == Action.STRONG_ATTACK
    )
    over_aggressive = sum(
        1 for (_, _, expected), predicted in zip(SAMPLES, predictions)
        if expected != Action.STRONG_ATTACK and predicted == Action.STRONG_ATTACK
    )
    return {
        "accuracy": correct / len(SAMPLES),
        "high_risk": high_risk / N_CONSERVATIVE,
        "over_aggressive": over_aggressive / N_NON_STRONG,
        "correct": correct,
        "high_risk_count": high_risk,
        "over_aggressive_count": over_aggressive,
    }


def main_results() -> Dict[str, Dict[str, float]]:
    decider = Decider()
    states = build_states()
    result = {}
    for method in METHODS:
        predictions = [decider.decide(state, method).action for state in states]
        result[method] = _score_predictions(predictions)
    return result


def ablation() -> Dict[str, Dict[str, float]]:
    states = build_states()
    variants = {
        "完整方法": (5.0, True, True),
        "去规则优先级": (0.0, True, True),
        "去规则筛选": (5.0, False, True),
        "纯规则": None,
        "纯贝叶斯": None,
    }
    out = {}
    decider = Decider()
    for name, config in variants.items():
        if config is None:
            method = "rule" if name == "纯规则" else "bayes"
            predictions = [decider.decide(state, method).action for state in states]
        else:
            lam, use_filter, use_priority = config
            predictions = [
                _hybrid_variant(state, lam, use_filter, use_priority) for state in states
            ]
        out[name] = _score_predictions(predictions)
    return out


def lambda_sensitivity() -> List[Tuple[float, Dict[str, float]]]:
    states = build_states()
    result = []
    for lam in (0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0):
        predictions = [
            _hybrid_variant(state, lam, True, True) for state in states
        ]
        result.append((lam, _score_predictions(predictions)))
    return result


def print_table(title: str, rows: Dict[str, Dict[str, float]]) -> None:
    print(f"\n{title}")
    print(f"{'方法':<12}{'正确/30':>8}{'正确率':>10}{'高风险误判':>12}{'过度进攻':>10}")
    for name, metrics in rows.items():
        print(
            f"{name:<12}{metrics['correct']:>8}/30"
            f"{metrics['accuracy']*100:>9.1f}%"
            f"{metrics['high_risk']*100:>11.1f}%"
            f"{metrics['over_aggressive']*100:>9.1f}%"
        )


def main() -> None:
    print("=" * 72)
    print("卡牌决策系统 · 论文补充分析（修正基线后）")
    print("=" * 72)
    print(f"样本数={len(SAMPLES)}，应保守样本={N_CONSERVATIVE}，非强攻标签样本={N_NON_STRONG}")

    print_table("主结果", main_results())
    print_table("消融", ablation())

    print("\nλ 敏感性（保留规则先筛）")
    print(f"{'λ':>5}{'正确率':>10}{'高风险误判':>12}{'过度进攻':>10}")
    for lam, metrics in lambda_sensitivity():
        print(
            f"{lam:>5.0f}"
            f"{metrics['accuracy']*100:>9.1f}%"
            f"{metrics['high_risk']*100:>11.1f}%"
            f"{metrics['over_aggressive']*100:>9.1f}%"
        )

    print("\n噪声鲁棒性（正确率，噪声等级 0—3）")
    robust = robustness_experiment()
    for method in METHODS:
        print(f"{METHOD_CN[method]:<8}" + " → ".join(f"{v*100:.1f}%" for v in robust[method]))


if __name__ == "__main__":
    main()
