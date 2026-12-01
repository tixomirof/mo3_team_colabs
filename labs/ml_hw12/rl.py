"""Учебный расчёт сигнала PPO и GRPO. Веса модели не обновляются."""

from __future__ import annotations

import numpy as np


def grpo(rewards):
    rewards = np.asarray(rewards, dtype=float)
    mean = float(rewards.mean())
    sigma = float(np.std(rewards, ddof=0))
    advantages = (rewards - mean) / (sigma + 1e-8)
    return {"rewards": rewards.tolist(), "mean": mean, "sigma": sigma, "advantages": advantages.tolist()}


def ppo_terminal(reward, value_before=0.3, value_after=0.0):
    """Последний шаг завершённой траектории: после завершения оценка критика равна 0.

    В учебном примере KL и нормализация не входят в формулу. Для цепочки шагов
    в Search-R1 используется GAE, здесь считается только A = r − V последнего шага.
    """
    return {
        "reward": reward,
        "value_before_finish": value_before,
        "value_after_finish": value_after,
        "advantage": reward - value_before,
    }


def exercise():
    return {
        "grpo_mixed": grpo([1, 1, 0, 0]),
        "grpo_zeros": grpo([0, 0, 0, 0]),
        "ppo_success": ppo_terminal(1),
        "ppo_failure": ppo_terminal(0),
    }
