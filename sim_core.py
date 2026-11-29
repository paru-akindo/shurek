# sim_core.py
"""
玉龍幣シミュの計算コア（Streamlit 非依存）
元 main.py の定数・計算ロジックをそのまま移設したもの。
"""

from dataclasses import dataclass
from collections import defaultdict
from typing import Dict, Tuple, List, Optional
from datetime import datetime, timedelta, timezone
import math

# === 定数・テーブル定義 ===

upgrade_info = {
    "受付_A": [
        {"level": 1, "time": 45, "cost": 0},
        {"level": 2, "time": 40, "cost": 1000},
        {"level": 3, "time": 35, "cost": 8250},
        {"level": 4, "time": 30, "cost": 14700},
        {"level": 5, "time": 25, "cost": 19900},
        {"level": 6, "time": 20, "cost": 27600},
        {"level": 7, "time": 15, "cost": 40000},
        {"level": 8, "time": 10, "cost": 54000},    # 仮: 時間・費用とも推定
        {"level": 9, "time": 7.5, "cost": 69125},   # 仮: 時間は推定
        {"level": 10, "time": 5, "cost": 85200},    # 仮: 時間は推定
    ],
    "受付_B": [
        {"level": 1, "time": 30, "cost": 0},
        {"level": 2, "time": 15, "cost": 17250},
        {"level": 3, "time": 7.5, "cost": 44650},
    ],
    "計測_A": [
        {"level": 1, "cost": 0},
        {"level": 2, "cost": 1000},
        {"level": 3, "cost": 8250},
        {"level": 4, "cost": 14700},
        {"level": 5, "cost": 19900},
        {"level": 6, "cost": 27600},
        {"level": 7, "cost": 40000},
        {"level": 8, "cost": 54000},    # 仮: 推定
        {"level": 9, "cost": 69125},
        {"level": 10, "cost": 85200},
    ],
    "計測_B": [
        {"level": 1, "time": 30, "cost": 0},
        {"level": 2, "time": 15, "cost": 17250},
        {"level": 3, "time": 7.5, "cost": 44650},
    ],
    "教室_A": [
        {"level": 1, "cost": 0},
        {"level": 2, "cost": 1000},
        {"level": 3, "cost": 8250},
        {"level": 4, "cost": 14700},
        {"level": 5, "cost": 19900},
        {"level": 6, "cost": 27600},
        {"level": 7, "cost": 40000},
        {"level": 8, "cost": 54000},    # 仮: 推定
        {"level": 9, "cost": 69125},
        {"level": 10, "cost": 85200},
    ],
    "教室_B": [
        {"level": 1, "time": 60, "cost": 0},
        {"level": 2, "time": 30, "cost": 6900},
        {"level": 3, "time": 20, "cost": 11500},
        {"level": 4, "time": 15, "cost": 23000},
        {"level": 5, "time": 12, "cost": 31850},
        {"level": 6, "time": 10, "cost": 58800},
    ],
}

gym_A_levels = {
    1: ((2, 8), 0.15),
    2: ((7, 13), 0.20),
    3: ((12, 18), 0.25),
    4: ((15, 25), 0.30),
    5: ((22, 38), 0.35),
    6: ((37, 53), 0.40),
    7: ((52, 68), 0.45),
    8: ((65, 85), 0.50),
    9: ((82, 108), 0.55),
    10: ((104, 136), 0.60),   # 仮: 推定
}

class_A_levels = {
    1: (7, 13),
    2: (10, 20),
    3: (17, 33),
    4: (30, 50),
    5: (47, 74),
    6: (70, 100),
    7: (97, 133),
    8: (130, 170),
    9: (167, 213),
    10: (175, 295),
}

CLASS_MAX_LV = max(class_A_levels)

reward_table = [
    (0, 79, 2),
    (80, 139, 5),
    (140, 219, 10),
    (220, 339, 15),
    (340, 459, 20),
    (460, 479, 25),
    (480, 619, 35),
    (620, 819, 40),
    (820, 1039, 50),
    (1040, 10 ** 9, 60),   # 仮: 厨神の範囲は推定（1040以上）
]

reward_names = {
    2:  "料理初心者",
    5:  "見習い料理人",
    10: "入門料理人",
    15: "初級料理人",
    20: "中級料理人",
    25: "上級料理人",
    35: "超級料理人",
    40: "特級厨師",
    50: "主席厨師",
    60: "厨神",
}

code_to_part = {
    "1a": "受付_A", "1b": "受付_B",
    "2a": "計測_A", "2b": "計測_B",
    "3a": "教室_A1", "4a": "教室_A2", "5a": "教室_A3",
    "6a": "教室_A4", "7a": "教室_A5",
    "3b": "教室_B1", "4b": "教室_B2", "5b": "教室_B3",
    "6b": "教室_B4", "7b": "教室_B5",
}

# 推定（仮）の値。判明したら上の表を書き換えて、ここからも消す
PROVISIONAL_NOTES = [
    "教師（受付・腕前審査・教室）Lv8 の必要玉龍幣 54,000",
    "受付の教師 Lv8〜10 の処理時間 10 / 7.5 / 5 秒",
    "腕前審査の教師 Lv10 のポイント 104〜136・2倍確率 60%",
    "厨神（60）の範囲 1,040 以上",
    "教室の教師 Lv8〜10 のポイントは盛付の値を全教室に適用",
]

# 表示用ラベル
col_labels = ["受付", "腕前審査", "料理", "包丁", "製菓", "調理", "盛付"]
row_label_map = {"a": "教師", "b": "席"}
part_to_code = {v: k for k, v in code_to_part.items()}


def display_name(part: str) -> str:
    code = part_to_code.get(part)
    if code is None:
        return part
    return f"{col_labels[int(code[0]) - 1]}_{row_label_map[code[1]]}"


# === データモデル ===

@dataclass
class EvaluationParams:
    levels: Dict[str, int]
    risk_factor: float = 1.0


@dataclass
class EvaluationResult:
    total_level: int
    cycle_reward: float
    cycle_time: int
    coin_rate: float
    hourly_rate: float


# === PMF ヘルパー ===

def convolve_pmfs(p1: Dict[int, float], p2: Dict[int, float]) -> Dict[int, float]:
    res = defaultdict(float)
    for v1, pr1 in p1.items():
        for v2, pr2 in p2.items():
            res[v1 + v2] += pr1 * pr2
    return dict(res)


def pmf_uniform(a: int, b: int, n: int) -> Dict[int, float]:
    if n <= 0:
        return {0: 1.0}
    base = 1.0 / (b - a + 1)
    pmf = {x: base for x in range(a, b + 1)}
    for _ in range(1, n):
        pmf = convolve_pmfs(pmf, {x: base for x in range(a, b + 1)})
    return pmf


def merge_pmfs(pmfs: List[Dict[int, float]]) -> Dict[int, float]:
    res = {0: 1.0}
    for pmf in pmfs:
        res = convolve_pmfs(res, pmf)
    return res


# === 期待値・レート計算 ===

_expected_cache: Dict[Tuple[int, Tuple[int, ...]], float] = {}


def get_classroom_hist(levels: Dict[str, int]) -> Tuple[int, ...]:
    counts = {i: 0 for i in range(1, CLASS_MAX_LV + 1)}
    for i in range(1, 6):
        lvl = levels.get(f"教室_A{i}", 1)
        counts[lvl] += 1
    return tuple(counts[i] for i in range(1, CLASS_MAX_LV + 1))


def combine_classroom_distribution(hist: Tuple[int, ...]) -> Dict[int, float]:
    pmfs = []
    for lvl, count in enumerate(hist, start=1):
        if count > 0:
            a, b = class_A_levels[lvl]
            pmfs.append(pmf_uniform(a, b, count))
    return merge_pmfs(pmfs) if pmfs else {0: 1.0}


def _coin_for_points(pts: int) -> int:
    return next((c for low, high, c in reward_table if low <= pts <= high), 0)


def expected_cycle_reward_compressed(gym_level: int, class_hist: Tuple[int, ...]) -> float:
    key = (gym_level, class_hist)
    if key in _expected_cache:
        return _expected_cache[key]
    (gmin, gmax), p_double = gym_A_levels[gym_level]
    gym_pmf = {x: 1.0 / (gmax - gmin + 1) for x in range(gmin, gmax + 1)}
    class_pmf = combine_classroom_distribution(class_hist)
    total_pmf = convolve_pmfs(gym_pmf, class_pmf)
    exp_val = 0.0
    for pts, prob in total_pmf.items():
        exp_val += _coin_for_points(pts) * (1 + p_double) * prob
    _expected_cache[key] = exp_val
    return exp_val


def compute_cycle_time(levels: Dict[str, int]) -> int:
    times: List[float] = []
    for part in ["受付_A", "受付_B", "計測_B"]:
        t = next((it.get("time") for it in upgrade_info[part]
                  if it["level"] == levels.get(part, 1)), None)
        if t is not None:
            times.append(t)
    for i in range(1, 6):
        t = next((it.get("time") for it in upgrade_info["教室_B"]
                  if it["level"] == levels.get(f"教室_B{i}", 1)), None)
        if t is not None:
            times.append(t)
    return int(max(times)) if times else 60


def total_level(levels: Dict[str, int]) -> int:
    keys = (
        ["受付_A", "受付_B", "計測_A", "計測_B"] +
        [f"教室_A{i}" for i in range(1, 6)] +
        [f"教室_B{i}" for i in range(1, 6)]
    )
    return sum(levels.get(k, 1) for k in keys)


def reward_distribution(gym_level: int, class_hist: Tuple[int, ...]) -> Dict[int, float]:
    (gmin, gmax), p_double = gym_A_levels[gym_level]
    gym_pmf = {x: 1.0 / (gmax - gmin + 1) for x in range(gmin, gmax + 1)}
    class_pmf = combine_classroom_distribution(class_hist)
    total_pmf = convolve_pmfs(gym_pmf, class_pmf)
    dist: Dict[int, float] = defaultdict(float)
    for pts, prob in total_pmf.items():
        dist[_coin_for_points(pts)] += prob
    return dict(sorted(dist.items()))


def evaluate(params: EvaluationParams) -> EvaluationResult:
    lv = params.levels
    rf = params.risk_factor
    tot_lv = total_level(lv)
    cy_rew = expected_cycle_reward_compressed(lv.get("計測_A", 1), get_classroom_hist(lv))
    cy_time = compute_cycle_time(lv)
    coin_rt = cy_rew * rf / cy_time if cy_time > 0 else 0.0
    hourly_rt = coin_rt * 3600
    return EvaluationResult(
        total_level=tot_lv,
        cycle_reward=cy_rew,
        cycle_time=cy_time,
        coin_rate=coin_rt,
        hourly_rate=hourly_rt,
    )


def get_upgrade_cost(part: str, current_level: int) -> Optional[int]:
    if part.startswith("教室_A"):
        key = "教室_A"
    elif part.startswith("教室_B"):
        key = "教室_B"
    else:
        key = part
    info = upgrade_info.get(key, [])
    next_level = current_level + 1
    return next((it.get("cost") for it in info if it.get("level") == next_level), None)


def accumulate_minutes_ceiled(current_coins: int, needed_coins: int, coin_rate_per_sec: float) -> Optional[int]:
    deficit = needed_coins - current_coins
    if deficit <= 0:
        return 0
    if coin_rate_per_sec is None or coin_rate_per_sec <= 0:
        return None
    wait_seconds = deficit / coin_rate_per_sec
    return math.ceil(wait_seconds / 60)


# JST timezone
JST = timezone(timedelta(hours=9))


def arrival_time_from_minutes(minutes_ceiled: int) -> datetime:
    return datetime.now(timezone.utc).astimezone(JST) + timedelta(minutes=minutes_ceiled)
