# planner.py
"""
長期アップグレード計画の最適化（イベント日程対応・ビームサーチ）

時間の扱い（シミュレーションモードのソースに準拠）
------------------------------------------------
- 時刻は「Day1 0:00 からの経過分」で扱う。
  Day1 10:00 開始 = 600、Day3 22:00 終了 = 4200。
- 収入イベント（0時の行事任務・課金アイテム、10時の分など）は指定時刻に一括で加算。
  計算開始時点以前の分は「現在の残高」に含まれている前提。
- 作業禁止時間帯（例: 1〜7時）は購入しない（学院の収入は入り続ける）。
- 学院の収入は 期待値[玉龍幣/秒] × 60 を毎分加算（連続量として計算し、購入は分単位に切り上げ）。

探索
----
- 1 手 = 1 回のレベルアップ。買えるまで待ってから買う。
- 教師(教室_A1〜5)・席(教室_B1〜5)は計算上対称なので、ソート済みタプルで状態をまとめる。
- 各深さ（購入回数）ごとに有望な状態を beam_width 個残す。
- "deadline": 期限までの回数最大化（同数なら期限時点の残高が多い方）
- "target"  : 目標回数に最短到達。「期限モードで目標に届く最小の期限」を二分探索。
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import bisect
import heapq
import math

from sim_core import (
    upgrade_info, compute_cycle_time, expected_cycle_reward_compressed, CLASS_MAX_LV,
    get_classroom_hist, get_upgrade_cost, total_level,
)

MAX_LV = {k: max(it["level"] for it in v) for k, v in upgrade_info.items()}
INF = float("inf")

# 状態: (受付A, 受付B, 計測A, 計測B, 教師5(ソート), 席5(ソート))
State = Tuple[int, int, int, int, Tuple[int, ...], Tuple[int, ...]]
Move = Tuple[str, int]  # (種類, 上げる前のレベル)


# === イベント設定 ===

@dataclass
class EventConfig:
    start_min: int = 600                 # Day1 10:00
    end_min: int = 4200                  # Day3 22:00
    bonuses: Dict[int, float] = field(default_factory=lambda: {
        1440: 154200, 2040: 5300, 2880: 154200, 3480: 5300,
    })
    forbid_start_h: int = 1              # 作業禁止開始（時）
    forbid_end_h: int = 7                # 作業禁止終了（時）

    def __post_init__(self):
        self._bt = sorted(self.bonuses)
        self._bv = [self.bonuses[t] for t in self._bt]
        self._cum = [0.0]
        for v in self._bv:
            self._cum.append(self._cum[-1] + v)

    def allowed(self, t: float) -> bool:
        s, e = self.forbid_start_h, self.forbid_end_h
        if s == e:
            return True
        h = (int(t) % 1440) // 60
        forbidden = (s <= h < e) if s < e else (h >= s or h < e)
        return not forbidden

    def forbid_end_after(self, t: float) -> int:
        day = int(t) // 1440
        te = day * 1440 + self.forbid_end_h * 60
        if te <= t:
            te += 1440
        return te

    def next_bonus_after(self, t: float) -> Tuple[float, float]:
        i = bisect.bisect_right(self._bt, t)
        if i < len(self._bt):
            return self._bt[i], self._bv[i]
        return INF, 0.0

    def bonus_sum(self, t0: float, t1: float) -> float:
        """(t0, t1] の収入イベント合計"""
        i = bisect.bisect_right(self._bt, t0)
        j = bisect.bisect_right(self._bt, t1)
        return self._cum[j] - self._cum[i] if j > i else 0.0


def earliest_buy(cfg: EventConfig, t: float, coins: float, r_min: float, cost: float,
                 limit: float) -> Optional[Tuple[float, float]]:
    """
    時刻 t・残高 coins・学院収入 r_min[玉龍幣/分] から、cost を払える最も早い
    「購入可能な分」を返す。(購入時刻, 購入直前の残高)。limit を超えるなら None。
    """
    while True:
        if coins >= cost - 1e-9 and cfg.allowed(t):
            return (t, coins) if t <= limit else None
        if coins >= cost - 1e-9:
            t_aff = t
        elif r_min > 0:
            t_aff = math.ceil(t + (cost - coins) / r_min - 1e-9)
        else:
            t_aff = INF
        nb, bv = cfg.next_bonus_after(t)
        if nb <= t_aff:
            if nb > limit:
                return None
            coins += r_min * (nb - t) + bv
            t = nb
            continue
        if t_aff > limit:
            return None
        if cfg.allowed(t_aff):
            return t_aff, coins + r_min * (t_aff - t)
        # 禁止時間帯 → 明けるまで（途中に収入イベントがあればそこで一旦止まる）
        te = cfg.forbid_end_after(t_aff)
        coins += r_min * (t_aff - t)
        t = t_aff
        if nb < te:
            coins += r_min * (nb - t) + bv
            t = nb
        else:
            coins += r_min * (te - t)
            t = te


# === 状態と手 ===

def _cost(key: str, cur: int) -> Optional[int]:
    for it in upgrade_info[key]:
        if it["level"] == cur + 1:
            return it["cost"]
    return None


def state_from_levels(levels: Dict[str, int]) -> State:
    return (
        levels.get("受付_A", 1), levels.get("受付_B", 1),
        levels.get("計測_A", 1), levels.get("計測_B", 1),
        tuple(sorted(levels.get(f"教室_A{i}", 1) for i in range(1, 6))),
        tuple(sorted(levels.get(f"教室_B{i}", 1) for i in range(1, 6))),
    )


_rate_cache: Dict[Tuple[State, float], float] = {}


def coin_rate(state: State, risk: float) -> float:
    """玉龍幣/秒（evaluate / get_coin_rate と同じ式）"""
    key = (state, risk)
    r = _rate_cache.get(key)
    if r is not None:
        return r
    ra, rb, ga, gb, ca, cb = state
    hist = tuple(ca.count(l) for l in range(1, CLASS_MAX_LV + 1))
    lv = {"受付_A": ra, "受付_B": rb, "計測_B": gb}
    for i, l in enumerate(cb, start=1):
        lv[f"教室_B{i}"] = l
    ct = compute_cycle_time(lv)
    r = expected_cycle_reward_compressed(ga, hist) * risk / ct if ct > 0 else 0.0
    _rate_cache[key] = r
    return r


def moves_from(state: State) -> List[Tuple[Move, int, State]]:
    out = []
    for idx, key in enumerate(["受付_A", "受付_B", "計測_A", "計測_B"]):
        cur = state[idx]
        c = _cost(key, cur)
        if c is not None:
            nxt = list(state)
            nxt[idx] = cur + 1
            out.append(((key, cur), c, tuple(nxt)))
    for idx, key in ((4, "教室_A"), (5, "教室_B")):
        arr = state[idx]
        for l in sorted(set(arr)):
            c = _cost(key, l)
            if c is None:
                continue
            new = list(arr)
            new[max(j for j in range(5) if arr[j] == l)] = l + 1
            nxt = list(state)
            nxt[idx] = tuple(sorted(new))
            out.append(((key, l), c, tuple(nxt)))
    return out


def remaining_costs(state: State) -> List[int]:
    ra, rb, ga, gb, ca, cb = state
    cs = []
    for key, cur in (("受付_A", ra), ("受付_B", rb), ("計測_A", ga), ("計測_B", gb)):
        cs += [_cost(key, l) for l in range(cur, MAX_LV[key])]
    for key, arr in (("教室_A", ca), ("教室_B", cb)):
        for cur in arr:
            cs += [_cost(key, l) for l in range(cur, MAX_LV[key])]
    return sorted(cs)


def _greedy_count(budget: float, costs: List[int]) -> int:
    n = 0
    for c in costs:
        if c > budget:
            break
        budget -= c
        n += 1
    return n


@dataclass
class Node:
    state: State
    t: float
    coins: float
    hist: Optional[tuple]   # (move, t_buy, coins_after, parent)
    depth: int


# === 探索本体 ===

def _beam(levels, coins, t0, horizon, cfg, risk, beam_width, max_depth):
    start = state_from_levels(levels)
    goal = min(max_depth, len(remaining_costs(start)))

    def rmin(s):
        return coin_rate(s, risk) * 60.0

    def wealth(n: Node) -> float:
        return n.coins + rmin(n.state) * (horizon - n.t) + cfg.bonus_sum(n.t, horizon)

    def score(n: Node):
        w = wealth(n)
        return (-_greedy_count(w, remaining_costs(n.state)), -w)

    root = Node(start, float(t0), float(coins), None, 0)
    best = root
    frontier = [root]
    for depth in range(1, goal + 1):
        children: Dict[State, Node] = {}
        for nd in frontier:
            r = rmin(nd.state)
            for mv, c, nxt in moves_from(nd.state):
                res = earliest_buy(cfg, nd.t, nd.coins, r, c, horizon)
                if res is None:
                    continue
                tb, cb = res
                ch = Node(nxt, tb, cb - c, (mv, tb, cb - c, nd.hist), depth)
                old = children.get(nxt)
                if old is None:
                    children[nxt] = ch
                else:
                    # 同じ状態なら、遅い方の時刻にそろえた残高で比較
                    tt = max(tb, old.t)
                    rn = rmin(nxt)
                    v_new = ch.coins + rn * (tt - tb) + cfg.bonus_sum(tb, tt)
                    v_old = old.coins + rn * (tt - old.t) + cfg.bonus_sum(old.t, tt)
                    if v_new > v_old + 1e-6 or (abs(v_new - v_old) <= 1e-6 and tb < old.t):
                        children[nxt] = ch
        if not children:
            break
        frontier = heapq.nsmallest(beam_width, children.values(), key=score)
        best = max(frontier, key=wealth)
    return best, start


def _pack(best: Node, start: State, levels, coins, t0, horizon, cfg, risk):
    seq = []
    h = best.hist
    while h is not None:
        mv, tb, ca, h = h
        seq.append((mv, tb, ca))
    seq.reverse()
    r_end = coin_rate(best.state, risk) * 60
    end = cfg.end_min
    return {
        "start_state": start,
        "final_state": best.state,
        "upgrades": best.depth,
        "max_possible": len(remaining_costs(start)),
        "last_buy_min": best.t if seq else t0,
        "final_coins_at_end": best.coins + r_end * (end - best.t) + cfg.bonus_sum(best.t, end),
        "final_rate_per_hour": coin_rate(best.state, risk) * 3600,
        "sequence": seq,
    }


def optimize(levels: Dict[str, int], coins: float, t0: float, cfg: EventConfig,
             risk: float = 1.0, mode: str = "target", target_upgrades: Optional[int] = None,
             beam_width: int = 200) -> Dict:
    """
    levels : 計算開始時点のレベル
    coins  : 計算開始時点の残高（それ以前の収入イベント分を含む）
    t0     : 計算開始時刻（Day1 0:00 からの分）
    mode   : "target"（目標回数に最短）/ "deadline"（終了までの回数最大）
    """
    end = cfg.end_min
    if mode == "deadline":
        best, start = _beam(levels, coins, t0, end, cfg, risk, beam_width, 10 ** 6)
        out = _pack(best, start, levels, coins, t0, end, cfg, risk)
        out["reached"] = True
        return out

    goal = target_upgrades
    full, start = _beam(levels, coins, t0, end, cfg, risk, beam_width, goal)
    if full.depth < goal:
        out = _pack(full, start, levels, coins, t0, end, cfg, risk)
        out["reached"] = False
        return out
    lo, hi, best = t0, full.t, full
    while hi - lo > 1:
        mid = (lo + hi) // 2
        cand, _ = _beam(levels, coins, t0, mid, cfg, risk, beam_width, goal)
        if cand.depth >= goal:
            hi, best = cand.t, cand
        else:
            lo = mid
    out = _pack(best, start, levels, coins, t0, end, cfg, risk)
    out["reached"] = True
    return out


def expand_plan(levels: Dict[str, int], seq, risk: float):
    """抽象化された手を具体的な部品に戻す（同レベルの教室は 料理→包丁→製菓→調理→盛付 の順）"""
    lv = dict(levels)
    rows = []
    for (key, cur_l), tb, coins_after in seq:
        r_before = coin_rate(state_from_levels(lv), risk) * 3600
        if key in ("教室_A", "教室_B"):
            part = next(f"{key}{i}" for i in range(1, 6) if lv.get(f"{key}{i}", 1) == cur_l)
        else:
            part = key
        lv[part] = cur_l + 1
        rows.append({
            "part": part, "from": cur_l, "to": cur_l + 1, "cost": _cost(key, cur_l),
            "t_min": tb, "coins_after": coins_after,
            "rate_before_h": r_before,
            "rate_after_h": coin_rate(state_from_levels(lv), risk) * 3600,
        })
    return rows, lv


def rows_to_schedule(rows) -> List[Tuple[str, int]]:
    """強化手順を (部品, 目標レベル) のリストに（同じ部品が連続する場合はまとめる）"""
    sched: List[Tuple[str, int]] = []
    for r in rows:
        if sched and sched[-1][0] == r["part"]:
            sched[-1] = (r["part"], r["to"])
        else:
            sched.append((r["part"], r["to"]))
    return sched


# === シミュレーションモードの再現（検証用・分単位） ===

def simulate_schedule(schedule: List[Tuple[str, int]], levels0: Dict[str, int], coins0: float,
                      t0: int, cfg: EventConfig, risk: float = 1.0,
                      target_total_level: Optional[int] = None):
    """
    シミュレーションモードのループと同じ手順で、指示リストを分単位で実行する。
    毎分: 収入イベント加算 → 学院収入(毎秒期待値×60)加算 → 禁止時間外なら指示順に購入。
    """
    levels = dict(levels0)
    coins = float(coins0)
    t = int(t0)
    idx = 0
    log = []
    reached_at = None
    while t <= cfg.end_min:
        if t in cfg.bonuses and t > t0:
            coins += cfg.bonuses[t]
        coins += coin_rate(state_from_levels(levels), risk) * 60
        if cfg.allowed(t):
            while idx < len(schedule):
                part, tgt = schedule[idx]
                if levels.get(part, 1) >= tgt:
                    idx += 1
                    continue
                cost = get_upgrade_cost(part, levels.get(part, 1))
                if cost is None:
                    idx += 1
                    continue
                if coins >= cost:
                    coins -= cost
                    levels[part] = levels.get(part, 1) + 1
                    log.append((t, part, levels[part], cost))
                    if levels[part] >= tgt:
                        idx += 1
                else:
                    break
        if target_total_level is not None and total_level(levels) >= target_total_level:
            reached_at = t
            break
        t += 1
    return {"levels": levels, "coins": coins, "log": log, "reached_at": reached_at,
            "total_level": total_level(levels)}
