# main.py
"""
陽泉酒場 玉龍幣シミュ（Streamlit 版・簡略入力）
- 学院のレベルは 2行(教師・席) x 7列 で入力
- 設定: 目標の強化回数 / 開始遅延 / リスク調整係数 / 作業禁止時間 / 課金(3か所)
- 結果: 同じ分に買う手を1まとめにして、変更前後の2行7列の表で表示（変わったセルに色）
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

import pandas as pd
import streamlit as st

from sim_core import (
    upgrade_info, code_to_part, col_labels, reward_names,
    EvaluationParams, evaluate, get_classroom_hist, reward_distribution,
    get_upgrade_cost, accumulate_minutes_ceiled, arrival_time_from_minutes,
    display_name, total_level, PROVISIONAL_NOTES,
)
from planner import EventConfig, optimize, expand_plan, simulate_schedule, rows_to_schedule

# === 固定値（画面には出さない） ===
START_MIN = 600                 # Day1 10:00
END_MIN = 4200                  # Day3 22:00
START_COINS = 159500.0 - 154200.0 - 5300.0 + 159500.0 - 159500.0  # 下で置き換え
START_COINS = 5300.0 + 154200.0  # 開始時の残高（0時のアイテム + 10時の分）
FREE_BONUS = {1440: 154200.0, 2040: 5300.0, 2880: 154200.0, 3480: 5300.0}
SHORT = ["受付", "審査", "料理", "包丁", "製菓", "調理", "盛付"]  # 列見出し（短縮）
DAY_MIN = 1440

DEFAULT_SCENARIOS = [(0, 0, 0), (50000, 50000, 50000), (100000, 100000, 100000), (200000, 200000, 200000)]
MILESTONES = [50, 56, 61, 65, 76, 87, 92]


def _max_level(part: str) -> int:
    key = "教室_A" if part.startswith("教室_A") else "教室_B" if part.startswith("教室_B") else part
    return max(it.get("level", 1) for it in upgrade_info[key])


def fmt_min(t: float) -> str:
    t = int(t)
    return f"Day{t // DAY_MIN + 1} {(t % DAY_MIN) // 60:02d}:{t % 60:02d}"


def levels_df(lv: Dict[str, int]) -> pd.DataFrame:
    rows = [[lv.get(code_to_part[f"{n}{r}"], 1) for n in range(1, 8)] for r in ("a", "b")]
    return pd.DataFrame(rows, index=["教師", "席"], columns=SHORT)


def make_cfg(extra_d1: float, extra_d2: float, extra_d3: float, fs: int, fe: int, t0: int) -> tuple:
    """収入イベントを組み立てて EventConfig と開始残高への加算額を返す。"""
    bonuses = dict(FREE_BONUS)
    # Day2・Day3 の 0:00 の課金（開始点より後のものだけ）
    if t0 < 1440:
        bonuses[1440] = bonuses.get(1440, 0.0) + extra_d2
    if t0 < 2880:
        bonuses[2880] = bonuses.get(2880, 0.0) + extra_d3
    cfg = EventConfig(start_min=START_MIN, end_min=END_MIN, bonuses=bonuses,
                      forbid_start_h=fs, forbid_end_h=fe)
    return cfg


@st.cache_data(show_spinner=False)
def run_plan(levels_items, coins, t0, bonuses_items, fs, fe, risk, mode, target, beam):
    levels = dict(levels_items)
    cfg = EventConfig(start_min=START_MIN, end_min=END_MIN, bonuses=dict(bonuses_items),
                      forbid_start_h=fs, forbid_end_h=fe)
    res = optimize(levels, coins, t0, cfg, risk=risk, mode=mode, target_upgrades=target, beam_width=beam)
    rows, final_lv = expand_plan(levels, res["sequence"], risk)
    sched = rows_to_schedule(rows)
    sim = simulate_schedule(sched, levels, coins, int(t0), cfg, risk,
                            target_total_level=(total_level(levels) + target) if mode == "target" else None)
    return res, rows, final_lv, sim


def prepare(origin: str, lvl: Dict[str, int], now_coins: float, now_day: int, now_h: int, now_m: int,
            late: int, paid: tuple, fs: int, fe: int):
    """開始点・残高・収入イベントを組み立てる。戻り値: (levels0, coins0, t0, bonuses) / エラー文字列"""
    d1, d2, d3 = paid
    bonuses = dict(FREE_BONUS)
    if origin == "start":
        levels0 = {p: 1 for p in code_to_part.values()}
        coins0 = START_COINS + d1
        t0 = START_MIN + late
        bonuses[1440] += d2
        bonuses[2880] += d3
    else:
        levels0 = dict(lvl)
        coins0 = float(now_coins)
        t0 = (now_day - 1) * DAY_MIN + now_h * 60 + now_m
        t0 = max(t0, START_MIN + late)
        if t0 >= END_MIN:
            return "入力した時刻がイベント終了後です。"
        # 課金: 入力時刻より後に来る分だけ加算（それより前は残高に含まれている想定）
        if t0 < 1440:
            bonuses[1440] += d2
        if t0 < 2880:
            bonuses[2880] += d3
    return levels0, coins0, t0, bonuses


# === タブ1: 現状評価 ===

def render_current(lvl, risk, part_choice, current_coins):
    st.markdown("#### 入力内容")
    st.table(levels_df(lvl))
    result = evaluate(EvaluationParams(levels=lvl, risk_factor=risk))
    st.markdown("## 評価結果")
    st.write(f"- 合計レベル: {result.total_level}")
    st.write(f"- 料理人あたり玉龍幣期待値: {result.cycle_reward:.2f}")
    st.write(f"- サイクルタイム: {result.cycle_time} 秒")
    st.write(f"- 1時間あたり玉龍幣期待値: {result.hourly_rate:.2f}")
    hist = get_classroom_hist(lvl)
    dist = reward_distribution(lvl.get("計測_A", 1), hist)
    st.markdown("## 料理人分布")
    st.table(pd.DataFrame({"確率(%)": [round(p * 100, 2) for p in dist.values()]},
                          index=[reward_names.get(c, str(c)) for c in dist.keys()]))
    st.markdown("## 次のレベルアップ試算")
    cur = lvl.get(part_choice, 1)
    cost = get_upgrade_cost(part_choice, cur)
    if cost is None:
        st.info("この部品はこれ以上レベルアップできません。")
        return
    st.write(f"- 次のレベルアップ必要玉龍幣: {cost}")
    mins = accumulate_minutes_ceiled(current_coins, cost, result.coin_rate)
    if mins is None:
        st.warning("現在の獲得速度では到達予定時刻を計算できません。")
        return
    st.write(f"- 到達予定時刻: {arrival_time_from_minutes(mins).strftime('%Y-%m-%d %H:%M')}")
    st.write(f"- 残り時間: {mins // 60}時間{mins % 60}分")
    nl = dict(lvl)
    nl[part_choice] = cur + 1
    nr = evaluate(EvaluationParams(levels=nl, risk_factor=risk))
    st.write(f"- レベルアップ後の1時間あたり期待値: {nr.hourly_rate:.2f}"
             f"（{nr.hourly_rate - result.hourly_rate:+.2f}）")


# === タブ2: 長期プラン ===

def group_rows(rows):
    """購入時刻が同じ分のものを1まとめにする。"""
    groups = []
    for r in rows:
        if groups and int(groups[-1]["t_min"]) == int(r["t_min"]):
            groups[-1]["items"].append(r)
        else:
            groups.append({"t_min": r["t_min"], "items": [r]})
    return groups


def styled_levels(before: Dict[str, int], after: Dict[str, int]):
    """変更後の表。変わったセルに色を付け、『2→3』と表示する。"""
    b = levels_df(before)
    a = levels_df(after)
    text = a.astype(str).copy()
    for r in a.index:
        for c in a.columns:
            if a.loc[r, c] != b.loc[r, c]:
                text.loc[r, c] = f"{b.loc[r, c]}→{a.loc[r, c]}"

    def color(_):
        return pd.DataFrame(
            [["background-color: #ffd54f; color: #000; font-weight: bold" if a.loc[r, c] != b.loc[r, c] else ""
              for c in a.columns] for r in a.index],
            index=a.index, columns=a.columns)

    return text.style.apply(color, axis=None)


def render_plan(lvl, risk, current_coins, cfgv):
    prep = prepare(cfgv["origin"], lvl, current_coins, cfgv["now_day"], cfgv["now_h"], cfgv["now_m"],
                   cfgv["late"], cfgv["paid"], cfgv["fs"], cfgv["fe"])
    if isinstance(prep, str):
        st.error(prep)
        return
    levels0, coins0, t0, bonuses = prep
    st.caption(f"計算開始: {fmt_min(t0)}（固定: Day1 10:00 開始〜Day3 22:00 終了）")

    cur_total = total_level(levels0)
    target = cfgv["target_upgrades"] if cfgv["mode"] == "target" else None
    with st.spinner("最適な強化順を探索中…（数秒〜数十秒）"):
        res, rows, final_lv, sim = run_plan(
            tuple(sorted(levels0.items())), coins0, t0, tuple(sorted(bonuses.items())),
            cfgv["fs"], cfgv["fe"], float(risk), cfgv["mode"], target, int(cfgv["beam"]))

    st.markdown("## 結果サマリー")
    c1, c2, c3 = st.columns(3)
    if cfgv["mode"] == "target":
        if res["reached"]:
            c1.metric(f"強化{target}回 到達", fmt_min(res["last_buy_min"]))
            left = END_MIN - res["last_buy_min"]
            c2.metric("終了までの余裕", f"{int(left // 60)}時間{int(left % 60)}分")
        else:
            c1.metric("到達できる回数", f"{res['upgrades']} 回（目標 {target} 回に届かず）")
            c2.metric("終了時の残高（見込み）", f"{res['final_coins_at_end']:,.0f}")
    else:
        c1.metric("終了までに上げられる回数", f"{res['upgrades']} 回")
        c2.metric("終了時の残高（見込み）", f"{res['final_coins_at_end']:,.0f}")
    c3.metric("最終の1時間あたり期待値", f"{res['final_rate_per_hour']:,.0f}")

    if not rows:
        st.info("この条件では買えるレベルアップがありません。")
        return

    st.markdown("## 強化手順（同じ分に買うものをまとめて表示）")
    st.caption("各まとめで、変更前（左）と変更後（右）の学院のレベルを示します。変わった所は色が付き「2→3」と表示されます。"
               "時刻は期待値からの目安です（作業禁止の時間は買いません）。")
    lv = dict(levels0)
    for gi, g in enumerate(group_rows(rows), start=1):
        items = g["items"]
        before = dict(lv)
        for r in items:
            lv[r["part"]] = r["to"]
        after = dict(lv)
        total_cost = sum(r["cost"] for r in items)
        rate_b = items[0]["rate_before_h"]
        rate_a = items[-1]["rate_after_h"]
        with st.container(border=True):
            st.markdown(f"**{gi}. {fmt_min(g['t_min'])}**　買う数 {len(items)}　必要 {total_cost:,}　"
                        f"購入後の残高 {int(round(items[-1]['coins_after'])):,}　"
                        f"1時間あたり期待値 {rate_b:,.0f}→{rate_a:,.0f}")
            cl, cr = st.columns(2)
            with cl:
                st.caption("変更前")
                st.table(levels_df(before))
            with cr:
                st.caption("変更後")
                st.table(styled_levels(before, after))

    st.markdown("#### シミュレーションでの検証（分単位）")
    if sim["reached_at"] is not None:
        st.write(f"同じ手順を分単位で実行: **{fmt_min(sim['reached_at'])} に合計Lv{sim['total_level']}**")
    else:
        st.write(f"同じ手順を分単位で実行: 終了時点で合計Lv{sim['total_level']}、残高 {sim['coins']:,.0f}")

    chart = pd.DataFrame(
        {"1時間あたり期待値": [rows[0]["rate_before_h"]] + [r["rate_after_h"] for r in rows]},
        index=[t0 / 60] + [r["t_min"] / 60 for r in rows])
    chart = chart[~chart.index.duplicated(keep="last")]
    chart.index.name = "Day1 0時からの経過時間(h)"
    st.markdown("#### 1時間あたり期待値の推移")
    st.line_chart(chart)


# === タブ3: 課金比較 ===

def render_compare(lvl, risk, current_coins, cfgv):
    st.markdown("## 課金シナリオ比較")
    st.caption("各シナリオで最適な強化順を別々に探索します（シナリオ数に比例して時間がかかります）。")
    out = []
    prog = st.progress(0.0)
    scenarios = cfgv["scenarios"]
    for i, paid in enumerate(scenarios):
        prep = prepare(cfgv["origin"], lvl, current_coins, cfgv["now_day"], cfgv["now_h"], cfgv["now_m"],
                       cfgv["late"], paid, cfgv["fs"], cfgv["fe"])
        if isinstance(prep, str):
            st.error(prep)
            return
        levels0, coins0, t0, bonuses = prep
        lv_items = tuple(sorted(levels0.items()))
        b_items = tuple(sorted(bonuses.items()))
        cur_total = total_level(levels0)
        dl, _, _, _ = run_plan(lv_items, coins0, t0, b_items, cfgv["fs"], cfgv["fe"], float(risk),
                               "deadline", None, int(cfgv["beam"]))
        n_max = dl["upgrades"]
        tgt = cfgv["target_upgrades"]
        if n_max < tgt:
            reach = "届かない"
        else:
            tr, _, _, _ = run_plan(lv_items, coins0, t0, b_items, cfgv["fs"], cfgv["fe"], float(risk),
                                   "target", tgt, int(cfgv["beam"]))
            reach = fmt_min(tr["last_buy_min"])
        done = (cur_total - 14) + n_max
        out.append({
            "課金(Day1 10時 / Day2 0時 / Day3 0時)": f"{paid[0]:,} / {paid[1]:,} / {paid[2]:,}",
            "終了までの最大回数": f"{done} 回",
            f"{tgt}回 到達": reach,
            "成就の節目": " / ".join(f"{m}{'✓' if done >= m else '✗'}" for m in MILESTONES),
            "最終の1時間あたり期待値": f"{dl['final_rate_per_hour']:,.0f}",
        })
        prog.progress((i + 1) / len(scenarios))
    st.dataframe(pd.DataFrame(out), use_container_width=True, hide_index=True)


# === 画面 ===

def main():
    st.set_page_config(page_title="陽泉酒場 玉龍幣シミュ", layout="wide")
    st.title("陽泉酒場 玉龍幣シミュ")
    st.caption("固定: Day1 10:00 開始〜Day3 22:00 終了 / 開始時の残高 159,500 / 行事任務・課金アイテム 154,200（Day2・Day3 の 0:00）と 10時の分 5,300")
    st.sidebar.warning("推定（仮）の値で計算している項目:\n\n" + "\n".join(f"- {n}" for n in PROVISIONAL_NOTES))

    st.markdown("### 学院のレベル")
    st.caption("今の教師と席のレベル（現状評価と「現在から」の計算に使います）")
    lvl_inputs: Dict[str, int] = {}
    head = st.columns([0.8] + [1] * 7)
    for i, name in enumerate(SHORT):
        head[i + 1].markdown(f"**{name}**")
    for r, row_name in (("a", "教師"), ("b", "席")):
        cols = st.columns([0.8] + [1] * 7)
        cols[0].markdown(f"**{row_name}**")
        for n in range(1, 8):
            part = code_to_part[f"{n}{r}"]
            lvl_inputs[part] = cols[n].selectbox(
                f"{SHORT[n - 1]}_{row_name}", options=list(range(1, _max_level(part) + 1)), index=0,
                key=f"lv_{n}{r}", label_visibility="collapsed", format_func=lambda v: f"Lv{v}")

    st.markdown("### 計算の設定")
    s1, s2, s3 = st.columns(3)
    target_upgrades = s1.number_input("目標の強化回数", min_value=1, max_value=92, value=50, step=1,
                                      help="50回 = 合計Lv64（全Lv1は合計14）")
    late = s2.number_input("開始遅延（分）", min_value=0, max_value=1440, value=0, step=1)
    risk = s3.slider("リスク調整係数（期待値に掛ける倍率。1.00=期待値どおり）", 0.95, 1.05, 1.00, 0.01)
    if risk < 1.0:
        st.caption("収入が期待より少なめの前提（安全側。到達は遅く見積もります）")
    elif risk > 1.0:
        st.caption("収入が期待より多めの前提（楽観的。到達は早く見積もります）")
    else:
        st.caption("期待値どおりに収入が入る前提（標準）")
    f1, f2, f3 = st.columns(3)
    fs = f1.number_input("作業禁止 開始（時）", min_value=0, max_value=23, value=1)
    fe = f2.number_input("作業禁止 終了（時）", min_value=0, max_value=23, value=7, help="開始と同じにすると禁止なし")
    beam = f3.select_slider("探索の精度（ビーム幅）", options=[50, 100, 200, 400], value=200,
                            help="大きいほど良い解が出やすいが遅い")

    mode_label = st.radio("目的", ["目標の強化回数に最短で到達", "終了までの回数を最大化"], horizontal=True)
    origin_label = st.radio("計算の開始点", ["イベント開始時から（全Lv1）", "現在から（上のレベル・今の残高）"], horizontal=True)
    now_coins, now_day, now_h, now_m = 0, 1, 10, 0
    if origin_label.startswith("現在"):
        n1, n2, n3, n4 = st.columns(4)
        now_coins = n1.number_input("今の残高", min_value=0, value=0, step=100)
        now_day = n2.number_input("今の日（Day）", min_value=1, max_value=3, value=1)
        now_h = n3.number_input("時", min_value=0, max_value=23, value=10)
        now_m = n4.number_input("分", min_value=0, max_value=59, value=0)

    st.markdown("### 課金で追加する玉龍幣（課金しない分はすでに含まれています）")
    p1, p2, p3 = st.columns(3)
    paid = (p1.number_input("Day1 10:00", min_value=0, value=0, step=1000),
            p2.number_input("Day2 0:00", min_value=0, value=0, step=1000),
            p3.number_input("Day3 0:00", min_value=0, value=0, step=1000))

    with st.expander("課金比較のシナリオ（最大4つ）"):
        scen_df = st.data_editor(
            pd.DataFrame(DEFAULT_SCENARIOS, columns=["Day1 10:00", "Day2 0:00", "Day3 0:00"]),
            num_rows="dynamic", key="scen", use_container_width=True)
        scenarios = [(int(r["Day1 10:00"]), int(r["Day2 0:00"]), int(r["Day3 0:00"]))
                     for _, r in scen_df.dropna().head(4).iterrows()] or [(0, 0, 0)]

    part_options = [code_to_part[f"{n}{r}"] for n in range(1, 8) for r in ("a", "b")]
    part_choice = st.selectbox("次に上げたい部品（現状評価タブ用）", options=part_options,
                               format_func=display_name)

    cfgv = {
        "origin": "start" if origin_label.startswith("イベント") else "now",
        "mode": "target" if mode_label.startswith("目標") else "deadline",
        "target_upgrades": int(target_upgrades), "late": int(late),
        "now_day": int(now_day), "now_h": int(now_h), "now_m": int(now_m),
        "paid": (float(paid[0]), float(paid[1]), float(paid[2])),
        "fs": int(fs), "fe": int(fe), "beam": beam,
        "scenarios": [(float(a), float(b), float(c)) for a, b, c in scenarios],
    }

    tab1, tab2, tab3 = st.tabs(["現状評価", "長期プラン", "課金比較"])
    with tab1:
        if st.button("評価する", key="go1", type="primary"):
            st.session_state["shown"] = "cur"
        if st.session_state.get("shown") == "cur":
            render_current(lvl_inputs, risk, part_choice, int(now_coins))
        else:
            st.info("上の条件を入れて、「評価する」を押してください。")
    with tab2:
        if st.button("計算する", key="go2", type="primary"):
            st.session_state["shown"] = "plan"
        if st.session_state.get("shown") == "plan":
            render_plan(lvl_inputs, risk, int(now_coins), cfgv)
        else:
            st.info("上の条件を入れて、「計算する」を押してください。")
    with tab3:
        if st.button("比較する", key="go3", type="primary"):
            st.session_state["shown"] = "cmp"
        if st.session_state.get("shown") == "cmp":
            render_compare(lvl_inputs, risk, int(now_coins), cfgv)
        else:
            st.info("上の条件とシナリオを入れて、「比較する」を押してください。")


if __name__ == "__main__":
    main()
