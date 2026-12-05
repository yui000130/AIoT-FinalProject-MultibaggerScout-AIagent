"""
export_public.py －匯出「公開分析包」（2026-12-01，使用者同意；DESIGN 2.3 延伸「部署」）

用途：讓線上精簡版（public_app.py）也能做 AI 個股分析，但不公開 FinMind 原始數值。
  在本機用 agent.py 對最新一年（分析日為最新的 4 月底）的每檔評分樣本跑一次分析（不呼叫 LLM），只匯出「分析結果」：
    - 名次、評分家數、潛力等級、模型分數（3 位小數）、訓練期基準率、模型說明
    - 模型最看重的因素：SHAP 前 5 項的「推高／拉低」（不含數值）
    - 各特徵在當年全市場的位置：偏高／中間／偏低＋白話解讀（agent.feature_levels，不含數值）
    - 兩條領域規則是否觸發＋白話說明（不含特徵值與門檻值）
    - 相似案例：代號、名稱、特徵年、產業、成功或失敗（不含報酬與距離）
  不匯出：股價、財報、10 項特徵的數值、規則門檻、報酬、距離。

輸入：data/dataset.parquet、data/live_features.parquet、models/（與 agent.py 相同）
  （12-02 加入）高潛力股清單 public_site/data/public_screen.json：2018 起每年所有評分樣本的名次、等級、分數、產業、
    規模（市值在當年全市場前 20% 大型、後 20% 小型、其餘中型）、事後結果（只有結果已揭曉的年份：是／否／無法判定）；
    多倍股傾向：結果已揭曉的多倍股中位數相對全體是偏高、偏低或差不多（文字，不含數值），放在 public_pack 的 meta。
輸出：public_site/data/public_pack.json、public_site/data/public_screen.json（會上傳，供 public_site/public_app.py 讀取）
執行：python export_public.py（約 3 分鐘，不呼叫任何 API）；每年 build_dataset.py、train.py 重跑後再匯出一次
"""

import json
from pathlib import Path

import pandas as pd

import agent
import demo_pipeline as dp

OUT = dp.BASE / "public_site" / "data" / "public_pack.json"
SCREEN = dp.BASE / "public_site" / "data" / "public_screen.json"
FIRST_SCORED = 2018   # 最早可評分的分析日（DESIGN 5.6）
TOP_FACTORS = 5


def rule_plain(r):
    """規則結果 → 不含數字的白話說明。"""
    ev, on = r["evidence"], r["triggered"]
    if on is None:
        return "不適用（資料不足或該產業不適用）"
    if r["rule"] == "估值過高":
        if not on:
            return "未觸發：帳面/市值與本益比都不在訓練期最極端的 10%"
        why = []
        bm, bmt = ev.get("帳面/市值"), ev.get("帳面/市值 門檻（第 10 百分位）")
        pe, pet = ev.get("本益比"), ev.get("本益比 門檻（第 90 百分位）")
        if bm is not None and bmt is not None and bm <= bmt:
            why.append("股價相對淨值比訓練期九成的公司都貴")
        if pe is not None and pet is not None and pe > 0 and pe >= pet:
            why.append("股價相對獲利比訓練期九成的公司都貴")
        return "觸發：" + "、".join(why or ["估值落在訓練期最極端的 10%"])
    if r["rule"] == "盈餘品質紅旗":
        return ("觸發：獲利中還沒變成現金的部分（應計）比訓練期九成的公司都高" if on
                else "未觸發：獲利轉成現金的情況不在最差的 10%")
    return "觸發" if on else "未觸發"


def multibagger_tilts(year):
    """結果在分析日前已揭曉的多倍股，各特徵中位數相對全體是偏高、偏低或差不多（同 chat_app 雷達 ③：差距小於全體四分位距的 10% 視為差不多）。"""
    d = agent.labeled()
    t = dp.feature_date(year)
    pool = d[(pd.to_datetime(d["標記揭曉日"]) <= t) & d["y_main"].notna()]
    win = pool[pool["y_main"] == 1]
    out = {}
    for k in agent.NUMERIC:
        mw, ma = win[k].median(), pool[k].median()
        iqr = pool[k].quantile(0.75) - pool[k].quantile(0.25)
        out[k] = "差不多" if not (abs(mw - ma) >= 0.1 * iqr > 0) else ("偏高" if mw > ma else "偏低")
    return {"pool_years": [int(pool["特徵年"].min()), int(pool["特徵年"].max())], "n_winners": int(len(win)),
            "n_pool": int(len(pool)), "tilts": out}


def size_bucket(rank_pct):
    if pd.isna(rank_pct):
        return "不明"
    return "大型" if rank_pct >= 0.8 else ("小型" if rank_pct <= 0.2 else "中型")


def export_screen():
    """高潛力股清單：2018 起每年全部評分樣本（名次與 agent.score_year 相同）。"""
    df = agent.all_features()
    ranks = agent.year_ranks()
    lab = agent.labeled()[["代號", "特徵年", "y_main"]]
    max_lab = int(lab["特徵年"].max())
    rows = []
    for year in range(FIRST_SCORED, agent.LAST_YEAR + 1):
        res = agent.score_year(year)
        if res is None:
            continue
        sc = res[0]
        n = len(sc)
        g = sc.merge(df[df["特徵年"] == year][["代號", "產業"]], on="代號")
        g = g.merge(ranks[ranks["特徵年"] == year][["代號", "市值（億元）"]].rename(columns={"市值（億元）": "cap_rank"}),
                    on="代號", how="left")
        g = g.merge(lab[lab["特徵年"] == year][["代號", "y_main"]], on="代號", how="left")
        for _, r in g.sort_values("名次").iterrows():
            y = r["y_main"]
            outcome = None if year > max_lab else (   # 只有正式資料集有標記的年份（2013–2020）才有事後結果
                "無法判定" if pd.isna(y) else ("是" if int(y) == 1 else "否"))
            rows.append({"year": year, "rank": int(r["名次"]), "n": n, "stock_id": r["代號"], "name": r["名稱"],
                         "industry": r["產業"], "level": agent.potential_level(int(r["名次"]), n),
                         "score": round(float(r["score"]), 3), "size": size_bucket(r["cap_rank"]), "outcome": outcome})
    SCREEN.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print(f"已輸出 {SCREEN.relative_to(dp.BASE)}：{len(rows):,} 列（{FIRST_SCORED}–{agent.LAST_YEAR}），"
          f"{SCREEN.stat().st_size / 1e6:.1f} MB")


def export(year=None):
    year = year or agent.LAST_YEAR
    df = agent.all_features()
    ids = sorted(df.loc[df["特徵年"] == year, "代號"])
    out = []
    for i, sid in enumerate(ids, 1):
        r = agent.run_analysis(sid, year, use_llm=False)
        if r.get("status") == "clarify" or not r["score"].get("ok"):
            continue
        sc = r["score"]
        out.append({
            "stock_id": sid, "name": r["name"], "industry": r["features"]["industry"],
            "year": year, "as_of": r["as_of"],
            "rank": sc["rank"], "n": sc["n"], "level": sc["level"], "score": round(float(sc["score"]), 3),
            "base_rate": round(float(sc["base_rate"]), 3),
            "train_years": [int(sc["train_years"][0]), int(sc["train_years"][-1])], "tested": sc["tested"],
            "factors": [{"feature": s["feature"], "direction": "推高" if s["value"] > 0 else "拉低"}
                        for s in sc["shap"][:TOP_FACTORS]],
            "levels": agent.feature_levels(sid, year),
            "rules": [{"rule": x["rule"], "triggered": x["triggered"], "text": rule_plain(x)}
                      for x in r["rules"].get("rules", [])],
            "cases": [{"stock_id": c["stock_id"], "name": c["name"], "year": int(c["year"]), "industry": c["industry"],
                       "outcome": "成為多倍股" if c["y_main"] else "沒有成為多倍股"}
                      for c in (r["cases"].get("success") or []) + (r["cases"].get("failure") or [])],
        })
        if i % 100 == 0:
            print(f"{i}/{len(ids)}", flush=True)
    OUT.parent.mkdir(exist_ok=True)
    meta = {"year": year, "as_of": out[0]["as_of"] if out else None, "count": len(out),
            "exported": pd.Timestamp.now().strftime("%Y-%m-%d"),
            "note": "分析結果（名次、等級、分數、因素方向、規則是否觸發、相似案例），不含 FinMind 原始數值",
            "multibagger": multibagger_tilts(year),
            # 各特徵年的分析日（4 月最後交易日）：線上沒有股價可以換算，所以匯出時先算好
            "feature_dates": {str(y): str(dp.feature_date(y).date()) for y in range(agent.FIRST_YEAR, year + 1)}}
    OUT.write_text(json.dumps({"meta": meta, "stocks": out}, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"已輸出 {OUT.relative_to(dp.BASE)}：{len(out)} 檔，分析日 {meta['as_of']}，{OUT.stat().st_size / 1e6:.1f} MB")
    return out


def check_no_raw_numbers():
    """檢查公開分析包沒有特徵值、門檻、報酬等數字欄位（只允許名次、家數、分數、基準率、年份）。"""
    pack = json.loads(OUT.read_text(encoding="utf-8"))
    allowed_num = {"rank", "n", "score", "base_rate", "year"}
    for s in pack["stocks"]:
        for k, v in s.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                assert k in allowed_num, f"{s['stock_id']} 含不允許的數字欄位 {k}"
        for x in s["rules"]:
            assert not any(ch.isdigit() for ch in x["text"].replace("10%", "").replace("九成", "")), x["text"]
        assert all(set(c) == {"stock_id", "name", "year", "industry", "outcome"} for c in s["cases"])
        assert all(set(f) == {"feature", "direction"} for f in s["factors"])
    assert all(v in ("偏高", "偏低", "差不多") for v in pack["meta"]["multibagger"]["tilts"].values())
    screen = json.loads(SCREEN.read_text(encoding="utf-8"))
    keys = {"year", "rank", "n", "stock_id", "name", "industry", "level", "score", "size", "outcome"}
    assert all(set(r) == keys for r in screen), "清單含不允許的欄位"
    print(f"檢查通過：{len(pack['stocks'])} 檔都只有允許的欄位，規則說明不含數值；清單 {len(screen):,} 列只有允許的欄位")


if __name__ == "__main__":
    export()
    export_screen()
    check_no_raw_numbers()
