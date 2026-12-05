"""
agent.py －LLM Agent（個股分析與追問）

核心原則：數字一律由程式與模型計算，LLM 只負責規劃與解釋；
報告中的數字會自動與工具輸出核對，不一致就重寫（最多 3 次，失敗則改用模板報告）。
範圍：只做個股分析與追問；全市場篩選為延伸，不實作（DESIGN 2.3）。

流程見 DESIGN.md 第 8 節 Algorithm 1、工具規格見 3.1。實驗 E4（Agent vs 直接 LLM）在 evaluate.py 的 run_e4。

已完成（2026-11-24，不使用 LLM 的工具；每個數字都記一筆 evidence）：
  resolve_feature_year：請求日期 → 分析日 t（最近一個已過的 4 月底特徵日）
  get_features ：10 項特徵＋產業、規則輸入，附計算口徑、來源與缺值原因
  score_model  ：模型分數、當年全市場名次與潛力等級、SHAP、訓練期基準率（DESIGN 5.6、第 6 節）
  find_cases   ：kNN 相似案例，只用特徵年 ≤ t − 5 的已揭曉樣本（DESIGN 第 6 節、5.5 第 6、10 條）
  check_rules  ：2 條領域規則，門檻只用訓練特徵年（rules.py、DESIGN 第 7 節）
LLM 部分（2026-11-24，模型 gemini-3.5-flash-lite、temperature 0，DESIGN 第 6 節 LLM 設定）：
  plan          ：LLM 只判斷意圖（analyze／follow_up／clarify）與白名單內的工具；代號、日期由程式解析
  run_analysis  ：Algorithm 1 第 05～16 行；工具依固定順序執行，最多 12 次工具呼叫
  verify_report ：核對代號、分析日、潛力等級、必要欄位、每個數字（須引用證據且在顯示位數下相等）、日期與年份
  template_report：LLM 三輪未通過或無法使用時由程式產生；t < 2018 時輸出不評分的限制版報告
  follow_up     ：用上一份報告的證據與固定的方法說明（knowledge/methodology.md，2026-12-01）回答，同樣核對，最多 3 輪
  LLM 回應快取在 cache/llm/；金鑰只從環境變數或 .env 讀取，不印出、不寫入
  （線上精簡版的訪客可輸入自己的金鑰：set_session_key，只存在該次執行的記憶體）

輸入：股票代號、請求日期；data/dataset.parquet、data/live_features.parquet、models/（train.py）
輸出：各工具回傳 dict；EvidenceLog 收集 evidence_id、stock_id、as_of、field、value、unit、source
執行方式：由 app.py 呼叫（analyze(查詢, request_date, session)）；
          自我檢查 python agent.py（2018–2020 分數與 train.py 一致、kNN 時間限制、模板報告與核對器；不呼叫 LLM）
"""

import hashlib
import json
import math
import os
import re
import sys
import threading
import time
from decimal import ROUND_HALF_UP, Decimal
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
import requests

import demo_pipeline as dp
import rules
import train

DATASET = train.DATASET
LIVE_DATASET = train.LIVE_DATASET
FIRST_YEAR, LAST_YEAR = 2013, max(train.LIVE_YEARS)
HIGH_PCT, MID_PCT = 0.05, 0.20        # 潛力等級切點：當年全市場前 5% 高、5%～20% 中（DESIGN 第 6 節）
K_CASES = 3                           # 成功、失敗案例各取 3 筆（DESIGN 第 6 節）
RANK_FILL = 0.5                       # kNN 缺值填排名中位數
MAX_TOOL_CALLS = 12
HISTORY_YEARS = 5                     # 追問工具 feature_history：最近 5 個特徵年
MAX_REWRITE = 3

LLM_MODEL = "gemini-3.5-flash-lite"   # 固定版本（DESIGN 第 6 節 LLM 設定），temperature = 0
PROMPT_VERSION = "2026-11-24 v3"   # v3：key_figures、規則 triggered、案例距離列為證據
LLM_CACHE = dp.BASE / "cache" / "llm"
LLM_MAX_WAITS = 10                    # 429 最多等待重試次數
LLM_BACKOFF = (10, 30, 60)            # 5xx／連線錯誤的等待秒數
REQUIRED_FIELDS = ("summary", "rules", "uncertainty", "key_figures")
KEY_FIELDS = list(train.NUMERIC_FEATURES) + [rules.ACCRUAL]     # key_figures 必填的 11 項（E4 答案表同欄位）
STATE = {True: "觸發", False: "未觸發", None: "不適用"}
MISSING_WORDS = (None, "", "缺值", "不適用", "null", "無")

NUMERIC = list(train.NUMERIC_FEATURES)          # 10 項數值特徵（中文欄名）
ACCRUAL = rules.ACCRUAL
UNITS = {"市值（億元）": "億元", "本益比": "倍", "營業現金流/淨利": "倍"}   # 其餘為比率（小數）


# ───────────── 證據紀錄 ─────────────
class EvidenceLog:
    """收集工具輸出的每個數字，供報告引用與核對（DESIGN 3.1）。"""

    def __init__(self):
        self.items = []

    def add(self, stock_id, as_of, field, value, unit, source):
        eid = f"E{len(self.items) + 1:03d}"
        v = None if value is None or (isinstance(value, float) and math.isnan(value)) else value
        self.items.append({"evidence_id": eid, "stock_id": stock_id, "as_of": str(as_of),
                           "field": field, "value": v, "unit": unit, "source": source})
        return eid

    def frame(self):
        return pd.DataFrame(self.items)


def unit_of(field):
    return UNITS.get(field, "比率")


# ───────────── 資料 ─────────────
@lru_cache(maxsize=None)
def labeled():
    """2013–2020 正式資料集（含標記）。"""
    if not DATASET.exists():
        sys.exit(f"找不到 {DATASET}，請先執行 python build_dataset.py")
    return pd.read_parquet(DATASET)


@lru_cache(maxsize=None)
def all_features():
    """2013–2026 每年評分樣本的特徵（2013–2020 來自正式資料集，2021–2026 來自 live_features）。"""
    if not LIVE_DATASET.exists():
        sys.exit(f"找不到 {LIVE_DATASET}，請先執行 python build_dataset.py")
    live = pd.read_parquet(LIVE_DATASET)
    cols = list(live.columns)
    df = pd.concat([labeled()[cols], live], ignore_index=True)
    assert not df.duplicated(["代號", "特徵年"]).any(), "同一公司同一特徵年重複"
    return df


@lru_cache(maxsize=None)
def year_ranks():
    """各特徵年內的百分位排名（同 train.rank_by_year；只用同年特徵，不用標記）。"""
    df = all_features()
    return train.rank_by_year(df).set_axis(NUMERIC, axis=1).assign(代號=df["代號"], 特徵年=df["特徵年"])


def resolve_feature_year(request_date):
    """請求日期 → 分析日 t：最近一個已過（含當天）的 4 月底特徵日（Algorithm 1 第 02 行）。

    回傳 (特徵年, 特徵日)；早於 2013 年特徵日或資料範圍外回傳 (None, 原因)。
    """
    d = pd.Timestamp(request_date)
    if d.year > LAST_YEAR:
        year = LAST_YEAR
    elif d.year < FIRST_YEAR:
        year = d.year
    else:
        year = d.year if d >= dp.feature_date(d.year) else d.year - 1
    if year < FIRST_YEAR:
        return None, f"最早的分析日是 {dp.feature_date(FIRST_YEAR):%Y-%m-%d}"
    return year, dp.feature_date(year)


def find_row(stock_id, year):
    df = all_features()
    r = df[(df["代號"] == stock_id) & (df["特徵年"] == year)]
    return r.iloc[0] if len(r) else None


# ───────────── 工具 ─────────────
def get_features(stock_id, year, log):
    """10 項特徵＋產業與規則輸入；不在當年評分樣本中（未上市滿一年、興櫃、流動性最低 10%、已下市）時回傳 ok=False。"""
    row = find_row(stock_id, year)
    t = dp.feature_date(year)
    if row is None:
        return {"ok": False, "stock_id": stock_id, "year": year, "as_of": t.date(),
                "reason": f"{stock_id} 不在 {year} 年的評分樣本中（未上市滿一年、仍在興櫃、流動性最低 10% 或已下市）"}
    detail = dp.compute_features(stock_id, year)       # 計算口徑與來源；值必須與資料集一致
    feats = {}
    for k in NUMERIC:
        v = None if pd.isna(row[k]) else float(row[k])
        d = detail[k]
        assert (v is None) == (d["value"] is None or pd.isna(d["value"])), f"{stock_id} {year} {k} 缺值狀態不一致"
        assert v is None or np.isclose(v, d["value"], rtol=1e-9), f"{stock_id} {year} {k} 與資料集不一致"
        src = f"{d['source']}；{d['formula']}"
        feats[k] = {"value": v, "unit": unit_of(k), "source": src, "missing": d["missing"],
                    "evidence_id": log.add(stock_id, t.date(), k, v, unit_of(k), src)}
    acc = None if pd.isna(row[ACCRUAL]) else float(row[ACCRUAL])
    acc_src = f"前一年度（{year - 1}）合併淨利 − 營業現金流，÷ 平均總資產（Sloan 1996 口徑）"
    feats[ACCRUAL] = {"value": acc, "unit": "比率", "source": acc_src, "missing": row["應計說明"] or "",
                      "evidence_id": log.add(stock_id, t.date(), ACCRUAL, acc, "比率", acc_src)}
    return {"ok": True, "stock_id": stock_id, "name": row["名稱"], "industry": row["產業"], "year": year,
            "as_of": t.date(), "features": feats, "missing_count": int(row["缺值數"])}


def compare_industry(stock_id, year, log):
    """同產業比較：分析當年（特徵年 year）同產業評分樣本各特徵的中位數，與本股在同業的名次（由高到低）。
    只用當年特徵日的特徵（DESIGN 5.5），不用標記與報酬。"""
    t = dp.feature_date(year)
    df = all_features()
    me = df[(df["代號"] == stock_id) & (df["特徵年"] == year)]
    if me.empty:
        return {"ok": False, "reason": f"{stock_id} 不在 {year} 年的評分樣本中"}
    ind = me["產業"].iloc[0]
    g = df[(df["特徵年"] == year) & (df["產業"] == ind)]
    src = f"{year} 年評分樣本中產業為「{ind}」的公司（同特徵日 {t.date()}）"
    out = {"ok": True, "industry": ind, "n": len(g),
           "n_evidence_id": log.add(stock_id, t.date(), "同產業家數", len(g), "家", src), "features": {}}
    for k in NUMERIC:
        v = me[k].iloc[0]
        col = g[k].dropna()
        med = float(col.median()) if len(col) else None
        rank = int((col > v).sum()) + 1 if pd.notna(v) and len(col) else None
        out["features"][k] = {
            "median": med, "rank": rank, "n_valid": len(col),
            "median_evidence_id": log.add(stock_id, t.date(), f"同業中位數：{k}", med, unit_of(k), src),
            "rank_evidence_id": log.add(stock_id, t.date(), f"同業名次（由高到低）：{k}", rank, "名",
                                        f"{src}；有值的 {len(col)} 家依 {k} 由高到低排序"),
        }
    return out


def feature_history(stock_id, year, log, n_years=HISTORY_YEARS):
    """歷年趨勢：本股最近 n_years 個特徵年（≤ 分析年）的 10 項特徵；每年都只用當年特徵日以前的資料。"""
    df = all_features()
    h = df[(df["代號"] == stock_id) & (df["特徵年"] <= year)].sort_values("特徵年").tail(n_years)
    if h.empty:
        return {"ok": False, "reason": f"{stock_id} 在 {year} 年以前沒有評分樣本"}
    out = {"ok": True, "years": [int(y) for y in h["特徵年"]], "rows": []}
    for _, r in h.iterrows():
        y = int(r["特徵年"])
        ty = dp.feature_date(y)
        src = (f"特徵年 {y}（特徵日 {ty.date()}）：財務特徵取 {y - 1} 年度年報與月營收，"
               f"過去 12 個月含息報酬為 {y - 1}-04～{y}-04")
        out["rows"].append({"year": y, "as_of": str(ty.date()), "features": {
            k: {"value": None if pd.isna(r[k]) else float(r[k]),
                "evidence_id": log.add(stock_id, ty.date(), f"特徵年 {y}（{y - 1} 年度財報）{k}",
                                       None if pd.isna(r[k]) else float(r[k]), unit_of(k), src)} for k in NUMERIC}})
    return out


def model_info(year):
    """分析日 t 使用的模型（DESIGN 5.6）：t < 2018 不評分；2018–2020 用第 1～3 輪；2021–2026 用上線版。"""
    years = train.train_years_for(year)
    if not years:
        return None
    rounds = {f["test"]: n for n, f in enumerate(train.FOLDS, start=1)}
    if year in rounds:
        path, tested = train.MODEL_DIR / f"lgbm_round{rounds[year]}.joblib", "有 walk-forward 測試結果"
    else:
        path, tested = train.MODEL_DIR / f"lgbm_live{year}.joblib", "此模型尚無測試結果"
    tr = labeled()[labeled()["特徵年"].isin(years) & labeled()[train.TARGET].notna()]
    assert (pd.to_datetime(tr["標記揭曉日"]) <= dp.feature_date(year)).all(), "訓練標記在分析日之後才揭曉"
    return {"path": path, "train_years": years, "tested": tested, "categories": train.industry_categories(tr),
            "base_rate": float(tr[train.TARGET].astype(int).mean()), "train_n": len(tr)}


@lru_cache(maxsize=None)
def score_year(year):
    """同一模型對 t 當年全部評分樣本打分數，回傳 (分數表, SHAP 表, 模型資訊)；不評分時回傳 None。"""
    info = model_info(year)
    if info is None:
        return None
    model = joblib.load(info["path"])
    rows = all_features()[all_features()["特徵年"] == year]
    X = train.to_model_frame(rows, info["categories"])
    scores = rows[["代號", "名稱"]].copy()
    scores["score"] = model.predict_proba(X)[:, 1]
    order = scores.sort_values(["score", "代號"], ascending=[False, True])
    scores["名次"] = pd.Series(range(1, len(order) + 1), index=order.index)
    contrib = model.predict(X, pred_contrib=True)[:, :-1]    # 同 evaluate.py：最後一欄是基準值
    shap = pd.DataFrame(contrib, columns=train.FEATURE_COLS, index=X.index)
    return scores, shap, info


def potential_level(rank, n):
    """當年全市場名次 → 潛力等級（前 5% 高、5%～20% 中、其餘低）。"""
    pct = rank / n
    return "高" if pct <= HIGH_PCT else ("中" if pct <= MID_PCT else "低")


def score_model(stock_id, year, log):
    """模型分數、名次、潛力等級、SHAP 與基準率；t < 2018 或不在樣本中時 ok=False。"""
    t = dp.feature_date(year)
    res = score_year(year)
    if res is None:
        return {"ok": False, "reason": f"{year} 年沒有已揭曉的訓練標記（最早可評分的分析日為 2018 年 4 月底），不評分"}
    scores, shap, info = res
    hit = scores[scores["代號"] == stock_id]
    if hit.empty:
        return {"ok": False, "reason": f"{stock_id} 不在 {year} 年的評分樣本中"}
    i = hit.index[0]
    n, rank, score = len(scores), int(hit.at[i, "名次"]), float(hit.at[i, "score"])
    level = potential_level(rank, n)
    names = {v: k for k, v in {**train.NUMERIC_FEATURES, **train.CATEGORY_FEATURE}.items()}
    sh = shap.loc[i].rename(index=names).sort_values(key=lambda s: -s.abs())
    src_model = f"LightGBM（訓練特徵年 {info['train_years'][0]}–{info['train_years'][-1]}；{info['tested']}）"
    out = {"ok": True, "as_of": t.date(), "tested": info["tested"], "train_years": info["train_years"],
           "score": score, "rank": rank, "n": n, "level": level, "base_rate": info["base_rate"],
           "shap": [{"feature": f, "value": float(v),
                     "evidence_id": log.add(stock_id, t.date(), f"SHAP：{f}", float(v), "log-odds 貢獻",
                                            f"{src_model} pred_contrib")} for f, v in sh.items()]}
    out["evidence_id"] = {
        "score": log.add(stock_id, t.date(), "模型分數", score, "模型分數（未校準，不是機率）", src_model),
        "rank": log.add(stock_id, t.date(), "當年名次", rank, "名", f"{year} 年評分樣本 {n} 家依模型分數排序"),
        "n": log.add(stock_id, t.date(), "當年評分家數", n, "家", f"{year} 年評分樣本（上市滿一年、流動性過濾後）"),
        "level": log.add(stock_id, t.date(), "潛力等級", level, "等級", "當年名次前 5% 高、5%～20% 中、其餘低"),
        "base_rate": log.add(stock_id, t.date(), "基準率", info["base_rate"], "比率",
                             f"訓練特徵年主要標記正例率（{info['train_n']} 筆可判定）"),
    }
    return out


def find_cases(stock_id, year, log, k=K_CASES):
    """kNN：特徵年 ≤ t − 5、y_main 可判定、排除同公司；排名空間歐氏距離，成功與失敗各取 k 筆。"""
    t = dp.feature_date(year)
    ranks = year_ranks()
    me = ranks[(ranks["代號"] == stock_id) & (ranks["特徵年"] == year)]
    if me.empty:
        return {"ok": False, "reason": f"{stock_id} 不在 {year} 年的評分樣本中", "success": [], "failure": []}
    lab = labeled()
    pool = lab[(lab["特徵年"] <= year - train.HORIZON_YEARS) & lab[train.TARGET].notna() & (lab["代號"] != stock_id)]
    if pool.empty:
        return {"ok": True, "success": [], "failure": [], "note": "此時點尚無已揭曉的歷史案例"}
    assert (pd.to_datetime(pool["標記揭曉日"]) <= t).all(), "案例標記在分析日之後才揭曉"
    me_vec = me[NUMERIC].iloc[0]
    my_filled = int(me_vec.isna().sum())
    key = ranks.set_index(["代號", "特徵年"])[NUMERIC]
    pv = key.loc[list(zip(pool["代號"], pool["特徵年"]))]
    dist = np.sqrt(((pv.fillna(RANK_FILL).to_numpy() - me_vec.fillna(RANK_FILL).to_numpy()) ** 2).sum(axis=1))
    pool = pool.assign(距離=dist, 填補數=pv.isna().sum(axis=1).to_numpy())

    def pick(label):
        g = pool[pool[train.TARGET] == label].sort_values(["距離", "代號"]).head(k)
        cases = []
        for _, r in g.iterrows():
            ret = None if pd.isna(r["5 年含息報酬"]) else float(r["5 年含息報酬"])
            src = f"{r['代號']} {int(r['特徵年'])} 年特徵日 → 5 年後（標記揭曉日 {r['標記揭曉日']}）"
            cases.append({"stock_id": r["代號"], "name": r["名稱"], "industry": r["產業"], "year": int(r["特徵年"]),
                          "distance": float(r["距離"]), "filled": int(r["填補數"]), "return_5y": ret,
                          "return_status": r["報酬狀態"], "y_main": int(r[train.TARGET]),
                          "evidence_id": log.add(r["代號"], r["特徵日"], "5 年含息報酬", ret, "比率", src),
                          "distance_evidence_id": log.add(r["代號"], r["特徵日"], "相似度距離", float(r["距離"]), "距離",
                                                          "kNN：10 項特徵當年百分位排名的歐氏距離")})
        return cases

    return {"ok": True, "success": pick(1), "failure": pick(0), "my_filled": my_filled,
            "pool_years": sorted(int(y) for y in pool["特徵年"].unique()), "pool_n": len(pool)}


def check_rules(stock_id, year, log, features=None):
    """2 條領域規則；門檻只用訓練特徵年（2013 ～ min(t − 5, 2020)），沒有時改用當年全市場特徵分布。"""
    t = dp.feature_date(year)
    row = find_row(stock_id, year)
    if row is None:
        return {"ok": False, "reason": f"{stock_id} 不在 {year} 年的評分樣本中"}
    years = train.train_years_for(year)
    if years:
        th_rows, th_src = labeled()[labeled()["特徵年"].isin(years)], f"訓練特徵年 {years[0]}–{years[-1]} 的特徵分布"
    else:
        th_rows, th_src = all_features()[all_features()["特徵年"] == year], f"{year} 年當年全市場特徵分布（尚無已揭曉樣本）"
    th = rules.compute_thresholds(th_rows)
    results = rules.run_all_rules(row, th)
    for r in results:
        r["threshold_source"] = th_src
        r["evidence_id"] = {k: log.add(stock_id, t.date(), f"{r['rule']}：{k}", v,
                                       "倍" if "本益比" in k else "比率", f"rules.py；門檻來源：{th_src}")
                            for k, v in r["evidence"].items()}
    return {"ok": True, "rules": results, "threshold_source": th_src}


# ───────────── LLM 呼叫（Gemini REST，快取） ─────────────
LLM_GUARD = None   # 呼叫 Gemini API 前執行的檢查（public_app.py 設定每日上限）；預設不啟用，E4 與本機行為不變
_SESSION = threading.local()   # 線上版訪客自己的金鑰（2026-12-05 使用者要求）；每個執行緒各自一份，不會被其他訪客用到


class LLMError(RuntimeError):
    """LLM 無法使用（金鑰錯誤、每日額度用完、連續失敗）；呼叫端改用模板報告或停止。"""


def set_session_key(key):
    """public_app.py 每次執行開頭呼叫：設定（或用 None 清除）這次執行要用的訪客金鑰。只存在記憶體，不印出、不寫入。"""
    _SESSION.key = (key or "").strip() or None


def using_session_key():
    return getattr(_SESSION, "key", None) is not None


def _api_key():
    """優先用訪客自己的金鑰，否則只從環境變數或 .env 讀取；不印出、不寫入任何檔案或 log。"""
    if using_session_key():
        return _SESSION.key
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    env = dp.BASE / ".env"
    if not key and env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.startswith("GEMINI_API_KEY="):
                key = line.split("=", 1)[1].strip()
    if not key:
        raise LLMError("找不到 GEMINI_API_KEY（請在 .env 設定）")
    return key


def _retry_seconds(err_json, default=60):
    for d in err_json.get("error", {}).get("details", []) or []:
        m = re.fullmatch(r"(\d+(?:\.\d+)?)s", str(d.get("retryDelay", "")))
        if m:
            return math.ceil(float(m.group(1))) + 1
    return default


def llm_call(system, prompt, rep=0, lenient=False):
    """呼叫 Gemini 並回傳解析後的 JSON；同一 (模型, 系統提示, 提示, 重複編號) 只呼叫一次（cache/llm/）。

    lenient=True：允許字串內有換行等控制字元（追問與新聞用，條列回答常含換行）；預設 False，與 E4 執行時相同。

    429：依伺服器建議時間等待後重試（最多 LLM_MAX_WAITS 次）；每日額度用完、400／401／403 立即停止；
    5xx 或連線錯誤：等待 10、30、60 秒重試，仍失敗則停止。
    """
    payload = {"model": LLM_MODEL, "system": system, "prompt": prompt, "rep": rep}
    h = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    path = LLM_CACHE / f"{h}.json"
    if path.exists():
        text = json.loads(path.read_text(encoding="utf-8"))["text"]
        return json.loads(text, strict=not lenient)
    if LLM_GUARD is not None:                       # 只在真的要呼叫 API 時檢查（讀快取不算）；線上精簡版用來限制每日次數
        LLM_GUARD()
    body = {"systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}}
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{LLM_MODEL}:generateContent"
    waits, errors = 0, 0
    while True:
        try:
            r = requests.post(url, json=body, headers={"x-goog-api-key": _api_key()}, timeout=120)
        except requests.RequestException as e:
            r, exc = None, e
        if r is not None and r.ok:
            parts = r.json()["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            LLM_CACHE.mkdir(parents=True, exist_ok=True)   # 先存快取再解析：不合法 JSON 也不重複花額度
            path.write_text(json.dumps({"model": LLM_MODEL, "rep": rep, "text": text,
                                        "created": pd.Timestamp.now().isoformat()}, ensure_ascii=False),
                            encoding="utf-8")
            return json.loads(text, strict=not lenient)   # 不是合法 JSON 時由呼叫端當成一次失敗的生成
        if r is not None and r.status_code == 429:
            info = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
            if "PerDay" in json.dumps(info) or waits >= LLM_MAX_WAITS:
                raise LLMError("Gemini 額度已用完（每日額度或等待次數上限），請改天再試")
            waits += 1
            sec = _retry_seconds(info)
            print(f"Gemini 429：等待 {sec} 秒後重試（第 {waits} 次）", flush=True)
            time.sleep(sec)
            continue
        if r is not None and r.status_code in (400, 401, 403):
            status = r.json().get("error", {}).get("status", "") if r.content else ""
            raise LLMError(f"Gemini 拒絕請求（HTTP {r.status_code} {status}），請檢查金鑰或模型名稱；已停止")
        errors += 1
        if errors > len(LLM_BACKOFF):
            why = f"HTTP {r.status_code}" if r is not None else type(exc).__name__
            raise LLMError(f"Gemini 連續失敗（{why}），已停止")
        time.sleep(LLM_BACKOFF[errors - 1])


# ───────────── 數字格式與報告核對 ─────────────
def round_half_up(x, d, scale=1):
    """一般的四捨五入（以十進位字串計算；Python round 與格式化會受浮點誤差與銀行家捨入影響，例如 34.55 → 34.5）。
    顯示、核對（_matches）與 E4 評分都用這個函式，口徑一致。"""
    q = (Decimal(repr(float(x))) * scale).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)   # 先轉十進位再乘倍率
    return float(q)


def fmt(value, unit, field=""):
    """程式產生的顯示字串（報告引用的數字以此為準；核對時也接受其他合理寫法）。"""
    if value is None:
        return "缺值"
    if isinstance(value, str):
        return value
    r = round_half_up
    if unit == "比率":
        return f"{r(value, 3):.3f}" if "帳面/市值" in field else f"{r(value, 1, 100):.1f}%"
    if unit == "億元":
        return f"{r(value, 1):,.1f} 億元"
    if unit == "倍":
        return f"{r(value, 1):.1f} 倍"
    if unit in ("名", "家"):
        return f"{int(value)} {unit}"
    if unit == "距離":
        return f"{r(value, 3):.3f}"
    if unit == "log-odds 貢獻":
        return f"{r(value, 2):+.2f}"
    return f"{r(value, 3):.3f}"


CITE = re.compile(r"\[(E\d{3}(?:\s*[,，、]\s*E\d{3})*)\]")   # [E001] 或 [E001, E002]
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
CN_DATE = re.compile(r"(\d{4})\s*年\s*(\d{1,2})\s*月(?:\s*(\d{1,2})\s*日)?|(\d{4})/(\d{1,2})(?:/(\d{1,2}))?")
NUM = re.compile(r"(?<![A-Za-z0-9_.])([+\-−]?)(\d[\d,]*(?:\.\d+)?)\s*(%|％|個百分點|倍|兆元|億元|名|家|年|筆|個月|個)?")
ALLOWED_CONSTANTS = {3, 5, 10, 12, 20, 90}   # 規格常數（5 年觀察期、前 5%／20%、第 10／90 百分位、各 3 筆、12 個月）


def _matches(token, sign, unit, ev):
    """token（字串）是否等於證據值 ev 在顯示位數下的某種寫法。"""
    v = ev["value"]
    if v is None or isinstance(v, str):
        return False
    x = float(token.replace(",", ""))
    if sign in ("-", "−"):
        x = -x
    d = len(token.split(".")[1]) if "." in token else 0
    if unit in ("%", "％", "個百分點"):
        cands = [(v, 100)] if ev["unit"] == "比率" else [(v, 1)]
    elif unit == "兆元":
        cands = [(v, Decimal("0.0001"))] if ev["unit"] == "億元" else []
    else:
        cands = [(v, 1), (v, 100)] if ev["unit"] == "比率" else [(v, 1)]
    for c, sc in cands:
        if math.isclose(round_half_up(c, d, sc), x, abs_tol=1e-9):
            return True
        if not sign and math.isclose(round_half_up(abs(c), d, sc), x, abs_tol=1e-9):   # 方向用文字表達（例如「下降 7.7%」）
            return True
    return False


def clean_citations(text):
    """方括號只保留證據編號：「[E008, E009, 比較對象的特點]」→「[E008, E009]」，「[說明]」→ 刪除。
    追問與線上版在核對前先清理（LLM 偶爾把說明文字塞進方括號）；不改報告（E4 不受影響）。"""
    def fix(m):
        ids = re.findall(r"[EW]\d{3}", m.group(1))
        return f" [{', '.join(ids)}]" if ids else ""
    return re.sub(r"[ \t]*\[([^\[\]]{1,120})\]", fix, str(text))


def check_text(text, cited, ctx):
    """核對一段文字：日期、年份、代號、數字都必須對應到證據；回傳錯誤清單。"""
    errs = []
    cited = set(cited) | {c for g in CITE.findall(text) for c in re.findall(r"E\d{3}", g)}
    unknown = [c for c in cited if c not in ctx["evidence"]]
    errs += [f"引用了不存在的證據 {c}" for c in unknown]
    body = CITE.sub(" ", text)
    for d in DATE.findall(body):
        if d not in ctx["dates"]:
            errs.append(f"日期 {d} 不在證據中")
    body = DATE.sub(" ", body)
    for m in CN_DATE.finditer(body):                 # 2019 年 4 月 30 日、2019/4/30、2019 年 4 月（底）
        y, mo, d = int(m.group(1) or m.group(4)), int(m.group(2) or m.group(5)), m.group(3) or m.group(6)
        ok = (f"{y}-{mo:02d}-{int(d):02d}" in ctx["dates"]) if d else any(x.startswith(f"{y}-{mo:02d}") for x in ctx["dates"])
        if not ok:
            errs.append(f"日期 {m.group(0).strip()} 不在證據中")
    body = CN_DATE.sub(" ", body)
    body = re.sub(r"(?<=\d)\s*[-–~～]\s*(?=\d)", " – ", body)        # 2013-2020 視為範圍，不是負號
    evs = [ctx["evidence"][c] for c in cited if c in ctx["evidence"]]
    for sign, token, unit in NUM.findall(body):
        plain = token.replace(",", "")
        if "." not in plain and not sign:
            n = int(plain)
            if plain in ctx["stock_ids"] or (1990 <= n <= 2100 and n in ctx["years"]) or n in ALLOWED_CONSTANTS:
                continue
            if 1990 <= n <= 2100 and unit in ("", "年"):
                errs.append(f"年份 {n} 不在證據中")
                continue
        if not evs:
            errs.append(f"數字 {sign}{token}{unit} 沒有引用證據")
        elif not any(_matches(token, sign, unit, e) for e in evs):
            errs.append(f"數字 {sign}{token}{unit} 與引用的證據 {sorted(cited)} 不符")
    return errs


def verify_report(report, ctx):
    """Algorithm 1 第 13 行：核對公司、期間、潛力等級、必要欄位與每個數字；回傳錯誤清單（空 ＝ 通過）。"""
    errs = []
    if not isinstance(report, dict):
        return ["報告不是 JSON 物件"]
    if str(report.get("stock_id")) != ctx["stock_id"]:
        errs.append(f"公司代號應為 {ctx['stock_id']}")
    if str(report.get("as_of")) != ctx["as_of"]:
        errs.append(f"分析日應為 {ctx['as_of']}")
    if ctx.get("level") and report.get("level") != ctx["level"]:
        errs.append(f"潛力等級應為「{ctx['level']}」")
    for k in REQUIRED_FIELDS:
        if not report.get(k):
            errs.append(f"缺少必要欄位 {k}")
    if not report.get("supporting") and not report.get("opposing"):
        errs.append("支持與反對證據都是空的")
    names = {r["rule"] for r in report.get("rules") or [] if isinstance(r, dict)}
    errs += [f"缺少規則「{n}」的說明" for n in ctx["rule_names"] if n not in names]
    for r in report.get("rules") or []:
        if isinstance(r, dict) and r.get("rule") in ctx["rule_state"] and r.get("triggered") != ctx["rule_state"][r["rule"]]:
            errs.append(f"規則「{r['rule']}」的 triggered 應為「{ctx['rule_state'][r['rule']]}」")
    kf = {k.get("field"): k for k in report.get("key_figures") or [] if isinstance(k, dict)}
    for f, eid in ctx["key_evidence"].items():
        if f not in kf:
            errs.append(f"key_figures 缺少「{f}」")
            continue
        val, cid = kf[f].get("value"), kf[f].get("evidence_id")
        truth = ctx["evidence"][eid]["value"]
        if truth is None:
            if val not in MISSING_WORDS:
                errs.append(f"key_figures「{f}」應為缺值")
        elif cid != eid:
            errs.append(f"key_figures「{f}」應引用 {eid}")
        else:
            errs += [f"key_figures「{f}」：{e}" for e in check_text(str(val), [cid], ctx)]
    if isinstance(report.get("summary"), str):
        errs += check_text(report["summary"], [], ctx)
    for k in ("supporting", "opposing", "cases", "rules"):
        for item in report.get(k) or []:
            if not isinstance(item, dict) or not isinstance(item.get("text"), str):
                errs.append(f"{k} 的項目格式錯誤")
                continue
            errs += [f"{k}：{e}" for e in check_text(item["text"], item.get("evidence_ids") or [], ctx)]
    for u in report.get("uncertainty") or []:
        errs += [f"uncertainty：{e}" for e in check_text(str(u), [], ctx)]
    return errs


# ───────────── 規則固定說明（knowledge/） ─────────────
def _section(md, heading):
    m = re.search(rf"^## {re.escape(heading)}[^\n]*\n(.*?)(?=^## |\Z)", md, flags=re.M | re.S)
    return m.group(1).strip() if m else ""


def explain_rules(rule_results):
    """讀 knowledge/ 中每條規則的固定說明：「這條規則在看什麼」給 LLM 參考，「注意事項」由程式原文附在報告後。

    文獻中的報酬數字不交給 LLM（不是本系統計算的證據，避免被當成本股的數字引用）。
    """
    out = {}
    for r in rule_results:
        md = (dp.BASE / r["doc"]).read_text(encoding="utf-8")
        out[r["rule"]] = {"doc": r["doc"], "what": _section(md, "這條規則在看什麼"),
                          "caveats": _section(md, "與原文的差異與注意事項"),
                          "citation": "Sloan (1996)" if "盈餘" in r["rule"] else "Lakonishok, Shleifer & Vishny (1994)"}
    return out


# ───────────── 證據包、模板報告與 LLM 報告 ─────────────
def evidence_bundle(stock_id, year, log, feats, score, cases, rules_out):
    """Algorithm 1 第 10 行：整理給 LLM 的證據包與核對用的 ctx。"""
    t = dp.feature_date(year)
    ev = {e["evidence_id"]: e for e in log.items}
    for e in ev.values():
        e["display"] = fmt(e["value"], e["unit"], e["field"])
    case_list = (cases.get("success") or []) + (cases.get("failure") or [])
    years = {year, year - 1, *(score.get("train_years") or [])} | {c["year"] for c in case_list} \
        | {c["year"] + train.HORIZON_YEARS for c in case_list}
    if score.get("ok"):
        years |= {score["train_years"][0], score["train_years"][-1]}
    dates = {str(e["as_of"]) for e in ev.values()} | {str(dp.horizon_end(c["year"]).date()) for c in case_list}
    ctx = {"stock_id": stock_id, "as_of": str(t.date()), "level": score.get("level") if score.get("ok") else None,
           "evidence": ev, "dates": dates, "years": years,
           "stock_ids": {stock_id} | {c["stock_id"] for c in case_list},
           "rule_names": [r["rule"] for r in rules_out.get("rules", [])],
           "rule_state": {r["rule"]: STATE[r["triggered"]] for r in rules_out.get("rules", [])},
           "key_evidence": {f: feats["features"][f]["evidence_id"] for f in KEY_FIELDS}}
    bundle = {
        "公司": {"代號": stock_id, "名稱": feats["name"], "產業": feats["industry"], "分析日": ctx["as_of"]},
        "模型": ({"潛力等級": score["level"], "模型說明": score["tested"],
                  "訓練特徵年": f"{score['train_years'][0]}–{score['train_years'][-1]}",
                  "證據": [ev[score["evidence_id"][k]] for k in ("score", "rank", "n", "level", "base_rate")],
                  "SHAP（前 5 項，正值推高分數）": [ev[s["evidence_id"]] for s in score["shap"][:5]]}
                 if score.get("ok") else {"說明": score.get("reason")}),
        "特徵": [ev[f["evidence_id"]] | {"缺值原因": f["missing"]} for f in feats["features"].values()],
        "相似案例": ({"說明": cases.get("note")} if not case_list else
                     [{"類別": "成功（主要標記 = 1）" if c["y_main"] else "失敗（主要標記 = 0）", "代號": c["stock_id"],
                       "名稱": c["name"], "特徵年": c["year"], "距離": ev[c["distance_evidence_id"]],
                       "5 年含息報酬": ev[c["evidence_id"]]} for c in case_list]),
        "領域規則": [{"規則": r["rule"], "triggered": STATE[r["triggered"]],
                      "程式判斷": r["reason"], "證據": [ev[i] for i in r["evidence_id"].values()]}
                     for r in rules_out.get("rules", [])],
    }
    return bundle, ctx


def _cite(ev):
    return f"{ev['display']} [{ev['evidence_id']}]"


def template_report(bundle, ctx, score, cases, rules_out):
    """Algorithm 1 第 16 行：LLM 三輪都沒通過核對或無法使用時，由程式依固定模板產生（數字全來自證據）。"""
    ev = ctx["evidence"]
    sid, name = ctx["stock_id"], bundle["公司"]["名稱"]
    rep = {"stock_id": sid, "as_of": ctx["as_of"], "level": ctx["level"]}
    if score.get("ok"):
        e = {k: ev[i] for k, i in score["evidence_id"].items()}
        rep["summary"] = (f"{name}（{sid}）在 {ctx['as_of']} 的模型分數為 {_cite(e['score'])}，"
                          f"當年 {_cite(e['n'])} 中排第 {_cite(e['rank'])}，潛力等級「{ctx['level']}」；"
                          f"訓練期基準率 {_cite(e['base_rate'])}。{score['tested']}。")
        pos = [s for s in score["shap"][:5] if s["value"] > 0]
        neg = [s for s in score["shap"][:5] if s["value"] < 0]
        rep["supporting"] = [{"text": f"{s['feature']} 推高模型分數（SHAP {_cite(ev[s['evidence_id']])}）",
                              "evidence_ids": [s["evidence_id"]]} for s in pos]
        rep["opposing"] = [{"text": f"{s['feature']} 拉低模型分數（SHAP {_cite(ev[s['evidence_id']])}）",
                            "evidence_ids": [s["evidence_id"]]} for s in neg]
    else:
        rep["summary"] = f"{name}（{sid}）在 {ctx['as_of']}：{score.get('reason')}。以下只列特徵與領域規則。"
        rep["supporting"], rep["opposing"] = [], []
    rep["cases"] = [{"text": f"{'成功' if c['y_main'] else '失敗'}案例：{c['name']}（{c['stock_id']}）{c['year']} 年，"
                             f"之後 5 年含息報酬 {_cite(ev[c['evidence_id']])}",
                     "evidence_ids": [c["evidence_id"]]}
                    for c in (cases.get("success") or []) + (cases.get("failure") or [])]
    rep["rules"] = []
    for r in rules_out.get("rules", []):
        ids = list(r["evidence_id"].values())
        state = {True: "觸發", False: "未觸發", None: "不適用"}[r["triggered"]]
        vals = "、".join(f"{k} {_cite(ev[i])}" for k, i in r["evidence_id"].items() if ev[i]["value"] is not None)
        rep["rules"].append({"rule": r["rule"], "triggered": state, "text": f"{r['rule']}：{state}。{vals}",
                             "evidence_ids": ids})
        if r["triggered"]:
            rep["opposing"].append({"text": f"領域規則「{r['rule']}」觸發", "evidence_ids": ids})
    if not rep["supporting"] and not rep["opposing"]:
        rep["opposing"] = [{"text": "沒有可用的模型證據", "evidence_ids": []}]
    rep["key_figures"] = [{"field": f, "value": ev[i]["display"] if ev[i]["value"] is not None else None,
                           "evidence_id": i} for f, i in ctx["key_evidence"].items()]
    rep["uncertainty"] = ["模型分數未經機率校準，只用來排序，不是上漲機率。",
                          "相似案例只用結果已揭曉的歷史樣本，不代表本股會有相同結果。"]
    if not cases.get("success") and not cases.get("failure"):
        rep["uncertainty"].append("此時點尚無已揭曉的歷史案例。")
    return rep


SYSTEM_REPORT = """你是台股研究助理，只能根據使用者提供的「證據包」撰寫結構化分析報告。規則：
1. 不可自行計算、估計或補充任何數字；所有數字必須逐字取自證據的 display 欄位，並在數字後標註來源，例如「35.4% [E004]」。
2. 不可提到證據包以外的公司資訊、新聞、股價走勢或未來表現；分析日之後發生的事一律不談。
3. 「模型分數」不是機率，不可寫成上漲機率；潛力等級照證據寫。
4. 只輸出 JSON，格式：
{"stock_id": "代號", "as_of": "YYYY-MM-DD", "level": "高/中/低（無模型時 null）",
 "summary": "2～3 句總結",
 "supporting": [{"text": "支持證據", "evidence_ids": ["E001"]}],
 "opposing": [{"text": "反對證據或注意事項", "evidence_ids": ["E002"]}],
 "cases": [{"text": "相似案例說明", "evidence_ids": ["E030"]}],
 "rules": [{"rule": "規則名稱", "triggered": "觸發/未觸發/不適用", "text": "規則結果說明", "evidence_ids": ["E020"]}],
 "key_figures": [{"field": "特徵名稱", "value": "照 display 填寫（缺值填 null）", "evidence_id": "E001"}],
 "uncertainty": ["不確定性說明"]}
5. 每一條領域規則都要在 rules 中出現一次（含未觸發與不適用）。
6. key_figures 必須列出證據包「特徵」中的每一項（共 11 項），value 照該證據的 display 填寫，evidence_id 填該證據編號。"""


def report_prompt(bundle, rule_docs, errors_so_far):
    p = {"證據包": bundle, "領域規則說明（固定文字）": {k: {"在看什麼": v["what"], "文獻": v["citation"]}
                                                    for k, v in rule_docs.items()}}
    text = json.dumps(p, ensure_ascii=False, default=str, indent=1)
    if errors_so_far:
        text += "\n\n上一版報告核對未通過，請修正以下問題後重寫：\n" + "\n".join(f"- {e}" for e in errors_so_far[:30])
    return text


# ───────────── Planner（意圖與工具選擇） ─────────────
TOOLS = {   # DESIGN 3.1 的白名單（verify_report 與 follow_up 由程式執行，不由 Planner 選）
    "get_features": "特徵、取得日期、來源與缺值",
    "score_model": "模型分數、名次、潛力等級、SHAP、基準率",
    "find_cases": "結果已揭曉的相似成功與失敗案例",
    "check_rules": "盈餘品質與估值兩條領域規則",
}
REQUIRED_TOOLS = list(TOOLS)   # 分析新股票時 Algorithm 1 一定執行的工具（依此順序）
FOLLOW_TOOLS = {   # 追問時才由 Planner 選用的查詢工具（2026-12-01 加入，DESIGN 3.1）
    "compare_industry": "同產業比較：分析當年同產業各特徵的中位數，以及本股在同業中的名次",
    "feature_history": "歷年趨勢：本股最近 5 個特徵年（到分析年為止）的 10 項特徵",
    "company_news": "公司近況：證交所重大訊息（LLM 整理並核對原文）＋媒體標題（只列連結）；只用於最新一年的分析日",
    "company_profile": "公司在做什麼：公開資訊觀測站的主要經營業務、產業、成立與上市日期、經營者（目前資料）",
}
TOOLS.update(FOLLOW_TOOLS)
# Planner 沒選到時的關鍵字規則（程式判斷，與 LLM 的選擇取聯集）
FOLLOW_KEYWORDS = {"compare_industry": ("同業", "同產業", "同行", "產業比", "跟產業", "和產業", "產業中位", "產業平均"),
                   "feature_history": ("歷年", "過去幾年", "這幾年", "近幾年", "變化", "以前", "往年", "逐年"),
                   "company_news": ("新聞", "消息", "近況", "重大訊息", "公告", "產業趨勢", "展望", "前景",
                                    "網路", "上網", "搜尋", "google", "Google", "查一下"),
                   "company_profile": ("做什麼", "做啥", "在做", "本業", "業務", "產品", "介紹", "什麼公司", "哪一行",
                                       "做哪", "幹嘛", "網路", "上網", "搜尋", "google", "Google", "查一下")}

SYSTEM_PLANNER = """你是台股個股分析系統的 Planner，只做兩件事：判斷意圖、從工具白名單中選工具。不回答問題、不產生任何數字。
意圖只有三種：analyze（分析一檔新的股票）、follow_up（針對上一份報告追問）、clarify（缺少股票或看不懂，需要請使用者補充）。
follow_up 時，如果問題需要報告以外的資料，可以選 compare_industry（和同產業比較）、feature_history（這檔過去幾年的特徵變化）、company_news（公司最近的公告與新聞、近況、展望）或 company_profile（公司是做什麼的、本業、產品）；不需要就給空清單。
只輸出 JSON：{"intent": "analyze|follow_up|clarify", "tools": ["工具名稱"], "reason": "一句話"}"""


def parse_query(text):
    """程式解析代號（或名稱）與日期；不交給 LLM，避免代號、日期被改寫。回傳 (代號或 None, 日期或 None, 候選代號)。"""
    t = str(text)
    date = None
    m = re.search(r"(\d{4})[-/.年](\d{1,2})(?:[-/.月](\d{1,2}))?", t)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3) or 28)
        try:
            date = pd.Timestamp(year=y, month=mo, day=d)
        except ValueError:
            date = None
        t = t.replace(m.group(0), " ")
    else:
        m = re.search(r"(\d{4})\s*年", t)
        if m:
            date, t = pd.Timestamp(year=int(m.group(1)), month=12, day=31), t.replace(m.group(0), " ")
    df = all_features()
    ids = set(df["代號"])
    found = [c for c in re.findall(r"(?<!\d)(\d{4})(?!\d)", t) if c in ids]
    if not found:
        names = df.drop_duplicates("代號", keep="last")[["代號", "名稱"]]
        hits = [(n, c) for c, n in zip(names["代號"], names["名稱"]) if isinstance(n, str) and len(n) >= 2 and n in t]
        hits.sort(key=lambda x: -len(x[0]))
        found = [hits[0][1]] if hits else []
    found = list(dict.fromkeys(found))
    return (found[0] if len(found) == 1 else None), date, found


def plan(query, session):
    """Algorithm 1 第 04 行：LLM 判斷意圖並在白名單內選工具；程式檢查白名單與上限，LLM 失敗時依規則判斷。"""
    state = {"上一份報告": ({"代號": session["stock_id"], "分析日": session["as_of"]} if session else None),
             "工具白名單": TOOLS}
    try:
        p = llm_call(SYSTEM_PLANNER, json.dumps({"使用者輸入": query, "目前狀態": state}, ensure_ascii=False))
        intent = p.get("intent") if p.get("intent") in ("analyze", "follow_up", "clarify") else None
        tools = [x for x in (p.get("tools") or []) if x in TOOLS]
        source = "LLM"
    except (LLMError, ValueError, KeyError, TypeError) as e:     # LLM 不可用時以規則判斷，並記錄
        intent, tools, source = None, [], f"規則（LLM 無法使用：{e}）"
    sid, _, cands = parse_query(query)
    if intent is None:
        intent = "analyze" if sid else ("follow_up" if session else "clarify")
    if intent == "follow_up" and not session:
        intent = "analyze" if sid else "clarify"
    if intent == "analyze" and not sid:
        intent = "follow_up" if session and not cands else "clarify"
    if intent == "clarify" and session and not cands:   # 已經在分析某檔時，寒暄或沒頭沒尾的話當成對話，不要求重新輸入股票
        intent = "follow_up"
    if intent == "follow_up":                       # 追問工具：LLM 的選擇與關鍵字規則取聯集
        hit = {k for k, words in FOLLOW_KEYWORDS.items() if any(w in query for w in words)}
        # 外部資料（公司介紹、新聞）要問題真的提到才查，避免「詳細一點」被誤判成查公司資料
        tools = [x for x in tools if x in FOLLOW_TOOLS and (x not in ("company_news", "company_profile") or x in hit)]
        tools += [k for k in FOLLOW_KEYWORDS if k in hit and k not in tools]
    return {"intent": intent, "tools": tools[:MAX_TOOL_CALLS], "source": source}


# ───────────── 主流程 ─────────────
def run_analysis(stock_id, year, rep=0, use_llm=True):
    """Algorithm 1 第 05～16 行：執行工具 → 證據包 → LLM 報告 ⇄ 核對（最多 3 輪）→ 失敗改用模板報告。"""
    log, calls = EvidenceLog(), 0
    feats = get_features(stock_id, year, log); calls += 1
    if not feats["ok"]:
        return {"status": "clarify", "message": feats["reason"], "tool_calls": calls}
    score = score_model(stock_id, year, log); calls += 1
    cases = find_cases(stock_id, year, log); calls += 1
    rules_out = check_rules(stock_id, year, log); calls += 1
    assert calls <= MAX_TOOL_CALLS
    rule_docs = explain_rules(rules_out.get("rules", []))
    bundle, ctx = evidence_bundle(stock_id, year, log, feats, score, cases, rules_out)
    result = {"stock_id": stock_id, "as_of": ctx["as_of"], "name": feats["name"], "tool_calls": calls,
              "model": LLM_MODEL, "prompt_version": PROMPT_VERSION, "evidence": log.items, "bundle": bundle,
              "rule_docs": rule_docs, "score": score, "cases": cases, "rules": rules_out, "features": feats,
              "attempts": [], "ctx": ctx}
    if not score.get("ok"):                          # 第 06 行：不評分時輸出限制版報告（程式產生）
        result.update(status="limited", report=template_report(bundle, ctx, score, cases, rules_out))
        return result
    errors = []
    if use_llm:
        for attempt in range(1, MAX_REWRITE + 1):
            try:
                report = llm_call(SYSTEM_REPORT, report_prompt(bundle, rule_docs, errors), rep=rep)
            except ValueError:                       # 回應不是合法 JSON
                report, errors = None, ["回應不是合法 JSON"]
            except LLMError as e:
                result["llm_error"] = str(e)
                break
            else:
                errors = verify_report(report, ctx)
            result["attempts"].append({"attempt": attempt, "errors": errors})
            if not errors:
                result.update(status="ok", report=report)
                return result
    tpl = template_report(bundle, ctx, score, cases, rules_out)
    assert not verify_report(tpl, ctx), "模板報告未通過核對"
    result.update(status="template", report=tpl)
    return result


METHOD_DOC = dp.BASE / "knowledge" / "methodology.md"
FOLLOW_PROMPT_VERSION = "2026-12-02 v4"   # v2：方法說明；v3：白話短答；v4：對話式（帶對話紀錄、不重複、白話特點）


@lru_cache(maxsize=None)
def methodology():
    """追問用的方法說明（固定文件；開頭的寫作規則不交給 LLM）。"""
    md = METHOD_DOC.read_text(encoding="utf-8")
    return "## " + md.split("\n## ", 1)[1]


SYSTEM_FOLLOW = """你是台股研究助理，正在和一般投資人「對話」。根據「證據包」、「上一份報告」、「方法說明」與「之前的對話」回答「這一句」。

對話方式（最重要）：
- 直接回應這一句話。看「之前的對話」理解「它」「那」「為什麼」「再詳細一點」指的是什麼，接著上一輪往下說，不要重講已經說過的內容。
- 不要每次都重複名次、等級、分數；只有第一次介紹、被問到、或比較時才提。
- 寒暄或道謝：一兩句自然回應，再提示可以問什麼（為什麼排前面、有什麼風險、跟同業比、這幾年的變化、它是做什麼的），不需要數字。
- 一般回答 2～5 句或 2～4 個條列，每點最多 1～2 個關鍵數字（挑最能說明的，不要全部列出）；要「詳細一點」時可以到 6 個條列、約 350 字；
  說「簡單一點」「看不懂」時 2 句以內、最多 1 個數字。
- 不要寫 SHAP 的數值（例如 +1.30）或 log-odds；不要寫「模型分數為 0.xxx」，改說名次（例如「全市場第 3 名」）。
- 只有談到買賣、漲跌、值不值得時，才在最後提醒「模型只做排序，不預測股價、不是買賣建議」；使用者說「看好」時不要糾正用詞。
- 術語換成白話：ROE → 用股東的錢賺錢的能力；毛利率 → 每賺一塊營收留下多少毛利；FCF 殖利率 → 真正賺到的現金相對市值的比例；
  SHAP 推高／拉低 → 模型最看重、讓排名往前／往後的因素；第 90 百分位門檻 → 比九成的公司都高（只能用在「觸發領域規則」時）；潛力等級「高」→ 當年全市場前 5%。
- 「模型看重某因素」不代表該數值高或低、便宜或貴。描述高低、貴或便宜時，只能照「這檔的明顯特點」的白話句子、領域規則或同業比較結果說，
  不可從 SHAP 方向推論，也不要自己把「帳面/市值」換算成貴或便宜。
- 證據包沒有「追加查詢 → 同產業比較」時，不可說「同業」「同產業」，改說「全市場」。
- 不要自己估算「幾成」「大部分」這類比例；同業比較直接寫名次（數字照證據並標註）或「比同業中位數高／低」。
- 模型分數不是機率，不可拿來和基準率比較。

數字與來源：
- 關於這檔股票的數字：不可自行計算或補充；數字逐字取自證據的 display 欄位，並在該句句末標註來源，例如「ROE 15.4%，比同業高很多 [E005, E055]」。
  同一句有多個數字時，把編號合併放在句末一次。
- 證據包的「追加查詢」是為這次追問另外算的資料（同產業比較、歷年趨勢），數字同樣要逐字取自 display 並標註來源。
- 關於系統怎麼運作、為什麼這樣設計（門檻怎麼算、模型怎麼訓練、距離是什麼、有哪些限制）：根據「方法說明」解釋。
  方法說明裡的數字照原文寫法（中文數字照寫中文數字），不要改寫成其他數字，也不要加上方法說明沒有的數字或年份。
- 方法說明與證據都沒有的內容，明說「目前的資料無法回答」，並說明缺什麼。不可談論分析日之後的事，不預測股價、不給買賣建議。
只輸出 JSON：{"answer": "回答", "evidence_ids": ["E001"], "enough_evidence": true}"""


def run_follow_tools(session, tools):
    """追問時執行 Planner 選的查詢工具，把新證據接在原證據後面（編號延續），並更新 session 的證據包與核對 ctx。
    同一份報告每個工具只執行一次；總工具呼叫數不超過 MAX_TOOL_CALLS。"""
    done = session.setdefault("follow_tools", [])
    todo = [x for x in tools if x in FOLLOW_TOOLS and x not in done]
    if not todo:
        return []
    sid, ctx = session["stock_id"], session["ctx"]
    year = int(ctx["as_of"][:4])
    log = EvidenceLog()
    log.items = session["evidence"]                  # 同一個清單：新證據直接附加，編號延續
    extra = session["bundle"].setdefault("追加查詢", {})
    ran = []
    for name in todo:
        if session["tool_calls"] + 1 > MAX_TOOL_CALLS:
            break
        n0 = len(log.items)
        if name == "compare_industry":
            r = compare_industry(sid, year, log)
            new = log.items[n0:]
            extra["同產業比較"] = ({"說明": r["reason"]} if not r["ok"] else
                                  {"產業": r["industry"], "證據": new,
                                   "說明": "同業名次由高到低；名次 1 代表該項數值在同業最高"})
        else:
            r = feature_history(sid, year, log)
            new = log.items[n0:]
            extra["歷年趨勢"] = ({"說明": r["reason"]} if not r["ok"] else
                                {"特徵年": r["years"], "證據": new,
                                 "說明": "特徵年 y 的財務特徵來自 y − 1 年度財報（四月底特徵日可得）；"
                                         "描述時請說「某年度財報」或「特徵年」，不要把特徵年當成財報年度"})
            if r["ok"]:
                ctx["years"] |= set(r["years"]) | {y - 1 for y in r["years"]}
        for e in new:
            e["display"] = fmt(e["value"], e["unit"], e["field"])
            ctx["evidence"][e["evidence_id"]] = e
            ctx["dates"].add(str(e["as_of"]))
        session["tool_calls"] += 1
        done.append(name)
        ran.append(name)
    return ran


LEVEL_MEANING = {   # 白話解讀（追問用）：（偏高時的意思, 偏低時的意思）。直接給白話句子，避免 LLM 把「帳面/市值偏低」說反
    "市值（億元）": ("公司規模大", "公司規模小"),
    "FCF 殖利率": ("真正賺到的現金相對市值多", "真正賺到的現金相對市值少"),
    "帳面/市值": ("股價相對淨值便宜", "股價相對淨值貴"),
    "本益比": ("股價相對獲利貴", "股價相對獲利便宜"),
    "ROE": ("用股東的錢賺錢的能力強", "用股東的錢賺錢的能力弱"),
    "毛利率": ("毛利率高（每賺一塊營收留下的毛利多）", "毛利率低"),
    "年營收成長率": ("去年營收成長快", "去年營收成長慢或衰退"),
    "營業現金流/淨利": ("獲利轉成現金的比例高", "獲利轉成現金的比例低"),
    "負債比": ("借錢比例高", "借錢比例低"),
    "過去 12 個月含息報酬": ("過去一年股價漲得多", "過去一年股價表現差"),
}


def feature_levels(stock_id, year):
    """各特徵在當年全市場評分樣本中的位置（程式判斷，不含數字）：前 20% 偏高、後 20% 偏低、其餘中間。
    只用同一特徵年的特徵排名（year_ranks，與 kNN 相同口徑），不用標記。"""
    r = year_ranks()
    row = r[(r["代號"] == stock_id) & (r["特徵年"] == year)]
    if row.empty:
        return {}
    out = {}
    for k in NUMERIC:
        v = row[k].iloc[0]
        if pd.isna(v):
            out[k] = "缺值"
            continue
        hi, lo = LEVEL_MEANING.get(k, ("數值高", "數值低"))
        out[k] = (f"偏高（全市場前 20%）：{hi}" if v >= 0.8 else
                  f"偏低（全市場後 20%）：{lo}" if v <= 0.2 else "中間")
    return out


def plain_positions(levels):
    """feature_levels → 只留明顯偏高或偏低的白話句子，例如「股價相對淨值貴（全市場最極端的 20%）」。
    交給 LLM 時用這個，不給「帳面/市值 偏低」這種容易說反方向的字面。"""
    out = []
    for k, v in levels.items():
        if v.startswith("偏高") or v.startswith("偏低"):
            out.append(f"{v.split('：', 1)[1]}（{k}在全市場{'前' if v.startswith('偏高') else '後'} 20%）")
    return out


def company_news_answer(question, session, rep=0, tools=("company_news",)):
    """追問工具 company_news（近況）與 company_profile（公司在做什麼）。
    兩者都是「今天」的外部資料：新聞只在分析日為最新一年時使用（DESIGN 5.5）；
    公司基本資料（主要業務）變動慢，過去的分析日也提供，但回答後標明「目前的資料，不是分析當時的」。"""
    import news                                      # 延遲匯入（news.py 會呼叫本模組的 llm_call）
    year = int(session["ctx"]["as_of"][:4])
    want_news = "company_news" in tools and year == LAST_YEAR
    want_profile = True          # 公司基本資料一律附上（有快取，成本低）；沒有新聞時也不會卡在同一句
    note = ""
    if "company_news" in tools and year != LAST_YEAR:
        note = (f"（這份報告的分析日是 {session['ctx']['as_of']}；今天的新聞用在過去的分析日等於偷看未來，所以只提供公司基本資料。"
                "想看近況請把分析日切到最新一年。）")
    if session["tool_calls"] + 1 > MAX_TOOL_CALLS:
        return {"status": "limited", "tools_ran": [], "attempts": [], "answer": "已達每份報告的工具呼叫上限。"}
    web = session.setdefault("web_items", {})
    out = news.company_news(question, session["stock_id"], session["name"], start=len(web) + 1, rep=rep,
                            want_profile=want_profile, want_news=want_news)
    web.update(out["wmap"])
    session["tool_calls"] += 1
    if year != LAST_YEAR and out["wmap"]:
        note = note or "（公司基本資料是目前的資料，不一定等於分析當時的狀況。）"
    ran = [t for t, on in (("company_profile", want_profile), ("company_news", want_news)) if on]
    return {"status": out["status"], "answer": out["answer"] + (f"\n\n{note}" if note else ""),
            "attempts": out["attempts"], "tools_ran": ran, "external": True, "media": out["media"],
            "official": list(out["wmap"].values())}


def follow_up(question, session, rep=0, tools=()):
    """追問：用上一份報告的證據、固定的方法說明，以及 Planner 選的查詢工具（同產業比較、歷年趨勢）回答；
    同樣核對數字，最多 3 輪，失敗時回覆限制說明。
    company_news／company_profile（外部資料）另走 news.company_news：數字回原文核對，媒體標題只列連結。"""
    if "company_news" in tools or "company_profile" in tools:
        return company_news_answer(question, session, rep=rep, tools=tools)
    ran = run_follow_tools(session, tools)
    ctx, errors, attempts = session["ctx"], [], []
    base = {"證據包": session["bundle"], "上一份報告": session["report"], "方法說明": methodology(),
            "這檔的明顯特點（程式判斷，白話）": plain_positions(feature_levels(session["stock_id"], int(ctx["as_of"][:4]))),
            "之前的對話": [{"角色": "使用者" if r == "user" else "助理", "內容": str(m)[:400]}
                       for r, m in session.get("chat_history", [])[-6:]],
            "這一句": question}
    for attempt in range(1, MAX_REWRITE + 1):
        prompt = json.dumps(base, ensure_ascii=False, default=str)
        if errors:
            prompt += "\n\n上一版回答核對未通過，請修正：\n" + "\n".join(f"- {e}" for e in errors[:30])
        try:
            ans = llm_call(SYSTEM_FOLLOW, prompt, rep=rep, lenient=True)
            if isinstance(ans, dict) and ans.get("answer"):
                ans["answer"] = clean_citations(ans["answer"])
            errors = check_text(str(ans.get("answer", "")), ans.get("evidence_ids") or [], ctx) \
                if isinstance(ans, dict) and ans.get("answer") else ["沒有回答"]
        except ValueError:
            ans, errors = None, ["回應不是合法 JSON"]
        except LLMError as e:
            return {"status": "limited", "answer": f"目前無法使用 LLM（{e}），請參考上方報告與證據表。",
                    "attempts": attempts, "tools_ran": ran}
        attempts.append({"attempt": attempt, "errors": errors})
        if not errors:
            return {"status": "ok", "answer": ans["answer"], "evidence_ids": ans.get("evidence_ids") or [],
                    "attempts": attempts, "tools_ran": ran}
    return {"status": "limited", "answer": "這個問題無法用目前的證據可靠回答（回答三次都未通過數字核對）。",
            "attempts": attempts, "tools_ran": ran}


PLAIN_SUMMARY_Q = ("請用一般投資人看得懂的白話，整理這份報告最重要的 3 個重點：模型把它排在哪裡、主要原因、最需要注意的風險。"
                   "不要用術語，每點一句。")


def plain_summary(session, rep=0):
    """報告上方的白話摘要（2026-12-01，延伸）：沿用追問的白話提示詞與數字核對（follow_up，不呼叫 Planner、不用查詢工具）；
    原本的結構化報告不變（E4 評的是報告本身）。失敗時回傳 None，網頁就不顯示摘要。"""
    out = follow_up(PLAIN_SUMMARY_Q, session, rep=rep, tools=())
    return out["answer"] if out.get("status") == "ok" else None


def analyze(query, request_date=None, session=None, rep=0):
    """Agent 主流程入口（Algorithm 1）。session：上一份分析結果（追問用）。"""
    p = plan(query, session)
    if p["intent"] == "clarify":
        _, _, cands = parse_query(query)
        msg = (f"找到多個股票代號 {cands}，請只輸入一檔。" if len(cands) > 1 else
               "請輸入要分析的股票代號或名稱（例如 2330 或 台積電），可加上日期（例如 2024-05-01）。")
        return {"status": "clarify", "message": msg, "plan": p}
    if p["intent"] == "follow_up":
        out = follow_up(query, session, rep=rep, tools=p["tools"])
        out["plan"] = p
        return out
    sid, qdate, _ = parse_query(query)
    year, t = resolve_feature_year(qdate if qdate is not None else (request_date or pd.Timestamp.today()))
    if year is None:
        return {"status": "clarify", "message": t, "plan": p}
    out = run_analysis(sid, year, rep=rep)
    out["plan"] = p
    return out


# ───────────── 自我檢查 ─────────────
def self_check():
    """1. 2018–2020 的模型分數與 train.py 存下的測試年分數完全相同；2. kNN 案例都在 t − 5 年以前且已揭曉。"""
    for n, f in enumerate(train.FOLDS, start=1):
        scores, _, _ = score_year(f["test"])
        saved = pd.read_parquet(train.MODEL_DIR / f"scores_round{n}.parquet")
        m = scores.merge(saved[["代號", "score_lgbm"]], on="代號", how="outer", indicator=True)
        assert (m["_merge"] == "both").all(), f"第 {n} 輪評分樣本不一致"
        diff = float((m["score"] - m["score_lgbm"]).abs().max())
        assert diff == 0, f"第 {n} 輪分數不一致（最大差 {diff}）"
        print(f"第 {n} 輪（{f['test']}）：{len(m)} 家分數與 train.py 完全相同")
    for year in (2017, 2018, 2020, 2023, 2026):
        g = all_features()[all_features()["特徵年"] == year]
        for sid in g.sample(5, random_state=42)["代號"]:
            log = EvidenceLog()
            c = find_cases(sid, year, log)
            for case in c["success"] + c["failure"]:
                assert case["year"] <= year - 5 and case["stock_id"] != sid
            assert len(c["success"]) == (K_CASES if year >= 2018 else 0)
        print(f"{year}：kNN 抽 5 家，案例皆為特徵年 ≤ {year - 5}、不含同公司")
    # 3. 模板報告一定通過核對（run_analysis 內 assert）；核對器要抓到竄改
    r = run_analysis("2330", 2026, use_llm=False)
    rep, ctx = r["report"], r["ctx"]
    rank = r["score"]["rank"]
    bad = [dict(rep, summary=rep["summary"].replace(f"{rank} 名", f"{rank + 1} 名")),
           dict(rep, level="高" if rep["level"] != "高" else "低"),
           dict(rep, uncertainty=rep["uncertainty"] + ["預期 2028 年營收翻倍"]),
           dict(rep, supporting=rep["supporting"] + [{"text": "毛利率 12.3%", "evidence_ids": []}]),
           dict(rep, rules=rep["rules"][:1])]
    assert not verify_report(rep, ctx) and all(verify_report(b, ctx) for b in bad)
    print("模板報告通過核對；5 種竄改（名次、等級、未來年份、未引用數字、缺規則）都被抓到")
    # 4. 方法說明（追問用）本身不含會被核對器擋下的數字，LLM 照原文引用時不會誤判
    empty = {"evidence": {}, "dates": set(), "years": set(), "stock_ids": set()}
    errs = check_text(methodology(), [], empty)
    assert not errs, f"knowledge/methodology.md 含未核對的數字：{errs}"
    print("方法說明通過數字核對（只用規格常數與中文數字）")
    # 5. 追問工具：同產業中位數與手算一致；歷年趨勢不超過分析年；新證據編號延續且可被核對
    df = all_features()
    for sid, year in (("2330", 2026), ("2317", 2019), ("1101", 2015)):
        s = run_analysis(sid, year, use_llm=False)
        n0 = len(s["evidence"])
        ran = run_follow_tools(s, list(FOLLOW_TOOLS))
        assert ran == list(FOLLOW_TOOLS) and s["tool_calls"] <= MAX_TOOL_CALLS
        ids = [e["evidence_id"] for e in s["evidence"]]
        assert len(ids) == len(set(ids)) and len(ids) > n0
        ind = s["features"]["industry"]
        g = df[(df["特徵年"] == year) & (df["產業"] == ind)]
        for e in s["evidence"][n0:]:
            if e["field"] == "同業中位數：ROE":
                assert np.isclose(e["value"], g["ROE"].median())
            if e["field"].startswith("特徵年") and e["field"].endswith("ROE"):
                assert int(e["field"][4:8]) <= year
        ext = s["bundle"]["追加查詢"]["同產業比較"]["證據"][1]   # 第一項特徵的同業中位數
        assert not check_text(f"同業中位數 {ext['display']} [{ext['evidence_id']}]", [], s["ctx"])
        assert run_follow_tools(s, list(FOLLOW_TOOLS)) == []   # 同一份報告不重複執行
    print("追問工具：3 檔同產業中位數與手算一致、歷年趨勢不超過分析年、新證據可被核對、不重複執行")
    # 6. 外部資料只用於最新一年：過去的分析日一律拒絕（不連網）
    import news
    saved = news.fetch_official, news.fetch_profile, news.fetch_media

    def no_news():
        raise AssertionError("過去的分析日不可讀取今天的新聞")
    news.fetch_official, news.fetch_profile, news.fetch_media = no_news, (lambda sid: None), (lambda force=False: ([], ""))
    try:
        old = run_analysis("2317", 2019, use_llm=False)
        r = company_news_answer("最近有什麼新聞", old, tools=("company_news",))
        assert "company_news" not in r["tools_ran"] and "偷看未來" in r["answer"] and not r["official"]
    finally:
        news.fetch_official, news.fetch_profile, news.fetch_media = saved
    print("company_news：過去的分析日不讀取今天的新聞（避免前視），只提供公司基本資料並標明")


if __name__ == "__main__":
    self_check()
