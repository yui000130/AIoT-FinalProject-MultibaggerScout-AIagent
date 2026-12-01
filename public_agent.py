"""
public_agent.py －線上精簡版的 AI Agent（2026-12-01，使用者同意；DESIGN 2.3 延伸「部署」）

用途：public_app.py 的「AI 分析」頁。只用「公開分析包」（export_public.py 匯出，不含 FinMind 原始數值）
  與官方資料（公開資訊觀測站公司基本資料、證交所重大訊息）回答：
  - report(row)：AI 報告（一次 LLM 呼叫＋數字核對，最多 3 輪；失敗時用程式產生的模板）
  - ask(question, row, session)：追問。公司在做什麼／近況 → news.company_news（數字回原文比對）；
    其他問題 → 用分析包＋方法說明回答（名次、家數、分數、基準率要引用證據並經 agent.check_text 核對）
  不使用 Planner（工具選擇用關鍵字規則），以節省額度；所有呼叫都經 agent.llm_call，受 agent.LLM_GUARD 的每日上限限制。

輸入：public/public_pack.json、knowledge/methodology.md；GEMINI_API_KEY（環境變數）
輸出：dict（answer、status、evidence、web_items、media）
執行：由 public_app.py 呼叫
"""

import json
import re
from functools import lru_cache

import agent
import demo_pipeline as dp
import news

PACK = dp.BASE / "public" / "public_pack.json"
MAX_REWRITE = 3
PROFILE_WORDS = agent.FOLLOW_KEYWORDS["company_profile"]
NEWS_WORDS = agent.FOLLOW_KEYWORDS["company_news"]


@lru_cache(maxsize=1)
def load_pack():
    p = json.loads(PACK.read_text(encoding="utf-8"))
    return p["meta"], {s["stock_id"]: s for s in p["stocks"]}


def find(query):
    """代號或名稱 → 代號；找不到回傳 None，多筆回傳清單。"""
    _, pack = load_pack()
    q = str(query).strip()
    if q in pack:
        return q
    hits = [sid for sid, s in pack.items() if q and (q in s["name"] or q in sid)]
    if len(hits) == 1:
        return hits[0]
    exact = [sid for sid, s in pack.items() if s["name"] == q]
    return exact[0] if exact else (hits or None)


def evidence(row):
    """分析包中的數字 → 證據與核對用 ctx（格式同 agent.evidence_bundle，讓 agent.check_text 可以直接核對）。"""
    log = agent.EvidenceLog()
    sid, t = row["stock_id"], row["as_of"]
    src = f"公開分析包：LightGBM（訓練特徵年 {row['train_years'][0]}–{row['train_years'][1]}；{row['tested']}）"
    ids = {"rank": log.add(sid, t, "當年名次", row["rank"], "名", src),
           "n": log.add(sid, t, "當年評分家數", row["n"], "家", src),
           "level": log.add(sid, t, "潛力等級", row["level"], "等級", "當年名次前 5% 高、5%～20% 中、其餘低"),
           "score": log.add(sid, t, "模型分數", row["score"], "模型分數（未校準，不是機率）", src),
           "base_rate": log.add(sid, t, "基準率", row["base_rate"], "比率", "訓練特徵年主要標記正例率")}
    ev = {e["evidence_id"]: dict(e, display=agent.fmt(e["value"], e["unit"], e["field"])) for e in log.items}
    years = {row["year"], row["year"] - 1, *row["train_years"]} | {c["year"] for c in row["cases"]} \
        | {c["year"] + 5 for c in row["cases"]}
    ctx = {"stock_id": sid, "as_of": t, "evidence": ev, "dates": {t}, "years": years,
           "stock_ids": {sid} | {c["stock_id"] for c in row["cases"]}}
    return list(ev.values()), ctx, ids


def bundle(row, ev):
    return {"公司": {"代號": row["stock_id"], "名稱": row["name"], "產業": row["industry"], "分析日": row["as_of"]},
            "數字證據（引用時標註 evidence_id）": [{k: e[k] for k in ("evidence_id", "field", "display")} for e in ev],
            "模型最看重的因素（只有方向）": row["factors"],
            "特徵在全市場的位置（程式判斷）": row["levels"],
            "領域規則": row["rules"],
            "相似的過去案例（結果已揭曉）": row["cases"],
            "說明": "公開版不含財報與股價的實際數值；被問到具體財報數字時，說明公開版不提供"}


SYSTEM_PUBLIC = """你是台股研究助理，對象是一般投資人。只能根據提供的「公開分析包」與「方法說明」回答；這是線上公開版，沒有財報與股價的實際數值。

寫法：第一句直接回答（白話結論），接著最多 4 個條列（「- 」開頭，每點一句、不超過 40 字），整體不超過 200 字；使用者說「簡單一點」時不超過 100 字。
- 名次、家數、模型分數、基準率這幾個數字要照「數字證據」的 display 寫，並在句末標註編號，例如「全市場第 3 名 [E001, E002]」。
- 方括號只能放 E 開頭的證據編號；其他內容（因素、規則、特徵位置）不要加方括號標註。
- 不可寫出其他任何數字（財報、股價、報酬、門檻都沒有提供）；「前 5%」「前 20%」「九成」「10%」這類規格說法可以用。
- 「模型看重某因素（推高／拉低）」不代表數值高或低；高低、貴或便宜只能依「特徵在全市場的位置」或領域規則描述，不可從推高／拉低推論。
- 只能說「全市場」，不可說「同業」（公開版沒有同產業比較）。
- 術語改白話：帳面/市值低＝股價相對淨值貴；本益比高＝股價相對獲利貴；ROE＝用股東的錢賺錢的能力；SHAP＝模型最看重的因素。
- 不預測股價、不給買賣建議；最後一句提醒這只是模型的排序結果。
只輸出 JSON：{"answer": "回答", "evidence_ids": ["E001"]}"""

REPORT_Q = ("請寫這檔股票的分析報告：一句結論（全市場名次與潛力等級）；模型看重的因素；需要注意的風險（領域規則與偏貴、偏高的項目）；"
            "相似的過去案例裡成功與失敗各舉一例；最後提醒只是排序。")


def _llm_answer(question, row, history=()):
    ev, ctx, _ = evidence(row)
    payload = {"公開分析包": bundle(row, ev), "方法說明": agent.methodology(),
               "之前的對話": list(history)[-4:], "問題": question}
    errors, attempts = [], []
    for attempt in range(1, MAX_REWRITE + 1):
        prompt = json.dumps(payload, ensure_ascii=False)
        if errors:
            prompt += "\n\n上一版核對未通過，請修正：\n" + "\n".join(f"- {e}" for e in errors[:20])
        try:
            out = agent.llm_call(SYSTEM_PUBLIC, prompt, lenient=True)
            ans = str(out.get("answer", "")) if isinstance(out, dict) else ""
            errors = agent.check_text(ans, out.get("evidence_ids") or [], ctx) if ans else ["沒有回答"]
        except ValueError:
            ans, errors = "", ["回應不是合法 JSON"]
        attempts.append({"attempt": attempt, "errors": errors})
        if not errors:
            ans = re.sub(r"\s*\[(?![EW]\d{3})[^\]\[]{1,15}\]", "", ans)   # 拿掉 LLM 自創的 [說明] 這類標註
            return {"status": "ok", "answer": ans, "evidence": ev, "attempts": attempts}
    return {"status": "failed", "answer": None, "evidence": ev, "attempts": attempts}


def template_report(row):
    """LLM 不能用或未通過核對時，由程式產生的報告（只用分析包，數字照證據）。"""
    ev, _, ids = evidence(row)
    up = [f["feature"] for f in row["factors"] if f["direction"] == "推高"][:3]
    risky = [r["text"].removeprefix("觸發：") for r in row["rules"] if r["triggered"]]
    lines = [f"{row['name']}（{row['stock_id']}）在 {row['as_of']} 排全市場第 {row['rank']} 名"
             f"（共 {row['n']} 家）[{ids['rank']}, {ids['n']}]，潛力等級「{row['level']}」[{ids['level']}]。"]
    if up:
        lines.append(f"- 模型最看重、讓排名往前的因素：{'、'.join(up)}。")
    lines.append("- 需要注意：" + ("；".join(risky) if risky else "兩條領域規則都沒有觸發") + "。")
    ok = [c for c in row["cases"] if c["outcome"] == "成為多倍股"][:1]
    bad = [c for c in row["cases"] if c["outcome"] != "成為多倍股"][:1]
    if ok or bad:
        lines.append("- 相似的過去案例：" + "；".join(f"{c['name']}（{c['year']} 年，{c['outcome']}）" for c in ok + bad) + "。")
    lines.append("這只是模型的排序結果，不是買賣建議。")
    return "\n".join(lines), ev


def report(row):
    try:
        r = _llm_answer(REPORT_Q, row)
    except agent.LLMError as e:
        text, ev = template_report(row)
        return {"status": "template", "answer": text, "evidence": ev, "note": str(e)}
    if r["status"] == "ok":
        return r
    text, ev = template_report(row)
    return {"status": "template", "answer": text, "evidence": ev}


def ask(question, row, session, history=()):
    """追問。session 用來累積外部資料的 W 編號（顯示來源用）。"""
    q = str(question)
    if any(w in q for w in PROFILE_WORDS + NEWS_WORDS):
        web = session.setdefault("web_items", {})
        out = news.company_news(q, row["stock_id"], row["name"], start=len(web) + 1,
                                want_profile=True, want_news=any(w in q for w in NEWS_WORDS))
        web.update(out["wmap"])
        return {"status": out["status"], "answer": out["answer"], "external": True, "media": out["media"],
                "official": list(out["wmap"].values()), "evidence": []}
    r = _llm_answer(q, row, history)
    if r["status"] != "ok":
        return {"status": "limited", "answer": "這個問題我沒辦法用公開分析包可靠地回答，可以換個問法，"
                                                "例如「為什麼排在前面？」「有什麼風險？」「它是做什麼的？」",
                "evidence": r["evidence"]}
    return r
