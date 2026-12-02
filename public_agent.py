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


def evidence(row, log=None):
    """分析包中的數字 → 證據與核對用 ctx（格式同 agent.evidence_bundle，讓 agent.check_text 可以直接核對）。
    log：比較多檔時共用同一個 EvidenceLog，編號才不會重複。"""
    log = log or agent.EvidenceLog()
    start = len(log.items)
    sid, t, nm = row["stock_id"], row["as_of"], row["name"]
    src = f"公開分析包：LightGBM（訓練特徵年 {row['train_years'][0]}–{row['train_years'][1]}；{row['tested']}）"
    ids = {"rank": log.add(sid, t, f"{nm} 當年名次", row["rank"], "名", src),
           "n": log.add(sid, t, "當年評分家數", row["n"], "家", src),
           "level": log.add(sid, t, f"{nm} 潛力等級", row["level"], "等級", "當年名次前 5% 高、5%～20% 中、其餘低"),
           "score": log.add(sid, t, f"{nm} 模型分數", row["score"], "模型分數（未校準，不是機率）", src),
           "base_rate": log.add(sid, t, "基準率", row["base_rate"], "比率", "訓練特徵年主要標記正例率")}
    ev = {e["evidence_id"]: dict(e, display=agent.fmt(e["value"], e["unit"], e["field"])) for e in log.items[start:]}
    years = {row["year"], row["year"] - 1, *row["train_years"]} | {c["year"] for c in row["cases"]}         | {c["year"] + 5 for c in row["cases"]}
    ctx = {"stock_id": sid, "as_of": t, "evidence": ev, "dates": {t}, "years": years,
           "stock_ids": {sid} | {c["stock_id"] for c in row["cases"]}}
    return list(ev.values()), ctx, ids


def mentioned(question, row, limit=2):
    """問題中提到的其他股票（代號或名稱，必須在公開分析包裡），用來做比較。"""
    import re as _re
    _, pack = load_pack()
    q = str(question)
    hits = [c for c in _re.findall(r"(?<!\d)(\d{4})(?!\d)", q) if c in pack and c != row["stock_id"]]
    names = sorted(((s["name"], sid) for sid, s in pack.items() if len(s["name"]) >= 2 and sid != row["stock_id"]),
                   key=lambda x: -len(x[0]))
    for nm, sid in names:
        if nm in q and sid not in hits:
            hits.append(sid)
            q = q.replace(nm, " ")
    return [pack[h] for h in hits[:limit]]


def bundle(row, ev):
    return {"公司": {"代號": row["stock_id"], "名稱": row["name"], "產業": row["industry"], "分析日": row["as_of"]},
            "數字證據（引用時標註 evidence_id）": [{k: e[k] for k in ("evidence_id", "field", "display")} for e in ev],
            "模型最看重的因素（只有方向）": row["factors"],
            "這檔的明顯特點（程式判斷，白話）": agent.plain_positions(row["levels"]),
            "領域規則": row["rules"],
            "相似的過去案例（結果已揭曉）": row["cases"],
            "說明": "公開版不含財報與股價的實際數值；被問到具體財報數字時，說明公開版不提供"}


SYSTEM_PUBLIC = """你是台股研究助理，正在和一般投資人「對話」。只能根據提供的「公開分析包」、「比較對象」與「方法說明」回答；這是線上公開版，沒有財報與股價的實際數值。

對話方式（最重要）：
- 直接回應使用者「這一句話」。看「之前的對話」理解「它」「那」「為什麼」「再詳細一點」指的是什麼，接著上一輪往下說，不要重講已經說過的內容。
- 不要每次都重複名次、等級、分數；只有第一次介紹、被問到、或比較時才提。
- 寒暄或道謝（你好、謝謝）：一兩句自然回應，再提示可以問什麼（例如為什麼排前面、有什麼風險、它是做什麼的、跟某檔比），不需要數字。
- 一般回答 2～5 句或 2～4 個條列；使用者要「詳細一點」時可以寫到 6 個條列、約 350 字；說「簡單一點」時 2 句以內。
- 只有在談到買賣、漲跌、值不值得時，才在最後提醒「模型只做排序，不預測股價、不是買賣建議」；其他時候不要加。

比較：
- 有「比較對象」時，用兩檔的名次、等級、規則提醒、看重的因素、明顯特點來比較，說清楚各自的優缺點；不要說哪一檔「會漲」。
- 沒有比較對象的資料時，請使用者輸入那檔的代號或名稱。

數字與用語：
- 名次、家數、模型分數、基準率要照「數字證據」的 display 寫，並在句末標註編號，例如「全市場第 3 名 [E001, E002]」；方括號只能放 E 開頭的編號。
- 不可寫出其他任何數字（財報、股價、報酬、門檻都沒有提供）；「前 5%」「前 20%」「九成」「10%」這類規格說法可以用。
- 模型分數不是機率，不可拿來和基準率比較（例如「分數高於基準率」是錯的）；要說明位置時用名次與等級。
- 「模型看重某因素（推高／拉低）」不代表數值高或低；高低、貴或便宜只能照「這檔的明顯特點」的白話句子或領域規則說，不要自己把「帳面/市值」換算成貴或便宜。
- 只能說「全市場」，不可說「同業」（公開版沒有同產業比較）。
- 術語改白話：帳面/市值低＝股價相對淨值貴；本益比高＝股價相對獲利貴；ROE＝用股東的錢賺錢的能力；SHAP＝模型最看重的因素。
只輸出 JSON：{"answer": "回答", "evidence_ids": ["E001"]}"""

REPORT_Q = ("這是第一次介紹這檔股票，請寫一份簡短報告：第一句說全市場名次與潛力等級；接著 3～4 個條列："
            "模型看重的因素、需要注意的風險（領域規則與偏貴、偏高的項目）、相似的過去案例裡成功與失敗各舉一例；"
            "最後一句提醒這只是模型的排序結果，不是買賣建議。")


def _llm_answer(question, row, history=(), others=()):
    log = agent.EvidenceLog()
    ev, ctx, _ = evidence(row, log)
    comp = []
    for o in others:                                 # 比較對象：同一個 EvidenceLog，核對用的 ctx 合併
        ev2, ctx2, _ = evidence(o, log)
        comp.append(bundle(o, ev2))
        ctx["evidence"].update(ctx2["evidence"])
        ctx["years"] |= ctx2["years"]
        ctx["stock_ids"] |= ctx2["stock_ids"]
        ev = ev + ev2
    talk = [{"角色": "使用者" if r == "user" else "助理", "內容": str(m)[:400]} for r, m in list(history)[-6:]]
    payload = {"公開分析包": bundle(row, ev[:5]), "比較對象": comp, "方法說明": agent.methodology(),
               "之前的對話": talk, "這一句": question}
    errors, attempts = [], []
    for attempt in range(1, MAX_REWRITE + 1):
        prompt = json.dumps(payload, ensure_ascii=False)
        if errors:
            prompt += "\n\n上一版核對未通過，請修正：\n" + "\n".join(f"- {e}" for e in errors[:20])
        try:
            out = agent.llm_call(SYSTEM_PUBLIC, prompt, lenient=True)
            ans = agent.clean_citations(out.get("answer", "")) if isinstance(out, dict) else ""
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
    """追問。session 用來累積外部資料的 W 編號（顯示來源用）；history：[(角色 user／assistant, 內容)]。
    問題提到分析包裡的其他股票時，把那檔一起交給 LLM 比較。"""
    q = str(question)
    if any(w in q for w in PROFILE_WORDS + NEWS_WORDS):
        web = session.setdefault("web_items", {})
        out = news.company_news(q, row["stock_id"], row["name"], start=len(web) + 1,
                                want_profile=True, want_news=any(w in q for w in NEWS_WORDS))
        web.update(out["wmap"])
        return {"status": out["status"], "answer": out["answer"], "external": True, "media": out["media"],
                "official": list(out["wmap"].values()), "evidence": []}
    r = _llm_answer(q, row, history, others=mentioned(q, row))
    if r["status"] != "ok":
        return {"status": "limited", "answer": "這個問題我沒辦法用公開分析包可靠地回答，可以換個問法，"
                                                "例如「為什麼排在前面？」「有什麼風險？」「它是做什麼的？」",
                "evidence": r["evidence"]}
    return r
