"""
news.py －新聞與重大訊息（2026-12-01，使用者同意；DESIGN 2.3 延伸、3.1 追問工具 company_news）

用途：
  1. 官方：證交所 OpenAPI「上市公司每日重大訊息」（t187ap04_L，政府開放資料）。
     可以交給 LLM 整理；整理結果中的每個數字與日期，程式都回原文比對（check_web），最多 3 輪，不通過就列原文主旨。
  2. 媒體：經濟日報、工商時報、TechNews 科技新報、MoneyDJ 的公開 RSS。
     這四家的 robots.txt 都禁止 AI 爬蟲，所以只用程式比對關鍵字、列出標題與連結，不交給 LLM 讀。
  時間一致性：這些都是「今天」的資訊，只用於最新一年的分析日（DESIGN 5.5）；模型分數與報告不使用。

輸入：網路（證交所 OpenAPI、四家媒體 RSS）；LLM 經 agent.llm_call（同一套金鑰、快取、429 等待與停止規則）
輸出：cache/news/（本機快取，不上傳）：official_YYYYMMDD.json（每天抓一次，逐日累積）、media.json（每小時最多更新一次）
執行：由 chat_app.py 呼叫；python news.py 只抓資料並印出筆數（不呼叫 LLM）
"""

import email.utils
import json
import re
import xml.etree.ElementTree as ET

import pandas as pd
import requests

import demo_pipeline as dp

NEWS_DIR = dp.BASE / "cache" / "news"
UA = {"User-Agent": "Mozilla/5.0 (compatible; research-prototype)"}   # 一般用途，不含個人資訊
OFFICIAL_URL = "https://openapi.twse.com.tw/v1/opendata/t187ap04_L"
OFFICIAL_LINK = "https://mops.twse.com.tw/mops/#/web/t05sr01_1"        # 公開資訊觀測站：當日重大訊息
MEDIA_FEEDS = {
    "經濟日報": "https://money.udn.com/rssfeed/news/1001/5590?ch=money",
    "工商時報": "https://www.ctee.com.tw/rss_web/livenews/stock",
    "TechNews 科技新報": "https://technews.tw/feed/",
    "MoneyDJ": "https://www.moneydj.com/KMDJ/RssCenter.aspx?svc=NR&fno=1&arg=MB010000",
}
MEDIA_DOMAINS = {   # 每家媒體只接受自己網域的 https／http 連結（防止 RSS 內容被竄改時出現假連結）
    "經濟日報": ("udn.com",),
    "工商時報": ("ctee.com.tw",),
    "TechNews 科技新報": ("technews.tw",),
    "MoneyDJ": ("moneydj.com",),
}
MEDIA_MAX_AGE_MIN = 60
MEDIA_KEEP = 3000          # 本機最多保留的媒體標題數
MAX_REWRITE = 3
N_EVENTS = 8


# ───────────── 抓資料 ─────────────
def roc_date(s):
    """民國日期 1151130 → 2026-11-30。"""
    s = str(s).strip()
    if not re.fullmatch(r"\d{6,7}", s):
        return ""
    return f"{int(s[:-4]) + 1911}-{s[-4:-2]}-{s[-2:]}"


def _clean(s):
    return re.sub(r"\s+", " ", str(s or "")).strip()


def fetch_official():
    """今天抓一次證交所重大訊息並存檔（cache/news/official_今天.json）；回傳所有已存天數合併後的清單（新到舊）。"""
    NEWS_DIR.mkdir(parents=True, exist_ok=True)
    today = pd.Timestamp.today().strftime("%Y%m%d")
    path = NEWS_DIR / f"official_{today}.json"
    if not path.exists():
        try:
            r = requests.get(OFFICIAL_URL, headers=UA, timeout=30)
            r.raise_for_status()
            path.write_text(json.dumps(r.json(), ensure_ascii=False), encoding="utf-8")
        except (requests.RequestException, ValueError):
            pass                                      # 抓不到時只用已存的天數
    rows, seen = [], set()
    for f in sorted(NEWS_DIR.glob("official_*.json"), reverse=True):
        for x in json.loads(f.read_text(encoding="utf-8")):
            x = {k.strip(): v for k, v in x.items()}
            item = {"date": roc_date(x.get("發言日期")), "time": str(x.get("發言時間", "")).zfill(6),
                    "stock_id": str(x.get("公司代號", "")).strip(), "name": _clean(x.get("公司名稱")),
                    "subject": _clean(x.get("主旨")), "clause": _clean(x.get("符合條款")),
                    "fact_date": roc_date(x.get("事實發生日")), "detail": _clean(x.get("說明")),
                    "source": "證交所 上市公司每日重大訊息", "link": OFFICIAL_LINK}
            key = (item["stock_id"], item["date"], item["time"], item["subject"])
            if key not in seen:
                seen.add(key)
                rows.append(item)
    rows.sort(key=lambda x: (x["date"], x["time"]), reverse=True)
    return rows


BASIC_URL = "https://openapi.twse.com.tw/v1/opendata/t187ap03_L"      # 證交所：上市公司基本資料（開放資料）
MOPS_PROFILE_URL = "https://mops.twse.com.tw/mops/api/t05st03"           # 公開資訊觀測站：公司基本資料（含主要經營業務）
MOPS_PROFILE_LINK = "https://mops.twse.com.tw/mops/#/web/t05st03"
PROFILE_MAX_AGE_DAYS = 30


def fetch_profile(stock_id):
    """公司基本資料：公開資訊觀測站（主要經營業務、產業、成立與上市日期、董事長、總經理、資本額、網址）。
    每檔每 30 天最多查一次（cache/news/profile_代號.json）；查不到時回傳 None。"""
    NEWS_DIR.mkdir(parents=True, exist_ok=True)
    path = NEWS_DIR / f"profile_{stock_id}.json"
    if path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))
        if pd.Timestamp.now() - pd.Timestamp(cached["fetched"]) < pd.Timedelta(days=PROFILE_MAX_AGE_DAYS):
            return cached["profile"]
    try:
        r = requests.post(MOPS_PROFILE_URL, json={"companyId": stock_id}, headers=UA, timeout=30)
        r.raise_for_status()
        res = r.json().get("result") or {}
    except (requests.RequestException, ValueError):
        return json.loads(path.read_text(encoding="utf-8"))["profile"] if path.exists() else None

    def val(k):
        v = res.get(k)
        v = v.get("value") if isinstance(v, dict) and not v.get("isHidden") else (None if isinstance(v, dict) else v)
        return _clean(v) if v not in (None, "") else ""

    def roc(s):   # 民國 89/09/27 → 2000-09-27
        m = re.fullmatch(r"(\d{2,3})/(\d{2})/(\d{2})", s)
        return f"{int(m.group(1)) + 1911}-{m.group(2)}-{m.group(3)}" if m else s

    if not val("companyName"):
        return None
    prof = {"stock_id": stock_id, "name": val("companyAbbreviation") or val("companyName"),
            "full_name": val("companyName"), "industry": val("industryCategory"), "main_business": val("mainBusiness"),
            "established": roc(val("establishDate")), "listed": roc(val("listingDate")),
            "chairman": val("chairman"), "president": val("president"), "capital": val("capitalAmount"),
            "website": val("internetAddress"), "english_name": val("companyEnglishName")}
    path.write_text(json.dumps({"fetched": pd.Timestamp.now().isoformat(), "profile": prof}, ensure_ascii=False),
                    encoding="utf-8")
    return prof


def profile_item(prof):
    """公司基本資料轉成可引用、可核對的外部資料項目（W 編號由 with_ids 給）。"""
    text = (f"{prof['full_name']}（{prof['stock_id']}），產業：{prof['industry']}；主要經營業務：{prof['main_business']}；"
            f"成立日期 {prof['established']}；上市日期 {prof['listed']}；董事長 {prof['chairman']}；總經理 {prof['president']}；"
            f"實收資本額 {prof['capital']}；網址 {prof['website']}")
    return {"date": "", "time": "", "stock_id": prof["stock_id"], "name": prof["name"], "subject": text,
            "clause": "", "fact_date": "", "detail": "", "source": "公開資訊觀測站 公司基本資料",
            "link": MOPS_PROFILE_LINK, "kind": "profile"}


def safe_link(link, source):
    """連結必須是 http(s)，且主機名稱屬於該媒體自己的網域；否則回傳空字串（不顯示）。"""
    from urllib.parse import urlparse
    try:
        u = urlparse(link)
    except ValueError:
        return ""
    host = (u.hostname or "").lower()
    ok = u.scheme in ("http", "https") and any(host == d or host.endswith("." + d) for d in MEDIA_DOMAINS.get(source, ()))
    return link if ok else ""


def _parse_time(s):
    s = (s or "").strip()
    try:
        return pd.Timestamp(email.utils.parsedate_to_datetime(s)).tz_convert("Asia/Taipei").tz_localize(None)
    except (TypeError, ValueError):
        pass
    try:
        t = pd.Timestamp(s)
        return t.tz_convert("Asia/Taipei").tz_localize(None) if t.tzinfo else t
    except ValueError:
        return pd.NaT


def fetch_media(force=False):
    """四家媒體 RSS 的標題與連結；每小時最多更新一次，並在本機累積（以連結去重）。"""
    NEWS_DIR.mkdir(parents=True, exist_ok=True)
    path = NEWS_DIR / "media.json"
    store = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"fetched": "", "items": []}
    fresh = store["fetched"] and pd.Timestamp.now() - pd.Timestamp(store["fetched"]) < pd.Timedelta(
        minutes=MEDIA_MAX_AGE_MIN)
    if force or not fresh:
        have = {x["link"] for x in store["items"]}
        for src, url in MEDIA_FEEDS.items():
            try:
                r = requests.get(url, headers=UA, timeout=20)
                r.raise_for_status()
                ch = ET.fromstring(r.content).find("channel")
            except (requests.RequestException, ET.ParseError):
                continue
            for it in ch.findall("item") if ch is not None else []:
                link = safe_link((it.findtext("link") or "").strip(), src)   # 網域不符就丟掉
                if link and link not in have:
                    t = _parse_time(it.findtext("pubDate"))
                    store["items"].append({"source": src, "title": _clean(it.findtext("title")), "link": link,
                                           "time": "" if pd.isna(t) else t.strftime("%Y-%m-%d %H:%M")})
                    have.add(link)
        store["items"] = sorted(store["items"], key=lambda x: x["time"], reverse=True)[:MEDIA_KEEP]
        store["fetched"] = pd.Timestamp.now().isoformat()
        path.write_text(json.dumps(store, ensure_ascii=False), encoding="utf-8")
    # 舊快取也再檢查一次網域（快取檔可能是加入檢查前存的）
    return [x for x in store["items"] if safe_link(x["link"], x["source"])], store["fetched"]


def media_matching(words, items=None, limit=8):
    words = [w for w in words if w and len(w) >= 2]
    items = items if items is not None else fetch_media()[0]
    return [x for x in items if any(w in x["title"] for w in words)][:limit]


# ───────────── 交給 LLM 的官方資料與核對 ─────────────
def with_ids(items, start=1):
    """官方重大訊息加上 W 編號，回傳 {W001: item}；item["check_text"] 是核對用的原文（日期＋主旨＋說明）。"""
    out = {}
    for i, x in enumerate(items, start=start):
        wid = f"W{i:03d}"
        out[wid] = dict(x, id=wid, check_text=f"{x['date']} {x['fact_date']} {x['name']} {x['stock_id']} "
                                              f"{x['subject']} {x['detail']} {x['clause']}")
    return out


W_CITE = re.compile(r"\[(W\d{3}(?:\s*[,，、]\s*W\d{3})*)\]")
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
NUM = re.compile(r"(?<![A-Za-z0-9_.])[+\-−]?(\d[\d,]*(?:\.\d+)?)")


def check_web(text, ids, wmap):
    """外部資料的核對：引用的 W 編號必須存在；文字中的每個日期與數字都必須出現在被引用的原文中。"""
    errs = []
    cited = set(ids or []) | {c for g in W_CITE.findall(text) for c in re.findall(r"W\d{3}", g)}
    errs += [f"引用了不存在的來源 {c}" for c in cited if c not in wmap]
    src = " ".join(wmap[c]["check_text"] for c in cited if c in wmap)
    plain = src.replace(",", "")
    body = W_CITE.sub(" ", text)
    for d in DATE.findall(body):
        if d not in src:
            errs.append(f"日期 {d} 不在引用的原文中")
    body = DATE.sub(" ", body)
    for token in NUM.findall(body):
        t = token.replace(",", "")
        if not cited:
            errs.append(f"數字 {token} 沒有引用來源")
        elif t not in plain:
            errs.append(f"數字 {token} 不在引用的原文 {sorted(cited)} 中")
    if not cited:
        errs.append("沒有引用任何來源")
    return errs


SYSTEM_EVENTS = """你是台股新聞編輯，只能根據提供的「證交所上市公司重大訊息」清單，挑出對投資人最重要的事件。
規則：只用清單內容，不可加入清單以外的資訊、推測或評論，不預測股價、不給買賣建議。
每則一到兩句繁體中文，句末標註來源編號，例如「……[W012]」。數字、日期、民國年要照原文寫法（例如原文寫 114 年就寫 114 年），不可換算或自行計算。
優先挑選：財報與營收重大變化、併購與重大投資、重大合約或訂單、增資減資與股利、重大訴訟或災害、經營權變動。例行性公告（例如股東會議事錄、更正作業）不要挑。
只輸出 JSON：{"events": [{"text": "……[W001]", "ids": ["W001"], "category": "類別（例如：股利、財報、併購、合約、人事、其他）"}]}"""

SYSTEM_COMPANY = """你是台股研究助理，對象是一般投資人。只能根據提供的「外部資料」回答：公司基本資料（公開資訊觀測站）與近期重大訊息（證交所）。
寫法：第一句直接回答問題（白話），接著最多 3 個條列（「- 」開頭，每點一句）。整體不超過 150 字。
- 介紹公司時：用白話說明它做什麼（依「主要經營業務」）、屬於什麼產業，必要時補成立或上市時間；不要逐項抄寫基本資料。
- 問近況時：挑最重要的 1～3 則重大訊息，用白話說明；如果沒有重大訊息，先說「最近沒有重大訊息」，再用公司基本資料簡短介紹它在做什麼。
- 使用者要求「上網查」「Google」時：說明你能查的是官方的公司資料與重大訊息（並直接用它們回答），不能做一般網路搜尋。
規則：只用提供的資料，不可加入其他知識、推測產業趨勢或預測股價，不給買賣建議。
數字、日期、民國年照原文寫法，不可換算或自行計算；每句句末標註來源編號，例如「……[W001]」。
資料不足時明說「官方資料沒有提到」，並提醒可以參考下方的媒體標題。
只輸出 JSON：{"answer": "回答", "ids": ["W001"]}"""


def _llm(system, payload, errors, rep=0):
    import agent                                     # 延遲匯入，避免與 agent.py 互相匯入
    prompt = json.dumps(payload, ensure_ascii=False)
    if errors:
        prompt += "\n\n上一版核對未通過，請修正：\n" + "\n".join(f"- {e}" for e in errors[:30])
    return agent.llm_call(system, prompt, rep=rep, lenient=True)


def daily_events(official=None):
    """最近一個發言日的重大訊息 → LLM 挑出重要事件並核對；失敗時回傳原文主旨（status = template）。"""
    import agent
    official = official if official is not None else fetch_official()
    if not official:
        return {"status": "empty", "date": None, "events": [], "wmap": {}}
    day = official[0]["date"]
    wmap = with_ids([x for x in official if x["date"] == day])
    payload = {"日期": day, "重大訊息": [{"id": k, "公司": f"{v['stock_id']} {v['name']}", "主旨": v["subject"][:160],
                                         "符合條款": v["clause"]} for k, v in wmap.items()]}
    errors, attempts = [], []
    for attempt in range(1, MAX_REWRITE + 1):
        try:
            out = _llm(SYSTEM_EVENTS, payload, errors)
            events = (out.get("events") or [])[:N_EVENTS] if isinstance(out, dict) else []
            errors = [f"第 {i + 1} 則：{e}" for i, ev in enumerate(events)
                      for e in check_web(str(ev.get("text", "")), ev.get("ids"), wmap)] if events else ["沒有事件"]
        except ValueError:
            events, errors = [], ["回應不是合法 JSON"]
        except agent.LLMError as e:
            return {"status": "template", "date": day, "events": _template_events(wmap), "wmap": wmap,
                    "llm_error": str(e), "attempts": attempts}
        attempts.append({"attempt": attempt, "errors": errors})
        if not errors:
            return {"status": "ok", "date": day, "events": events, "wmap": wmap, "attempts": attempts}
    return {"status": "template", "date": day, "events": _template_events(wmap), "wmap": wmap, "attempts": attempts}


def _template_events(wmap):
    """LLM 不能用時：每家公司只列第一則（避免同一家公司洗版），最多 N_EVENTS 則，原文主旨照列。"""
    out, seen = [], set()
    for k, v in wmap.items():
        if v["stock_id"] in seen:
            continue
        seen.add(v["stock_id"])
        out.append({"text": f"{v['stock_id']} {v['name']}：{v['subject'][:80]} [{k}]", "ids": [k], "category": "原文"})
        if len(out) >= N_EVENTS:
            break
    return out


def company_news(question, stock_id, name, start=1, rep=0, want_profile=True, want_news=True):
    """追問工具 company_profile／company_news：公司基本資料＋近期（本機已累積天數）的重大訊息 → LLM 回答並核對；
    另附媒體標題（程式比對，不給 LLM）。沒有重大訊息時用公司基本資料回答，不會卡在同一句。"""
    import agent
    items = []
    prof = fetch_profile(stock_id) if want_profile else None
    if prof:
        items.append(profile_item(prof))
    if want_news:
        items += [x for x in fetch_official() if x["stock_id"] == stock_id][:20]
    media = media_matching([name, stock_id]) if want_news else []
    wmap = with_ids(items, start=start)
    base = {"status": "limited", "wmap": wmap, "media": media, "attempts": []}
    if not wmap:
        return dict(base, answer=f"目前查不到 {stock_id} {name} 的官方公司資料或近期重大訊息"
                                 + ("，可以參考下方的媒體標題。" if media else "。"))
    payload = {"公司": f"{stock_id} {name}", "問題": question,
               "外部資料": [{"id": k, "類型": "公司基本資料" if v.get("kind") == "profile" else "重大訊息",
                             "發言日期": v["date"], "內容": v["subject"], "說明": v["detail"][:600]}
                            for k, v in wmap.items()],
               "備註": "" if want_news else "這次只提供公司基本資料（分析日不是最新一年，不提供今天的新聞）"}
    errors = []
    for attempt in range(1, MAX_REWRITE + 1):
        try:
            out = _llm(SYSTEM_COMPANY, payload, errors, rep=rep)
            ans = str(out.get("answer", "")) if isinstance(out, dict) else ""
            errors = check_web(ans, out.get("ids"), wmap) if ans else ["沒有回答"]
        except ValueError:
            ans, errors = "", ["回應不是合法 JSON"]
        except agent.LLMError as e:
            return dict(base, answer=f"目前無法使用 LLM（{e}）；下方列出重大訊息與媒體標題。")
        base["attempts"].append({"attempt": attempt, "errors": errors})
        if not errors:
            return dict(base, status="ok", answer=ans)
    return dict(base, answer="整理重大訊息時三次都未通過核對；下方列出原文主旨與媒體標題。")


if __name__ == "__main__":
    o = fetch_official()
    m, t = fetch_media(force=True)
    print(f"重大訊息 {len(o)} 則（最新發言日 {o[0]['date'] if o else '無'}）；媒體標題 {len(m)} 則（更新於 {t}）")
