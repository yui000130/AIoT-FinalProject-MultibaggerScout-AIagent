"""
site_common.py －兩個網站共用的版面與頁面（2026-12-05 使用者要求把公開版與本機版分成兩個資料夾）

用途：local_site/chat_app.py（本機完整版）與 public_site/public_app.py（線上精簡版）共用的部分：
  版面 CSS、免責聲明、等級顏色、資訊卡、報告文字呈現（證據編號、數字來源）、媒體標題跳脫、
  各等級過去命中比例、當日重要事件頁（不含本機的個股消息區）、回測頁。
  本檔只讀 results/ 的彙總數字與官方開放資料，不讀 data/、models/（線上版也能使用）。
輸入：results/*.csv、證交所 OpenAPI、媒體 RSS（經 news.py）
輸出：Streamlit 元件
執行：由兩個網站匯入，不單獨執行
"""

import html
import json
import re

import altair as alt
import pandas as pd
import streamlit as st

import agent
import demo_pipeline as dp
import news


# ───────────── 高潛力股清單共用元件（2026-12-05 由 public_app.py 搬來，本機版也使用） ─────────────
SHOW_OPTS = ["前 10 檔", "高潛力全部（前 5%）", "高＋中（前 20%）"]   # 使用者決定：預設只顯示前 10 檔
RULE_SHORT = {"盈餘品質紅旗": "盈餘品質", "估值過高": "估值偏高"}
PUBLIC_PACK = dp.BASE / "public_site" / "data" / "public_pack.json"


@st.cache_data(show_spinner=False)
def load_public_pack():
    """公開分析包（export_public.py 匯出；只有最新一年）→ (meta, {代號: 分析包})；本機版清單用來顯示依據與提醒。"""
    p = json.loads(PUBLIC_PACK.read_text(encoding="utf-8"))
    return p["meta"], {s["stock_id"]: s for s in p["stocks"]}


def reason_text(row):
    """清單的「模型主要依據」：分析包裡讓排名往前的前兩個因素（不代表數值高或低）。
    「產業」幾乎每檔都有，對使用者沒有資訊量，清單不列（分析頁仍完整列出）。"""
    up = [f["feature"] for f in row["factors"] if f["direction"] == "推高" and f["feature"] != "產業"][:2]
    return "、".join(up) if up else "—"


def flag_text(row):
    hit = [RULE_SHORT.get(r["rule"], r["rule"]) for r in row["rules"] if r["triggered"]]
    return "🚩 " + "、".join(hit) if hit else ""


REASON_HELP = "讓這檔排名往前的主要因素（不代表數值高或低；「產業」幾乎每檔都有，不列出）"
FLAG_HELP = "領域規則：盈餘品質紅旗（獲利多半還沒變成現金）、估值偏高"


def track_record_cards():
    """各等級過去實際成為多倍股的比例（三輪回測彙總；由 results/ 計算，不寫死數字）。"""
    tr = level_track_record().groupby("等級")[["家數", "多倍股"]].sum()
    rate = {k: tr.loc[k, "多倍股"] / tr.loc[k, "家數"] for k in tr.index}
    c = st.columns(3)
    with c[0]:
        card("過去「高」等級", f"{rate['高']:.1%}", f"{int(tr.loc['高', '家數'])} 檔中成為多倍股的比例", LEVEL_COLOR["高"])
    with c[1]:
        card("過去「中」等級", f"{rate['中']:.1%}", f"{int(tr.loc['中', '家數'])} 檔中成為多倍股的比例", LEVEL_COLOR["中"])
    with c[2]:
        card("隨便挑一檔", f"{rate['全體（基準）']:.1%}", "全市場平均（對照用）")
    st.caption("數字來自三輪歷史回測。排名前面的股票，成為多倍股的比例比隨便挑高一些，但多數仍然不會；"
               "「高」不一定比「中」準，等級只代表排序，不是保證。")


def suggest_buttons(qs, key_prefix, pending_key, pending_value, disabled=False):
    """「💡 接下來可以問」：點了把問題放進 session_state[pending_key]，由對話區在下一次執行時送出。"""
    st.markdown("**💡 接下來可以問**")
    cols = st.columns(len(qs))
    for i, (col, q) in enumerate(zip(cols, qs)):
        if col.button(q, key=f"{key_prefix}_{i}", width="stretch", disabled=disabled):
            st.session_state[pending_key] = (pending_value, q)
            return True
    return False

DISCLAIMER = "研究與教學用途，不構成投資建議。模型分數未經機率校準，不是上漲機率。"
LEVEL_COLOR = {"高": "#F87171", "中": "#FBBF24", "低": "#94A3B8"}

CSS = """
<style>
.block-container {max-width: 1500px; padding-top: 3.5rem;}
/* 右側對話面板：捲動頁面時停在畫面上 */
div[data-testid="stColumn"]:has(.st-key-chatpane) {position: sticky; top: 4rem; align-self: flex-start;}
/* 訊息區高度跟著視窗：扣掉上方導覽、面板標題與輸入框，輸入框一定留在畫面內 */
.st-key-chatbox {height: calc(100vh - 13rem) !important; min-height: 220px;}
.mbs-card {background: #1A1D24; border: 1px solid #2A2E38; border-radius: 16px; padding: 14px 16px; height: 100%;}
.mbs-card .lbl {color: #9CA3AF; font-size: 0.8rem;}
.mbs-card .val {font-size: 1.6rem; font-weight: 700; line-height: 1.3;}
.mbs-card .sub {color: #6B7280; font-size: 0.75rem;}
.mbs-head {display: flex; align-items: baseline; gap: 12px; flex-wrap: wrap; margin: 0.3rem 0 0.2rem;}
.mbs-head .sid {font-size: 1.7rem; font-weight: 800;}
.mbs-head .nm {font-size: 1.2rem; color: #D1D5DB;}
.mbs-head .meta {font-size: 0.85rem; color: #9CA3AF;}
.mbs-chg-up {color: #EF5350;} .mbs-chg-down {color: #26A69A;}
.cite {color: #60A5FA; font-size: 0.68em; cursor: help; margin-left: 1px;}
.mbs-foot {text-align: center; color: #6B7280; font-size: 0.8rem; margin-top: 1.5rem;}
</style>
"""


def ss():
    """共用頁面用的 session_state（本機版另有自己的 ss() 設定預設值）。"""
    return st.session_state


def card(label, value, sub="", color=None):
    style = f' style="color:{color}"' if color else ""
    st.markdown(f'<div class="mbs-card"><div class="lbl">{label}</div>'
                f'<div class="val"{style}>{value}</div><div class="sub">{sub}</div></div>',
                unsafe_allow_html=True)


# ───────────── 報告文字呈現 ─────────────
CITE_RE = re.compile(r"\[([EW]\d{3}(?:\s*[,，、]\s*[EW]\d{3})*)\]")


def render(text, res):
    """證據編號 [E001] → 小字上標，滑鼠移上去顯示欄位、數值與來源（只改顯示，核對仍用原文）。"""
    ev = {e["evidence_id"]: e for e in res.get("evidence", [])}
    web = res.get("web_items", {})

    def tip(i):
        if i in web:
            w = web[i]
            return f"{i}｜外部資料：{w['date']} {w['stock_id']} {w['name']}｜{w['subject'][:80]}｜{w['source']}"
        e = ev.get(i)
        if not e:
            return i
        return f"{i}｜{e['field']}：{agent.fmt(e['value'], e['unit'], e['field'])}｜{e['source']}"

    def sub(m):
        ids = re.split(r"\s*[,，、]\s*", m.group(1))
        return "".join(f'<sup class="cite" title="{html.escape(tip(i))}">{i}</sup>' for i in ids)

    return CITE_RE.sub(sub, html.escape(str(text), quote=False))


def chat_answer(msg, res, key):
    """對話回答：句中不顯示證據編號（比較好讀），改在下方收合的「數字來源」列出；核對仍以含編號的原文進行。"""
    ids = list(dict.fromkeys(i for g in CITE_RE.findall(msg) for i in re.split(r"\s*[,，、]\s*", g)))
    text = re.sub(r"[ \t]*" + CITE_RE.pattern, "", msg)
    # LLM 有時把條列接在句子後面（「…上市。- 主要…」）：句末後的「- 」補成換行，清單前空一行才會排成條列
    text = re.sub(r"(?<=[。！？；)）])[ \t]*-[ \t]+", "\n- ", text)
    text = re.sub(r"(?<!\n)\n- ", "\n\n- ", text, count=1)
    # 條列後面的結語（不是「- 」開頭）要空一行，否則會被併進最後一個條列
    text = re.sub(r"(\n- [^\n]*)\n(?!- |\n)", r"\1\n\n", text)
    text = re.sub(r"(\n- [^\n]*?[。！？])[ \t]*(這只是[^\n]*)$", r"\1\n\n\2", text)
    st.markdown(text.replace("<", "&lt;").replace(">", "&gt;"))   # 只擋 HTML，保留 Markdown 連結
    if not ids:
        return
    ev = {e["evidence_id"]: e for e in res.get("evidence", [])}
    web = res.get("web_items", {})
    lines = []
    for i in ids:
        if i in ev:
            e = ev[i]
            lines.append(f"- **{e['field']}**：{agent.fmt(e['value'], e['unit'], e['field'])}　"
                         f"<span style='color:#6B7280;font-size:0.8em'>{html.escape(str(e['source']).split('；')[0][:40])}</span>")
        elif i in web:
            w = web[i]
            lines.append(f"- **{w['date']} {w['stock_id']} {w['name']}**：{html.escape(w['subject'][:90])}　"
                         f"<span style='color:#6B7280'>{w['source']}</span>")
    with st.expander(f"📎 數字來源（{len(lines)}）・都已由程式核對"):
        st.markdown("\n".join(lines), unsafe_allow_html=True)


def md_safe(s):
    """媒體標題放進 Markdown 連結文字前，跳脫會破壞語法的字元。"""
    return re.sub(r"([\[\]*_`])", r"\\\1", str(s))


@st.cache_data(show_spinner=False)
def level_track_record():
    """三輪測試年（2018–2020）依潛力等級分組的實際多倍股比例（y_main = 1；UNKNOWN 不計）。
    名次與 agent.score_model 相同：當年評分樣本依 LightGBM 分數由高到低。"""
    saved = dp.BASE / "results" / "e1_level_hits.csv"     # evaluate.run_level_hits()（線上精簡版沒有 models/ 也能讀）
    if saved.exists():
        return pd.read_csv(saved)
    import train
    rows = []
    for n, f in enumerate(train.FOLDS, start=1):
        s = pd.read_parquet(train.MODEL_DIR / f"scores_round{n}.parquet")
        s = s.sort_values(["score_lgbm", "代號"], ascending=[False, True])   # 同分依代號（同 agent.score_year）
        s = s.assign(rank=range(1, len(s) + 1))
        s["等級"] = [agent.potential_level(r, len(s)) for r in s["rank"]]
        s = s[s["y_main"].notna()]
        for lv, g in list(s.groupby("等級")) + [("全體（基準）", s)]:
            rows.append({"輪次": n, "測試年": f["test"], "等級": lv, "家數": len(g), "多倍股": int(g["y_main"].sum())})
    return pd.DataFrame(rows)


# ───────────── 當日重要事件（共用部分；本機版另外加上目前個股的近期消息） ─────────────
@st.cache_data(ttl=3600, show_spinner=False)
def news_events():
    return news.daily_events()


@st.cache_data(ttl=900, show_spinner=False)
def news_media():
    return news.fetch_media()


def page_news():
    st.markdown("### 📰 當日重要事件")
    st.caption("官方：證交所「上市公司每日重大訊息」（政府開放資料），由 Gemini 挑出重要事件，句中的數字與日期都已和原文比對。"
               "媒體：經濟日報、工商時報、TechNews、MoneyDJ 的 RSS，只列標題與連結（這些網站不允許 AI 使用內容，所以不交給 AI 整理）。"
               "新聞是今天的資訊，模型分數與報告都不使用。不是投資建議。")
    with st.spinner("抓取重大訊息與媒體標題…"):
        ev = news_events()
        media, fetched = news_media()
    left, right = st.columns([1.3, 1], gap="large")
    with left:
        with st.container(border=True):
            if ev["status"] == "empty":
                st.caption("目前抓不到重大訊息。")
            else:
                badge = "✅ 已核對" if ev["status"] == "ok" else "🧾 原文主旨（LLM 未使用或未通過核對）"
                st.markdown(f"**📌 重大訊息精選**　<span style='color:#9CA3AF;font-size:0.8rem'>"
                            f"發言日 {ev['date']}｜{badge}</span>", unsafe_allow_html=True)
                if ev.get("llm_error"):          # 不顯示錯誤細節（公開網站不洩漏設定）；只說明目前是原文
                    st.caption("目前無法使用 AI 整理，先列出各公司的原文主旨（每家一則）。")
                fake = {"web_items": ev["wmap"]}
                for e in ev["events"]:
                    cat = e.get("category", "")
                    st.markdown(f"<span style='background:#1F2937;border-radius:6px;padding:1px 8px;font-size:0.75rem;"
                                f"color:#93C5FD'>{html.escape(cat)}</span>　{render(e['text'], fake)}",
                                unsafe_allow_html=True)
                st.caption(f"滑鼠移到藍色編號上可看原文主旨。原文：[公開資訊觀測站 當日重大訊息]({news.OFFICIAL_LINK})")
        all_items = list(ev["wmap"].values())
        with st.expander(f"📄 全部重大訊息（{len(all_items)} 則，發言日 {ev['date']}）"):
            kw = st.text_input("篩選（公司、代號或關鍵字）", key="news_kw_official")
            rows = [x for x in all_items if not kw or kw in f"{x['stock_id']} {x['name']} {x['subject']}"]
            st.dataframe(pd.DataFrame([{"時間": f"{x['time'][:2]}:{x['time'][2:4]}", "代號": x["stock_id"],
                                        "公司": x["name"], "主旨": x["subject"]} for x in rows]),
                         hide_index=True, width="stretch", height=360)
    with right:
        with st.container(border=True):
            st.markdown(f"**📰 媒體頭條**　<span style='color:#9CA3AF;font-size:0.8rem'>"
                        f"更新於 {pd.Timestamp(fetched):%m-%d %H:%M}</span>" if fetched else "**📰 媒體頭條**",
                        unsafe_allow_html=True)
            srcs = st.pills("來源", list(news.MEDIA_FEEDS), selection_mode="multi", default=list(news.MEDIA_FEEDS),
                            key="news_src", label_visibility="collapsed")
            kw2 = st.text_input("篩選標題", key="news_kw_media", placeholder="例如 台積電、AI、半導體")
            items = [m for m in media if m["source"] in (srcs or []) and (not kw2 or kw2 in m["title"])][:40]
            box = st.container(height=520, border=False)
            with box:
                for m in items:
                    st.markdown(f"[{md_safe(m['title'])}]({m['link']})  \n"
                                f"<span style='color:#6B7280;font-size:0.75rem'>{m['source']}　{m['time']}</span>",
                                unsafe_allow_html=True)
                if not items:
                    st.caption("沒有符合的標題。")


# ───────────── 回測成果（DESIGN 2.3 延伸 F6；只讀 results/ 的彙總數字） ─────────────
BLUE, ORANGE, GRAY, BAND = "#338ced", "#e76624", "#6B7280", "#374151"   # 參考色盤深色 slot 1、2；其他為中性色
RESULTS = dp.BASE / "results"


@st.cache_data(show_spinner=False)
def load_results():
    out = {k: pd.read_csv(RESULTS / f"{k}.csv") for k in ("e1_ranking", "e1_random", "e2_portfolio", "e5_sensitivity")}
    net = RESULTS / "e2_portfolio_net.csv"          # evaluate.run_e2_costs()（延伸，扣交易成本）
    out["e2_net"] = pd.read_csv(net) if net.exists() else None
    return out


def _axis():
    return alt.Axis(labelColor="#9CA3AF", titleColor="#9CA3AF", gridColor="#2A2E38", domainColor="#4B5563",
                    tickCount=6, labelOverlap=True)


def e1_chart(r, metric):
    """每輪一列：各方法的指標（點），灰色帶是隨機 1,000 次的第 5～95 百分位，灰線是隨機平均。"""
    rk, rnd = r["e1_ranking"], r["e1_random"]
    d = rk[rk["方法"] != "隨機（1,000 次平均）"][["測試特徵年", "方法", metric]].rename(columns={metric: "值"})
    d["輪"] = d["測試特徵年"].map(lambda y: f"{y} 年")
    d["顏色"] = d["方法"].map(lambda m: "LightGBM（本專題模型）" if m == "LightGBM" else "比較方法")
    band = rnd[rnd["指標"] == metric].assign(輪=lambda x: x["測試特徵年"].map(lambda y: f"{y} 年"))
    y = alt.Y("方法:N", title=None, sort=list(d["方法"].unique()), axis=_axis())
    top = float(max(d["值"].max(), band["第 95 百分位"].max())) * 1.12
    scale = alt.Scale(domain=[0, top])          # 三輪共用同一個 X 軸範圍，才能互相比較
    x = alt.X("值:Q", title=metric, axis=_axis(), scale=scale)
    out = []
    for rnd_name in sorted(d["輪"].unique()):
        dd, bb = d[d["輪"] == rnd_name], band[band["輪"] == rnd_name]
        rect = alt.Chart(bb).mark_rect(color=BAND, opacity=0.6).encode(
            x=alt.X("第 5 百分位:Q", title=metric, axis=_axis(), scale=scale), x2="第 95 百分位:Q",
            tooltip=[alt.Tooltip("第 5 百分位:Q", format=".3f"), alt.Tooltip("第 95 百分位:Q", format=".3f")])
        mean = alt.Chart(bb).mark_rule(color="#9CA3AF", strokeDash=[3, 3]).encode(
            x=alt.X("平均:Q", scale=scale), tooltip=[alt.Tooltip("平均:Q", title="隨機平均", format=".3f")])
        pts = alt.Chart(dd).mark_point(filled=True, size=110, opacity=1).encode(
            x=x, y=y, color=alt.Color("顏色:N", scale=alt.Scale(domain=["LightGBM（本專題模型）", "比較方法"],
                                                               range=[BLUE, "#9CA3AF"]),
                                      legend=alt.Legend(title=None, orient="top", labelColor="#D1D5DB")),
            tooltip=["方法", alt.Tooltip("值:Q", title=metric, format=".3f")])
        out.append(alt.layer(rect, mean, pts).properties(height=150, title=alt.TitleParams(
            f"{rnd_name}（第 {sorted(d['輪'].unique()).index(rnd_name) + 1} 輪）", color="#D1D5DB", anchor="start")))
    return alt.vconcat(*out, spacing=18).configure_view(stroke=None).configure(background="transparent")


def e2_chart(r):
    e2 = r["e2_portfolio"].copy()
    e2["輪"] = e2["測試特徵年"].map(lambda y: f"{y} 年")
    e2["報酬%"] = e2["5 年累積含息報酬"] * 100
    rnd = e2[e2["方法"].str.startswith("隨機")].assign(lo=lambda x: x["報酬第 5 百分位"] * 100,
                                                      hi=lambda x: x["報酬第 95 百分位"] * 100)
    pts = e2[~e2["方法"].str.startswith("隨機")].copy()
    names = {"LightGBM 前 50": "LightGBM 前 50 檔", "邏輯迴歸 前 50": "邏輯迴歸 前 50 檔", "0050 買進持有": "0050 買進持有"}
    pts["方法"] = pts["方法"].map(names)
    y = alt.Y("輪:N", title=None, axis=_axis())
    x = alt.X("報酬%:Q", title="5 年累積含息報酬（%）", axis=_axis())
    rect = alt.Chart(rnd).mark_bar(color=BAND, opacity=0.7).encode(
        x=alt.X("lo:Q", title="5 年累積含息報酬（%）", axis=_axis()), x2="hi:Q", y=y,
        tooltip=[alt.Tooltip("lo:Q", title="隨機 50 檔第 5 百分位", format=".0f"),
                 alt.Tooltip("hi:Q", title="隨機 50 檔第 95 百分位", format=".0f")])
    dots = alt.Chart(pts).mark_point(filled=True, size=130, opacity=1).encode(
        x=x, y=y, shape=alt.Shape("方法:N", legend=None),
        color=alt.Color("方法:N", scale=alt.Scale(domain=list(names.values()), range=[BLUE, "#9CA3AF", ORANGE]),
                        legend=alt.Legend(title=None, orient="top", labelColor="#D1D5DB")),
        tooltip=["輪", "方法", alt.Tooltip("報酬%:Q", title="5 年累積含息報酬（%）", format=".0f"),
                 alt.Tooltip("最大回撤:Q", format=".1%")])
    return alt.layer(rect, dots).properties(height=230).configure_view(stroke=None).configure(background="transparent")


def page_backtest():
    _, mid, _ = st.columns([1, 8, 1])
    with mid:
        st.markdown("### 📊 回測成果")
        st.caption("三輪 walk-forward 測試（測試特徵年 2018、2019、2020，每輪只用 5 年前已揭曉的標記訓練）。"
                   "數字全部讀自 `results/` 的實驗結果（DESIGN 11.5），網站不重新計算。"
                   "三輪的 5 年測試期互相重疊，不是三個獨立實驗。")
        r = load_results()
        e1, rnd = r["e1_ranking"], r["e1_random"]
        lg = e1[e1["方法"] == "LightGBM"].merge(rnd, left_on=["輪次", "測試特徵年"], right_on=["輪次", "測試特徵年"])
        beats = {m: int((lg[lg["指標"] == m][m] > lg[lg["指標"] == m]["第 95 百分位"]).sum())
                 for m in ("Precision@20", "Precision@50", "PR-AUC")}
        e2 = r["e2_portfolio"]
        lg2 = e2[e2["方法"] == "LightGBM 前 50"].set_index("輪次")["5 年累積含息報酬"]
        b2 = e2[e2["方法"] == "0050 買進持有"].set_index("輪次")["5 年累積含息報酬"]
        c = st.columns(3)
        with c[0]:
            card("PR-AUC 勝過隨機", f"{beats['PR-AUC']} / 3 輪", "高於隨機 1,000 次的第 95 百分位")
        with c[1]:
            card("Precision@50 勝過隨機", f"{beats['Precision@50']} / 3 輪", "前 50 名中多倍股比例")
        with c[2]:
            net = r["e2_net"]
            if net is not None:
                lg2 = net[net["方法"] == "LightGBM 前 50"].set_index("輪次")["5 年累積含息報酬（扣成本）"]
                b2 = net[net["方法"] == "0050 買進持有"].set_index("輪次")["5 年累積含息報酬（扣成本）"]
            card("前 50 檔贏過 0050", f"{int((lg2 > b2).sum())} / 3 輪",
                 "5 年累積含息報酬（" + ("扣交易成本" if net is not None else "毛報酬") + "）")

        st.markdown("#### ① 排序品質：模型有沒有把多倍股排在前面（E1）")
        metric = st.segmented_control("指標", ["PR-AUC", "Precision@50", "Precision@20"], default="PR-AUC",
                                      key="bt_metric", label_visibility="collapsed")
        st.altair_chart(e1_chart(r, metric or "PR-AUC"), width="stretch")
        st.caption("灰色帶：隨機選股 1,000 次的第 5～95 百分位；虛線：隨機平均。藍點落在灰色帶右側才算明顯勝過隨機。"
                   "Precision@50＝模型前 50 名中實際成為多倍股的比例；PR-AUC 綜合看整個排序。")
        with st.expander("表格"):
            st.dataframe(e1[["測試特徵年", "方法", "可評估筆數", "正例", "基準正例率", "Precision@20", "Precision@50",
                             "Recall@50", "PR-AUC"]], hide_index=True, width="stretch")

        st.markdown("#### ② 照模型買會怎樣：前 50 檔等權持有 5 年（E2）")
        mode = "毛報酬"
        if r["e2_net"] is not None:
            mode = st.segmented_control("報酬", ["毛報酬", "扣交易成本"], default="扣交易成本", key="bt_cost",
                                        label_visibility="collapsed") or "扣交易成本"
        rr = r
        if mode == "扣交易成本":
            n = r["e2_net"].set_index(["輪次", "方法"])
            e2n = r["e2_portfolio"].copy()
            idx = list(zip(e2n["輪次"], e2n["方法"]))
            e2n["5 年累積含息報酬"] = [n.at[i, "5 年累積含息報酬（扣成本）"] for i in idx]
            e2n["報酬第 5 百分位"] = [n.at[i, "報酬第 5 百分位（扣成本）"] for i in idx]
            e2n["報酬第 95 百分位"] = [n.at[i, "報酬第 95 百分位（扣成本）"] for i in idx]
            rr = dict(r, e2_portfolio=e2n)
        st.altair_chart(e2_chart(rr), width="stretch")
        st.caption("灰色條：隨機挑 50 檔 1,000 次的第 5～95 百分位；期間下市以最後交易價暫估。"
                   + ("扣交易成本：手續費 0.1425% 買賣各一次（不打折）、證交稅股票 0.3%、0050 為 0.1%（`results/e2_portfolio_net.csv`）。"
                      if mode == "扣交易成本" else "毛報酬：未計手續費與稅。"))
        with st.expander("表格"):
            show = e2[["測試特徵年", "進場日", "出場日", "方法", "5 年累積含息報酬", "最大回撤", "期間下市"]].copy()
            st.dataframe(show, hide_index=True, width="stretch", column_config={
                "5 年累積含息報酬": st.column_config.NumberColumn(format="percent"),
                "最大回撤": st.column_config.NumberColumn(format="percent")})

        st.markdown("#### ③ 潛力等級過去的命中比例")
        tr = level_track_record()
        lv = tr.groupby("等級")[["家數", "多倍股"]].sum().reindex(["高", "中", "低", "全體（基準）"]).reset_index()
        lv["比例"] = lv["多倍股"] / lv["家數"] * 100
        lv["順序"] = range(len(lv))
        base = float(lv.loc[lv["等級"] == "全體（基準）", "比例"].iloc[0])
        bars = alt.Chart(lv[lv["等級"] != "全體（基準）"]).mark_bar(color=BLUE, cornerRadiusEnd=4).encode(
            y=alt.Y("等級:N", sort=alt.EncodingSortField("順序"), title=None, axis=_axis()),
            x=alt.X("比例:Q", title="實際成為多倍股的比例（%）", axis=_axis()),
            tooltip=["等級", "家數", "多倍股", alt.Tooltip("比例:Q", format=".1f")])
        rule = alt.Chart(pd.DataFrame({"x": [base], "t": [f"全體基準 {base:.1f}%"]})).encode(x="x:Q")
        st.altair_chart(alt.layer(bars, rule.mark_rule(color="#9CA3AF", strokeDash=[4, 4]),
                                  rule.mark_text(color="#9CA3AF", align="left", dx=4, baseline="top", y=0).encode(text="t:N"))
                        .properties(height=150).configure_view(stroke=None).configure(background="transparent"),
                        width="stretch")
        st.caption("三輪合計。等級依當年全市場名次（前 5% 高、5%～20% 中）。「高」只比基準略高，而且低於「中」：等級只代表相對排序。")

        st.markdown("#### ④ 換一種多倍股定義，結論會變嗎（E5）")
        e5 = r["e5_sensitivity"]
        summ = (e5.groupby("標記")["高於隨機第 95 百分位"].agg(["sum", "count"]).reset_index()
                .rename(columns={"sum": "勝過隨機的次數", "count": "總次數（3 輪 × 4 指標）"}))
        st.dataframe(summ, hide_index=True, width="stretch")
        st.caption("每種定義各自重新訓練 LightGBM（參數不變）。沒有一種定義在三輪都最好；第 2 輪（2019）在所有定義下都沒有勝過隨機。")

        with st.container(border=True):
            st.markdown("**怎麼解讀**")
            st.markdown("- 模型的排序只有部分輪次、部分指標明顯勝過隨機，訊號弱且不穩定。\n"
                        "- 多倍股本來就非常稀少（約 3%），即使排在前面，多數仍不會成為多倍股。\n"
                        "- 這也是為什麼網站把模型分數當作「排序參考」，並一定附上反對證據、相似的失敗案例與不確定性。")
        st.markdown(f'<div class="mbs-foot">ⓘ {DISCLAIMER}</div>', unsafe_allow_html=True)
