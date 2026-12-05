"""
chat_app.py －對話式個股分析網站（第一版，2026-12-01，使用者要求；只在本機執行）

用途：輸入股票 → 看 K 線與模型評分 → 產生 Agent 報告 → 對話追問。
  版面依使用者提供的範本（深色、上方搜尋、K 線圖、主要按鈕、導覽列）重新設計；
  功能沿用 agent.py（Algorithm 1）：數字一律由程式計算，LLM 只整理文字，報告與追問都經數字核對。
  12-05 加入線上版的改善：清單預設前 10 檔（前 10／高全部／高＋中）、各等級過去命中比例、最新一年的模型主要依據與規則提醒、
  更多篩選、三步驟引導；分析頁回清單／上一檔／下一檔、「接下來可以問」按鈕、白話用詞（共用元件在 site_common.py）。
  分頁：首頁（搜尋＋高潛力股清單，DESIGN 2.3 延伸 F5）、分析（K 線、評分卡、多倍股雷達、報告、右側可收合的對話）、
        新聞（網路查詢，尚未開放）、歷史（本次開啟後分析過的股票）
  多倍股雷達與清單只顯示程式計算的統計，不進 LLM 證據包、不改模型與標記。
  追問：報告證據＋方法說明（knowledge/methodology.md）＋查詢工具 compare_industry、feature_history（DESIGN 3.1）；
  尚不含網路查詢。
  K 線圖只畫到分析日（時間一致性，DESIGN 5.5）；股價為 FinMind 原始資料，只在本機顯示。

輸入：使用者操作；data/dataset.parquet、data/live_features.parquet、models/、data/raw/ 或 cache/（股價）
輸出：網頁
執行：streamlit run local_site/chat_app.py --server.address localhost --server.port 8503 --theme.base dark
     （與線上版共用的版面、回測頁、當日重要事件頁在根目錄的 site_common.py）
頁面須顯示：研究與教學用途，不構成投資建議。
"""

import datetime as _dt

import altair as alt
import pandas as pd
import streamlit as st

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # 專案根目錄：共用模組 agent.py、news.py、site_common.py 在這裡
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import agent  # noqa: E402
import demo_pipeline as dp  # noqa: E402
import news  # noqa: E402
from site_common import (CSS, DISCLAIMER, FLAG_HELP, LEVEL_COLOR, REASON_HELP, SHOW_OPTS, card,  # noqa: E402
                         chat_answer, flag_text, level_track_record, load_public_pack, md_safe, news_media,
                         page_backtest, reason_text, render, suggest_buttons, track_record_cards)
from site_common import page_news as common_page_news  # noqa: E402

UP, DOWN = "#EF5350", "#26A69A"          # 台股慣例：漲紅、跌綠
STATUS = {
    "ok": ("✅ 通過", "LLM 報告，每個數字都已與證據核對"),
    "template": ("🧾 模板", "程式產生的報告（尚未呼叫 LLM，或 LLM 三輪未通過核對）"),
    "limited": ("➖ 不評分", "此分析日沒有已揭曉的訓練標記，只列特徵與規則"),
}


# ───────────── 資料與狀態 ─────────────
@st.cache_data(show_spinner=False)
def stock_list():
    df = agent.all_features()
    names = df.sort_values("特徵年").drop_duplicates("代號", keep="last").set_index("代號")["名稱"]
    years = df.groupby("代號")["特徵年"].apply(lambda s: sorted(s.tolist()))
    return names.sort_index(), years


@st.cache_data(show_spinner=False)
def prices(stock_id):
    """本機的全部日 K（只用於畫圖；模型與報告的特徵另由 agent.py 依分析日計算）。"""
    p = dp.load("TaiwanStockPrice", stock_id)
    p = p[p["close"] > 0]
    return p[["date", "open", "max", "min", "close", "Trading_Volume"]].sort_values("date")


def ss():
    s = st.session_state
    s.setdefault("results", {})     # (代號, 年, 是否用 LLM) → run_analysis 結果
    s.setdefault("llm_on", set())   # 已按「產生分析報告」的 (代號, 年)
    s.setdefault("chats", {})       # (代號, 年) → [(角色, 訊息)]
    s.setdefault("history", [])     # 分析過的 (代號, 年, 名稱, 等級, 時間)
    return s


def get_result(sid, year):
    s = ss()
    use_llm = (sid, year) in s["llm_on"]
    key = (sid, year, use_llm)
    if key not in s["results"]:
        s["results"][key] = agent.run_analysis(sid, year, use_llm=use_llm)
    return s["results"][key]


def select(sid, year):
    s = ss()
    s["sid"], s["year"] = sid, year
    names, _ = stock_list()
    if not any(h[0] == sid and h[1] == year for h in s["history"]):
        s["history"].insert(0, (sid, year, names.get(sid, sid), None, _dt.datetime.now().strftime("%H:%M")))


def handle_search(text):
    """代號、名稱、日期由程式解析（agent.parse_query），不交給 LLM。"""
    if not text or not text.strip():
        return "請輸入股票代號或名稱。"
    sid, qdate, cands = agent.parse_query(text)
    if sid is None:
        return (f"找到多個股票 {cands}，請只輸入一檔。" if len(cands) > 1
                else f"找不到「{text}」，請輸入上市公司代號或名稱，例如 2330 或 台積電。")
    _, years = stock_list()
    if qdate is not None:
        year, msg = agent.resolve_feature_year(qdate)
        if year is None:
            return msg
        if year not in years[sid]:
            return f"{sid} 在 {year} 年不在樣本中，可分析的年份：{years[sid][0]}–{years[sid][-1]}。"
    else:
        year = years[sid][-1]
    select(sid, year)
    return None


def search_box(key):
    with st.form(key, border=False):
        c1, c2 = st.columns([5, 1])
        text = c1.text_input("搜尋股票", placeholder="🔍 搜尋股票…（例如 2330、台積電、2330 2022-05-01）",
                             label_visibility="collapsed")
        go = c2.form_submit_button("分析", type="primary", width="stretch")
    if go:
        err = handle_search(text)
        if err:
            st.warning(err)
            return False
        return True
    return False


# ───────────── K 線圖 ─────────────
def resample(p, freq):
    if freq == "日":
        return p
    rule = {"週": "W-FRI", "月": "ME"}[freq]
    g = p.set_index("date").resample(rule)
    out = pd.DataFrame({"open": g["open"].first(), "max": g["max"].max(), "min": g["min"].min(),
                        "close": g["close"].last(), "Trading_Volume": g["Trading_Volume"].sum()}).dropna()
    return out.reset_index()


def kline(p, as_of):
    """K 線＋成交量。分析日之後的部分加淡藍底色、K 棒變淡，並在分析日畫一條虛線。"""
    p = p.reset_index(drop=True)
    p = p.assign(dir=(p["close"] >= p["open"]).map({True: "漲", False: "跌"}), vol=p["Trading_Volume"] / 1000,
                 d=p["date"].dt.strftime("%Y-%m-%d"), 時段=(p["date"] > pd.Timestamp(as_of)).map(
                     {True: "分析日之後", False: "分析當時看得到"}))
    color = alt.Color("dir:N", scale=alt.Scale(domain=["漲", "跌"], range=[UP, DOWN]), legend=None)
    opacity = alt.Opacity("時段:N", scale=alt.Scale(domain=["分析當時看得到", "分析日之後"], range=[1.0, 0.45]),
                          legend=None)
    # X 軸只排交易日（序數軸），週末與春節等休市日不留空白；domain 固定順序，圖層疊加時才不會亂序
    ticks = sorted({p["d"].iloc[int(round(i))] for i in (k * (len(p) - 1) / 5 for k in range(6))})
    x = alt.X("d:O", title=None, sort=None, scale=alt.Scale(domain=list(p["d"])),
              axis=alt.Axis(values=ticks, labelAngle=0, labelColor="#9CA3AF", ticks=False, domain=False))
    tip = [alt.Tooltip("date:T", title="日期"), alt.Tooltip("open:Q", title="開"), alt.Tooltip("max:Q", title="高"),
           alt.Tooltip("min:Q", title="低"), alt.Tooltip("close:Q", title="收"),
           alt.Tooltip("vol:Q", title="成交量（張）", format=",.0f"), alt.Tooltip("時段:N", title="時段")]
    base = alt.Chart(p).encode(x=x, color=color, opacity=opacity, tooltip=tip)
    y = alt.Y("min:Q", title=None, scale=alt.Scale(zero=False), axis=alt.Axis(orient="right", labelColor="#9CA3AF"))
    after = p[p["時段"] == "分析日之後"]
    layers_top, layers_vol = [], []
    if len(after):
        shade = alt.Chart(after).mark_rect(color="#60A5FA", opacity=0.10).encode(x=x)
        cut = p[p["date"] <= pd.Timestamp(as_of)]["d"]
        line = alt.Chart(pd.DataFrame({"d": [cut.iloc[-1]] if len(cut) else [], "t": ["分析日"]})).encode(x=x)
        rule = line.mark_rule(color="#93C5FD", strokeDash=[4, 4])
        label = line.mark_text(color="#93C5FD", align="left", dx=4, dy=-140, fontSize=11).encode(text="t:N")
        layers_top, layers_vol = [shade, rule, label], [shade, rule]
    candle = alt.layer(*layers_top, base.mark_rule().encode(y=y, y2="max:Q"),
                       base.mark_bar().encode(y="open:Q", y2="close:Q")).properties(height=300)
    vol = alt.layer(*layers_vol, base.mark_bar().encode(
        y=alt.Y("vol:Q", title=None, axis=alt.Axis(orient="right", format="~s", labelColor="#9CA3AF")))
    ).properties(height=80)
    return alt.vconcat(candle, vol, spacing=4).configure_view(stroke=None).configure(background="transparent")


def chart_section(sid, as_of, latest_year):
    p = prices(sid)
    if p.empty:
        st.caption("沒有股價資料。")
        return
    t = pd.Timestamp(as_of)
    c1, c2, c3 = st.columns([1, 1.3, 1])
    freq = c1.segmented_control("K 線", ["日", "週", "月"], default="日", key="freq", label_visibility="collapsed")
    span = c2.segmented_control("期間", ["3 個月", "1 年", "3 年", "5 年"], default="1 年", key="span",
                                label_visibility="collapsed")
    # 最新一年的分析日：之後的走勢就是「到今天為止」，預設顯示；過去年份的之後走勢屬於事後結果，預設不顯示
    show_after = c3.toggle("顯示分析日之後", value=latest_year, key=f"after_{sid}_{as_of}")
    months = {"3 個月": 3, "1 年": 12, "3 年": 36, "5 年": 60}[span or "1 年"]
    p = p[p["date"] > t - pd.DateOffset(months=months)]
    if not show_after:
        p = p[p["date"] <= t]
    st.altair_chart(kline(resample(p, freq or "日"), as_of), width="stretch")
    last = p["date"].max()
    note = (f"淡藍底色是分析日 {as_of} 之後的走勢（資料到 {last:%Y-%m-%d}），模型與報告都沒有使用。"
            if show_after and last > t else f"只畫到分析日 {as_of}（分析當時看得到的資料）。")
    st.caption(note + "成交量單位：張。")


# ───────────── 報告 ─────────────
def bullets(title, items, res):
    if items:
        st.markdown(f"**{title}**")
        st.markdown("\n".join(f"- {render(it['text'] if isinstance(it, dict) else it, res)}" for it in items),
                    unsafe_allow_html=True)


def report_section(res, use_llm=False):
    rep = res["report"]
    badge, why = STATUS.get(res["status"], (res["status"], ""))
    if use_llm and res["status"] != "limited":   # 白話摘要：只在按下「產生分析報告」後產生（同樣經數字核對）
        key = ("plain", res["stock_id"], res["as_of"])
        s = ss()
        if key not in s:
            with st.spinner("整理白話重點…"):
                try:
                    s[key] = agent.plain_summary(res)
                except agent.LLMError:
                    s[key] = None
        if s[key]:
            with st.container(border=True):
                st.markdown("#### 📌 白話重點")
                chat_answer(s[key], res, key=f"plain_{res['stock_id']}_{res['as_of']}")
    with st.container(border=True):
        st.markdown(f"#### 📝 Agent 分析報告　<span style='font-size:0.8rem;color:#9CA3AF'>{badge}｜{why}</span>",
                    unsafe_allow_html=True)
        if res.get("llm_error"):
            st.warning(f"LLM 無法使用：{res['llm_error']}；改用模板報告。")
        st.markdown(render(rep["summary"], res), unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            bullets("👍 支持證據", rep.get("supporting"), res)
        with c2:
            bullets("⚠️ 反對證據與注意事項", rep.get("opposing"), res)
        bullets("📚 相似案例", rep.get("cases"), res)
        bullets("🚩 領域規則", rep.get("rules"), res)
        bullets("❓ 不確定性", rep.get("uncertainty"), res)
        st.caption("藍色小字是證據編號，滑鼠移上去可看數值與來源；完整清單在下方「證據表」。")
    details(res)


def case_cards(items):
    cols = st.columns(agent.K_CASES)
    for col, cs in zip(cols, items):
        with col.container(border=True):
            ret = f"{cs['return_5y']:+.1%}" if cs["return_5y"] is not None else "缺值"
            st.markdown(f"**{cs['stock_id']} {cs['name'].replace('*', '＊')}**　{cs['year']} 年")
            st.markdown(f"之後 5 年含息報酬 **{ret}**")
            st.caption(f"{cs['industry']}｜距離 {cs['distance']:.3f}")


# ───────────── 多倍股雷達（只顯示程式計算的統計，不進 LLM 證據包，不改模型與標記） ─────────────
@st.cache_data(show_spinner=False)
def labeled_dataset():
    return pd.read_parquet(agent.DATASET)


def radar_section(sid, year, res):
    sc, feats = res["score"], res["features"]
    t = dp.feature_date(year)
    with st.container(border=True):
        st.markdown("#### 🚀 多倍股雷達")
        st.caption("多倍股＝之後 5 年含息報酬全市場前 5%，且營收 5 年年複合成長 ≥ 10%（主要標記）。"
                   "本區數字都由程式從資料集與測試結果計算，不經過 LLM。")

        # ① 全市場位置
        st.markdown("**① 在當年全市場的位置**")
        if sc.get("ok"):
            pct = sc["rank"] / sc["n"]
            pos = max(0.5, 100 - pct * 100)
            st.markdown(
                f'<div style="position:relative;height:14px;border-radius:7px;background:linear-gradient(90deg,'
                f'#334155 0%,#334155 80%,#B45309 80%,#B45309 95%,#B91C1C 95%,#B91C1C 100%);margin:6px 0 4px">'
                f'<div style="position:absolute;left:calc({pos:.2f}% - 7px);top:-3px;width:14px;height:20px;'
                f'border-radius:4px;background:#F9FAFB;border:2px solid #111827"></div></div>'
                f'<div style="display:flex;justify-content:space-between;color:#9CA3AF;font-size:0.75rem">'
                f'<span>後段</span><span>前 20%（中）</span><span>前 5%（高）</span></div>',
                unsafe_allow_html=True)
            st.markdown(f"排第 **{sc['rank']} / {sc['n']}**，約為前 **{pct:.1%}**，潛力等級 **{sc['level']}**。")
        else:
            st.caption(sc.get("reason", "此分析日不評分。"))

        # ② 等級的過去表現
        st.markdown("**② 各等級過去實際成為多倍股的比例（三輪回測）**")
        tr = level_track_record()
        order = ["高", "中", "低", "全體（基準）"]
        table = []
        for lv in order:
            g = tr[tr["等級"] == lv]
            row = {"等級": lv}
            for _, r in g.iterrows():
                row[f"{r['測試年']} 年"] = f"{r['多倍股']}/{r['家數']}（{r['多倍股'] / r['家數']:.1%}）"
            k, m = g["多倍股"].sum(), g["家數"].sum()
            row["合計"] = f"{k}/{m}（{k / m:.1%}）"
            table.append(row)
        st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
        st.caption("各輪模型只用測試年 5 年以前已揭曉的標記訓練（DESIGN 5.6）。比例＝實際成為多倍股家數／可判定家數；"
                   "即使是「高」等級，多數股票也沒有成為多倍股，等級只代表相對排序。這是事後回測結果，分析當時看不到。")

        # ③ 與過去多倍股比較
        st.markdown("**③ 和過去的多倍股比一比**")
        d = labeled_dataset()
        pool = d[(pd.to_datetime(d["標記揭曉日"]) <= t) & d["y_main"].notna()]
        winners = pool[pool["y_main"] == 1]
        if winners.empty:
            st.caption(f"{t:%Y-%m-%d} 時還沒有結果已揭曉的多倍股（最早在 2018 年 4 月底揭曉 2013 年的結果）。")
        else:
            rows = []
            f = feats["features"]
            for k in agent.NUMERIC:
                v, u = f[k]["value"], agent.unit_of(k)
                mw, ma = winners[k].median(), pool[k].median()
                iqr = pool[k].quantile(0.75) - pool[k].quantile(0.25)
                # 多倍股中位數與全體中位數差距小於全體四分位距的 10%：視為差不多，不判斷方向
                tilt = "差不多" if not (abs(mw - ma) >= 0.1 * iqr > 0) else ("偏高" if mw > ma else "偏低")
                same = "—"
                if tilt != "差不多" and v is not None and pd.notna(v) and v != ma:
                    same = "✅ 同方向" if (mw - ma) * (v - ma) > 0 else "✖ 反方向"
                rows.append({"特徵": k, "這檔": agent.fmt(v, u, k), "過去多倍股中位數": agent.fmt(mw, u, k),
                             "全體中位數": agent.fmt(ma, u, k), "多倍股傾向": tilt, "這檔與多倍股": same})
            out = pd.DataFrame(rows)
            st.dataframe(out, hide_index=True, width="stretch")
            n_dir = (out["多倍股傾向"] != "差不多").sum()
            n_same = (out["這檔與多倍股"] == "✅ 同方向").sum()
            st.caption(f"過去多倍股：特徵年 {int(pool['特徵年'].min())}–{int(pool['特徵年'].max())}、"
                       f"結果在 {t:%Y-%m-%d} 前已揭曉的 {len(winners)} 筆（全體 {len(pool):,} 筆可判定）。"
                       f"「多倍股傾向」：多倍股中位數比全體高或低（差距小於全體四分位距的 10% 視為差不多）；"
                       f"「同方向」：這檔相對全體中位數也偏向同一邊。有傾向的 {n_dir} 項中，{n_same} 項同方向。"
                       "這是描述，不是預測。")

        # ④ 最像的過去多倍股
        st.markdown("**④ 最像它的過去多倍股**")
        if res["cases"].get("success"):
            case_cards(res["cases"]["success"])
            st.caption("kNN：10 項特徵當年百分位排名的歐氏距離，只用結果已揭曉的樣本、排除本公司。相似不代表會有相同結果。")
        else:
            st.caption(res["cases"].get("note") or "此時點尚無已揭曉的歷史案例。")

        # ⑤ 事後揭曉
        hit = d[(d["代號"] == sid) & (d["特徵年"] == year)]
        if len(hit):
            r = hit.iloc[0]
            st.markdown("**⑤ 事後揭曉：之後 5 年實際怎麼了**")
            label = {1: "✅ 成為多倍股", 0: "❌ 沒有成為多倍股"}.get(
                None if pd.isna(r["y_main"]) else int(r["y_main"]), "➖ 無法判定")
            c = st.columns(4)
            with c[0]:
                card("結果", label, f"揭曉日 {pd.Timestamp(r['標記揭曉日']):%Y-%m-%d}")
            with c[1]:
                ret = r["5 年含息報酬"]
                card("5 年含息報酬", f"{ret:+.0%}" if pd.notna(ret) else "缺值",
                     f"同期 0050 {r['0050 同期含息報酬']:+.0%}" if pd.notna(r["0050 同期含息報酬"]) else "")
            with c[2]:
                rk = r["報酬排名"]
                card("報酬排名", f"{int(rk)}" if pd.notna(rk) else "—",
                     f"/ {int(r['可排名母體'])} 家，前 5% 才算" if pd.notna(r["可排名母體"]) else "")
            with c[3]:
                cg = r["營收 CAGR"]
                card("營收 5 年 CAGR", f"{cg:.1%}" if pd.notna(cg) else "—", "≥ 10% 才算")
            if isinstance(r["標記說明"], str) and r["標記說明"]:
                st.caption(f"說明：{r['標記說明']}")
            st.caption("⚠️ 這是分析日之後才知道的結果，只用來事後檢驗；模型、報告與對話都不會使用。")


def details(res):
    sc, feats = res["score"], res["features"]
    with st.expander("📊 特徵貢獻（SHAP）與領域規則"):
        if sc.get("ok"):
            f = feats["features"]
            rows = [{"特徵": s["feature"],
                     "數值": agent.fmt(f[s["feature"]]["value"], f[s["feature"]]["unit"], s["feature"])
                     if s["feature"] in f else feats["industry"],
                     "貢獻": s["value"], "方向": "推高" if s["value"] > 0 else "拉低"} for s in sc["shap"]]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                         column_config={"貢獻": st.column_config.NumberColumn(format="%+.3f")})
            st.caption("貢獻為 log-odds 單位，描述模型依賴哪些特徵，不是經濟因果。")
        for r in res["rules"].get("rules", []):
            icon = {True: "🚩", False: "✅", None: "➖"}[r["triggered"]]
            st.markdown(f"{icon} **{r['rule']}**：{r['reason']}")
    if res["cases"].get("failure"):
        with st.expander("🕰️ 相似但沒有成為多倍股的案例（結果已揭曉）"):
            case_cards(res["cases"]["failure"])
            st.caption("相似不代表會有相同結果。")
    with st.expander("🔎 證據表與核對紀錄"):
        for a in res.get("attempts", []):
            st.markdown(f"第 {a['attempt']} 輪核對：" + ("通過" if not a["errors"] else f"{len(a['errors'])} 個問題"))
        ev = pd.DataFrame(res["evidence"])
        ev["顯示"] = [agent.fmt(v, u, f) for v, u, f in zip(ev["value"], ev["unit"], ev["field"])]
        st.dataframe(ev[["evidence_id", "field", "顯示", "source"]], hide_index=True, width="stretch")
        st.caption(f"模型：{res['model']}　提示詞版本：{res['prompt_version']}　工具呼叫 {res['tool_calls']} 次")


# ───────────── 對話 ─────────────
def chat_section(sid, year, res):
    """右側可收合的對話面板（固定高度、可捲動；跟著頁面停在畫面上）。"""
    s = ss()
    with st.container(key="chatpane", border=True):
        t1, t2 = st.columns([3, 1], vertical_alignment="center")
        t1.markdown(f"**💬 對話**　<span style='color:#9CA3AF;font-size:0.8rem'>{sid} {res['name']}</span>",
                    unsafe_allow_html=True)
        if t2.button("收起 ▸", key="chat_close", help="收起對話，讓分析區變寬"):
            s["chat_open"] = False
            st.rerun()
        history = s["chats"].setdefault((sid, year), [])
        box = st.container(height=400, border=False, key="chatbox")   # 實際高度由 CSS 依視窗調整
        with box:
            if not history:
                st.caption("可以追問報告內容，例如「為什麼估值過高？」「哪個特徵影響最大？」；"
                           "也可以問方法，例如「門檻怎麼算？」「距離是什麼？」「為什麼這樣訓練？」；"
                           "也可以問「同業比較」「這幾年的變化」「最近有什麼新聞」（新聞只用於最新一年的分析日）；"
                           "輸入另一檔股票會直接切換。")
            for i, (role, msg) in enumerate(history):
                with st.chat_message(role):
                    if role == "user":
                        st.markdown(msg.replace("<", "&lt;").replace(">", "&gt;"))
                    else:
                        chat_answer(msg, res, key=f"src_{sid}_{year}_{i}")
        q = st.chat_input("問點什麼…", key="chat_q")
    pending = s.pop("pending_q", None)
    if not q and pending and pending[0] == (sid, year):
        q = pending[1]
    if not q:
        return
    with box:
        st.chat_message("user").write(q)
        with st.spinner("Agent 思考中…"):
            out = agent.analyze(q, session=res)
    plan = out.get("plan", {})
    if plan.get("intent") == "analyze" and out.get("stock_id"):
        y = int(out["as_of"][:4])
        s["results"][(out["stock_id"], y, True)] = out
        s["llm_on"].add((out["stock_id"], y))
        select(out["stock_id"], y)
        st.rerun()
    history.append(("user", q))
    if out.get("answer"):                     # 對話紀錄交給下一輪追問（agent.follow_up 讀 session["chat_history"]）
        res.setdefault("chat_history", []).extend([("user", q), ("assistant", out["answer"])])
    if out.get("status") == "clarify":
        history.append(("assistant", out["message"]))
    elif out.get("external"):
        msg = out["answer"]
        used = [{"company_profile": "公開資訊觀測站公司基本資料", "company_news": "證交所重大訊息"}[t]
                for t in out.get("tools_ran", [])]
        if used and out.get("official"):
            msg += f"\n\n🌐 外部資料：{'、'.join(used)}（回答中的數字與日期已和原文比對）；不是投資建議。"
        if out.get("media"):
            msg += "\n\n**相關媒體標題**（程式依名稱比對，未經 AI 整理）：\n" + "\n".join(
                f"- [{md_safe(m['title'])}]({m['link']})　{m['source']} {m['time']}" for m in out["media"])
        history.append(("assistant", msg))
    elif "answer" in out:
        history.append(("assistant", out["answer"]))
    else:
        history.append(("assistant", "這個問題請改用上方的搜尋重新分析。"))
    st.rerun()


# ───────────── 分頁 ─────────────
def page_home():
    _, mid, _ = st.columns([1, 8, 1])
    with mid:
        st.markdown("## 📈 Multibagger Scout")
        st.caption("輸入一檔台股上市公司，Agent 只用分析當時已公開的資料，評估它未來 5 年成為「基本面驅動暴漲股」的潛力，"
                   "並用證據、相似案例與領域規則說明理由。")
        st.info("**怎麼用：** ① 在下方清單點一檔股票（或在搜尋框輸入代號、名稱，可加日期例如 `2330 2022-05-01`）"
                "　→　② 看 K 線、評分與雷達，按「產生分析報告」　→　③ 點「接下來可以問」或在右側直接問 AI")
        if search_box("home_search"):
            st.switch_page(PAGES["analysis"])
        screener()
        st.markdown(f'<div class="mbs-foot">ⓘ {DISCLAIMER}</div>', unsafe_allow_html=True)


# ───────────── 首頁：高潛力股清單（全市場篩選，DESIGN 2.3 延伸 F5；只在本機） ─────────────
@st.cache_data(show_spinner=False)
def screen_year(year):
    """當年全部評分樣本的模型分數與名次（agent.score_year，與個股分析同一模型、同一排名）＋特徵；
    特徵年 ≤ 2020 時另附事後結果（只用來事後檢驗，不影響排名）。"""
    out = agent.score_year(year)
    if out is None:
        return None
    scores, _, info = out
    f = agent.all_features()
    f = f[f["特徵年"] == year][["代號", "產業", "ROE", "年營收成長率", "毛利率", "本益比", "市值（億元）"]]
    df = scores.merge(f, on="代號").sort_values("名次")
    n = len(df)
    df["等級"] = [agent.potential_level(r, n) for r in df["名次"]]
    d = labeled_dataset()
    d = d[d["特徵年"] == year][["代號", "y_main", "5 年含息報酬"]]
    df = df.merge(d, on="代號", how="left")
    return df, n, info


def screener():
    s = ss()
    names, years = stock_list()
    all_years = sorted({y for v in years for y in v if y >= 2018})
    st.markdown("#### 🚀 高潛力股清單")
    st.caption(f"模型每年 4 月底用當時已公開的資料替全市場排名；最新一年的排名依 "
               f"{dp.feature_date(all_years[-1]):%Y-%m-%d} 的資料，不是今天的股價。")
    track_record_cards()
    c1, c2 = st.columns([1.2, 2])
    year = c1.selectbox("分析日", all_years[::-1], format_func=lambda y: f"{dp.feature_date(y):%Y-%m-%d}",
                        key="screen_year", help="過去年份可以對照 5 年後的事後結果，檢驗模型")
    s.setdefault("screen_show", SHOW_OPTS[0])            # 用 session_state 給預設值，回清單時才能保留選擇
    mode = c2.segmented_control("顯示", SHOW_OPTS, key="screen_show") or SHOW_OPTS[0]
    with st.spinner("計算全市場模型分數…"):
        res = screen_year(year)
    if res is None:
        st.caption("此分析日不評分。")
        return
    df, n, info = res
    keep = ["高", "中"] if mode == SHOW_OPTS[2] else ["高"]
    view = df[df["等級"].isin(keep)].copy()
    # 條件篩選（DESIGN 2.1 F5）：只縮小清單，名次與等級仍是全市場排名
    with st.expander("更多篩選（產業、市值）"):
        f1, f2 = st.columns([2, 1])
        inds = f1.multiselect("產業", sorted(view["產業"].dropna().unique()), key=f"screen_ind_{year}",
                              placeholder="全部產業")
        cap = f2.selectbox("最低市值", [0, 50, 100, 300, 1000], key="screen_cap",
                           format_func=lambda v: "不限" if v == 0 else f"{v:,} 億元以上")
    if inds:
        view = view[view["產業"].isin(inds)]
    if cap:
        view = view[view["市值（億元）"] >= cap]
    n_all = len(view)
    view = view.sort_values("名次")
    if mode == SHOW_OPTS[0]:
        view = view.head(10)
    if view.empty:
        st.caption("沒有符合條件的股票。")
        return
    known = view["y_main"].notna().any()
    show = pd.DataFrame({
        "名次": view["名次"], "代號": view["代號"], "名稱": view["名稱"], "產業": view["產業"], "等級": view["等級"],
        "模型分數": view["score"], "ROE": view["ROE"] * 100, "年營收成長率": view["年營收成長率"] * 100,
        "毛利率": view["毛利率"] * 100, "本益比": view["本益比"], "市值（億元）": view["市值（億元）"]})
    meta, pack = load_public_pack()
    if year == meta["year"]:              # 公開分析包只有最新一年（與線上版同一份），過去年份不顯示
        show.insert(5, "模型主要依據", [reason_text(pack[x]) if x in pack else "—" for x in view["代號"]])
        show.insert(6, "提醒", [flag_text(pack[x]) if x in pack else "" for x in view["代號"]])
    if known:
        show["事後：多倍股？"] = view["y_main"].map({1: "✅ 是", 0: "❌ 否"}).fillna("➖ 無法判定")
        show["事後：5 年含息報酬"] = view["5 年含息報酬"] * 100
    more = f"（符合條件共 {n_all} 家，可在「顯示」選全部）" if mode == SHOW_OPTS[0] and n_all > len(view) else ""
    st.caption(f"{dp.feature_date(year):%Y-%m-%d} 全市場 {n} 家評分樣本，顯示 {len(view)} 家{more}（名次是全市場排名）。"
               f"模型：訓練特徵年 {info['train_years'][0]}–{info['train_years'][-1]}；{info['tested']}。"
               "**點一列就能開啟分析。**")
    s["nav_list"] = (year, list(view["代號"]))           # 分析頁的「上一檔／下一檔」照這個順序
    pct = st.column_config.NumberColumn(format="%.1f%%")
    sel = st.dataframe(
        show, hide_index=True, width="stretch", height=min(38 * (len(show) + 1), 560),
        on_select="rerun", selection_mode="single-row", key=f"screen_tbl_{year}_{mode}_{cap}_{len(inds)}",
        column_config={"模型分數": st.column_config.NumberColumn(format="%.3f"), "ROE": pct, "年營收成長率": pct,
                       "毛利率": pct, "本益比": st.column_config.NumberColumn(format="%.1f"),
                       "市值（億元）": st.column_config.NumberColumn(format="localized"),
                       "事後：5 年含息報酬": st.column_config.NumberColumn(format="%+.0f%%"),
                       "模型主要依據": st.column_config.TextColumn(help=REASON_HELP),
                       "提醒": st.column_config.TextColumn(help=FLAG_HELP)})
    if known:
        lab = view[view["y_main"].notna()]
        hit = int(lab["y_main"].sum())
        base = df[df["y_main"].notna()]
        st.caption(f"⚠️ 事後揭曉（分析當時看不到，不影響排名）：清單中可判定的 {len(lab)} 家有 {hit} 家成為多倍股"
                   f"（{hit / len(lab):.1%}）；全市場可判定 {len(base)} 家的比例為 {base['y_main'].mean():.1%}。")
    else:
        st.caption("結果要 5 年後才揭曉；等級只代表相對排序，過去回測中「高」等級多數沒有成為多倍股。")
    rows = sel.selection.rows if sel and sel.selection else []
    if rows:
        sid = show.iloc[rows[0]]["代號"]
        select(sid, year)
        st.switch_page(PAGES["analysis"])


def _goto(sid, year):
    select(sid, year)


def nav_bar(sid, year):
    """回清單、上一檔、下一檔（照首頁清單目前的篩選與順序；只在同一個分析日有效）。"""
    nav_year, lst = ss().get("nav_list", (None, []))
    i = lst.index(sid) if nav_year == year and sid in lst else None
    c = st.columns([1.2, 1, 1, 3])
    if c[0].button("← 回清單", width="stretch"):
        st.switch_page(PAGES["home"])
    if i is not None:
        c[1].button("◀ 上一檔", width="stretch", disabled=i == 0, on_click=_goto,
                    args=(lst[i - 1] if i > 0 else sid, year))
        c[2].button("下一檔 ▶", width="stretch", disabled=i == len(lst) - 1, on_click=_goto,
                    args=(lst[i + 1] if i < len(lst) - 1 else sid, year))
        c[3].caption(f"清單第 {i + 1} / {len(lst)} 檔")


def local_suggestions(res, year):
    """「接下來可以問」：程式依分析結果產生（不用 LLM）。公告是今天的資訊，只在最新一年的分析日提供（DESIGN 5.5）。"""
    rules_out = (res.get("rules") or {}).get("rules", [])
    hit = [r["rule"] for r in rules_out if r.get("triggered")]
    return ["為什麼它排在前面？",
            f"「{hit[0]}」是什麼意思？要擔心嗎？" if hit else "有什麼風險要注意？",
            "跟同產業比起來呢？",
            "它最近有什麼公告？" if year == agent.LAST_YEAR else "這幾年的變化如何？"]


def page_analysis():
    s = ss()
    s.setdefault("chat_open", True)
    top1, top2 = st.columns([5, 1], vertical_alignment="bottom")
    with top1:
        search_box("analysis_search")
    if "sid" not in s:
        st.info("請先在上方輸入股票代號或名稱。")
        return
    if not s["chat_open"] and top2.button("💬 開啟對話", key="chat_open_btn", width="stretch"):
        s["chat_open"] = True
        st.rerun()
    sid, year = s["sid"], s["year"]
    nav_bar(sid, year)
    if s["chat_open"]:
        main_col, side_col = st.columns([1.8, 1], gap="medium")
    else:
        main_col, side_col = st.container(), None
    with main_col:
        res = analysis_main(sid, year)
    if res is not None and side_col is not None:
        with side_col:
            chat_section(sid, year, res)


def analysis_main(sid, year):
    s = ss()
    names, years = stock_list()
    with st.spinner("計算特徵、模型分數、相似案例與領域規則…"):
        res = get_result(sid, year)
    if res["status"] == "clarify":
        st.warning(res["message"])
        return None
    as_of = res["as_of"]
    feats, sc = res["features"], res["score"]

    # 標題列：代號、名稱、產業、分析日（可切換年份）
    p_all = prices(sid)
    p = p_all[p_all["date"] <= pd.Timestamp(as_of)]
    chg = ""
    if len(p) >= 2:
        last, prev = p["close"].iloc[-1], p["close"].iloc[-2]
        cls = "mbs-chg-up" if last >= prev else "mbs-chg-down"
        chg = (f'<span style="color:#9CA3AF;font-size:0.8rem">分析日收盤</span> '
               f'<span class="{cls}">{last:,.2f}　{last - prev:+,.2f}（{(last / prev - 1):+.2%}）</span>')
        after = p_all[p_all["date"] > pd.Timestamp(as_of)]
        if len(after):   # 分析日之後的最新收盤（未還原除權息，只供參考；模型與報告不使用）
            now = after["close"].iloc[-1]
            cls2 = "mbs-chg-up" if now >= last else "mbs-chg-down"
            chg += (f'　<span style="color:#9CA3AF;font-size:0.8rem">　最新 {after["date"].iloc[-1]:%Y-%m-%d}</span> '
                    f'<span class="{cls2}">{now:,.2f}（較分析日 {(now / last - 1):+.1%}，未含息）</span>')
    h1, h2 = st.columns([3, 1])
    h1.markdown(f'<div class="mbs-head"><span class="sid">{sid}</span><span class="nm">{res["name"]}</span>'
                f'<span class="meta">{feats["industry"]}</span></div>{chg}', unsafe_allow_html=True)
    yrs = years[sid]
    new_year = h2.selectbox("分析日", yrs, index=yrs.index(year), format_func=lambda y: f"{dp.feature_date(y):%Y-%m-%d}")
    if new_year != year:
        select(sid, new_year)
        st.rerun()

    with st.container(border=True):
        chart_section(sid, as_of, latest_year=(year == agent.LAST_YEAR))

    # 評分卡
    c = st.columns(4)
    if sc.get("ok"):
        with c[0]:
            card("潛力等級", sc["level"], "前 5% 高、5%～20% 中", LEVEL_COLOR.get(sc["level"]))
        with c[1]:
            card("當年名次", f"{sc['rank']}<span style='font-size:0.9rem;color:#9CA3AF'> / {sc['n']}</span>",
                 f"{year} 年評分樣本")
        with c[2]:
            card("模型分數", f"{sc['score']:.3f}", "只用來排序，不是上漲機率")
    else:
        with c[0]:
            card("潛力等級", "—", "此分析日不評分")
        with c[1]:
            card("當年名次", "—", sc.get("reason", "")[:24])
        with c[2]:
            card("模型分數", "—", "")
    badge, why = STATUS.get(res["status"], (res["status"], ""))
    with c[3]:
        card("數字核對", badge, why[:18])
    if sc.get("ok"):
        st.caption(f"模型用 {sc['train_years'][0]}–{sc['train_years'][-1]} 年、5 年後結果已揭曉的資料學習；"
                   f"訓練期間隨便挑一檔，約 {sc['base_rate']:.1%} 成為多倍股。{sc['tested']}。")

    radar_section(sid, year, res)

    # 主要按鈕
    if res["status"] != "limited" and (sid, year) not in s["llm_on"]:
        _, mid, _ = st.columns([1, 2, 1])
        if mid.button("🔎 產生分析報告", type="primary", width="stretch",
                      help="呼叫 Gemini 撰寫報告並核對數字；同一檔同一分析日只呼叫一次（有快取）"):
            s["llm_on"].add((sid, year))
            with st.spinner("Agent 撰寫報告並核對數字…"):
                get_result(sid, year)
            st.rerun()
        st.caption("尚未呼叫 LLM：下方先顯示程式產生的模板報告。")

    report_section(res, use_llm=(sid, year) in s["llm_on"])
    if res["status"] != "limited" and suggest_buttons(local_suggestions(res, year), f"sug_{sid}_{year}",
                                                      "pending_q", (sid, year)):
        s["chat_open"] = True                    # 對話收起時先打開，問題才看得到
        st.rerun()
    st.markdown(f'<div class="mbs-foot">ⓘ {DISCLAIMER}　資料來源：FinMind</div>', unsafe_allow_html=True)
    return res


def page_news():
    s = ss()
    common_page_news()                 # 共用：重大訊息精選、全部重大訊息、媒體頭條（site_common.py）

    if "sid" in s:   # 目前分析的股票
        names, _ = stock_list()
        sid = s["sid"]
        name = names.get(sid, sid)
        st.markdown(f"#### 🔎 {sid} {name} 的近期消息")
        if s["year"] != agent.LAST_YEAR:
            st.caption(f"目前的分析日是 {dp.feature_date(s['year']):%Y-%m-%d}；下列是今天的資訊，分析當時看不到。")
        mine = [x for x in news.fetch_official() if x["stock_id"] == sid][:10]
        if mine:
            st.dataframe(pd.DataFrame([{"發言日期": x["date"], "主旨": x["subject"]} for x in mine]),
                         hide_index=True, width="stretch")
        else:
            st.caption("本機累積的重大訊息中沒有這家公司（從開始抓取的那天起累積）。")
        media, _ = news_media()          # 有快取（site_common.news_media），不會重抓
        hits = news.media_matching([name, sid], media)
        for m in hits:
            st.markdown(f"- [{md_safe(m['title'])}]({m['link']})　<span style='color:#6B7280;font-size:0.75rem'>"
                        f"{m['source']} {m['time']}</span>", unsafe_allow_html=True)
        if not hits:
            st.caption("媒體頭條中沒有提到這家公司。")


def page_history():
    s = ss()
    st.markdown("### 🕘 分析紀錄（本次開啟）")
    if not s["history"]:
        st.caption("還沒有分析紀錄。")
        return
    for i, (sid, year, name, _, t) in enumerate(s["history"]):
        c1, c2 = st.columns([4, 1])
        llm = "✅ 已產生報告" if (sid, year) in s["llm_on"] else "🧾 模板"
        c1.markdown(f"**{sid} {name}**　分析日 {dp.feature_date(year):%Y-%m-%d}　{llm}　<small>{t}</small>",
                    unsafe_allow_html=True)
        if c2.button("開啟", key=f"hist_{i}"):
            s["sid"], s["year"] = sid, year
            st.switch_page(PAGES["analysis"])


PAGES = {
    "home": st.Page(page_home, title="首頁", icon="🏠", default=True, url_path="home"),
    "analysis": st.Page(page_analysis, title="分析", icon="📈", url_path="analysis"),
    "news": st.Page(page_news, title="新聞", icon="📰", url_path="news"),
    "backtest": st.Page(page_backtest, title="回測", icon="📊", url_path="backtest"),
    "history": st.Page(page_history, title="歷史", icon="🕘", url_path="history"),
}


def main():
    st.set_page_config(page_title="Multibagger Scout", page_icon="📈", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    if not (agent.DATASET.exists() and agent.LIVE_DATASET.exists()):
        st.error("找不到資料集，請先執行 `python build_dataset.py` 與 `python train.py`。")
        st.stop()
    ss()
    # 換頁時 Streamlit 會清掉沒顯示的元件狀態；清單篩選重新指定一次，回清單時才會保留
    for k in [k for k in st.session_state if isinstance(k, str) and
              (k in ("screen_year", "screen_show", "screen_cap") or k.startswith("screen_ind_"))]:
        st.session_state[k] = st.session_state[k]
    st.navigation(list(PAGES.values()), position="top").run()


if __name__ == "__main__":     # streamlit run 時成立
    main()
