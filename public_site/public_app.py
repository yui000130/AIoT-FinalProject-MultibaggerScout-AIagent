"""
public_app.py －線上精簡版（2026-12-01，使用者要求；DESIGN 2.3 延伸「部署」的第一步）

用途：可以公開部署的版本，只放「不含 FinMind 個股原始數值」的內容（六頁）：
  1. 高潛力股（首頁，12-02）：public_site/data/public_screen.json；各等級過去命中比例；顯示前 10 檔／高潛力全部／高＋中
     （12-05 使用者決定預設前 10 檔），產業、規模收在「更多篩選」；最新一年附模型主要依據與規則提醒；2018–2020 附事後結果
  2. AI 分析：public_agent.py＋公開分析包（public_site/data/public_pack.json）；回清單／上一檔／下一檔、分析卡、公司介紹、
     多倍股雷達（文字版）、重點摘要（程式產生）→ AI 深入報告（12-05：分析＋近期官方公告）、接下來可以問、追問（顯示全站今天剩餘 AI 次數；訪客可改用自己的 Gemini 金鑰，不受次數限制）
  3. 回測：results/ 的彙總數字（E1、E2〔含扣交易成本〕、各潛力等級命中比例、E5）
  4. 當日重要事件：證交所重大訊息（政府開放資料；Gemini 精選並回原文核對，每天最多呼叫一次）
                   ＋媒體 RSS 標題與連結（只列連結、檢查網域）
  5. 方法說明：knowledge/methodology.md
  （12-05 新增）使用說明：給第一次來的訪客，三分鐘上手、各頁用途、名詞白話、AI 次數與自己的金鑰、常見問題
  6. 關於：專題介紹與限制
  不含：K 線、財報與股價數值（用到 FinMind 原始數值），只在本機的 local_site/chat_app.py。
  公開分析包與清單由 export_public.py 在本機匯出（分析日也在匯出時算好，線上不需要股價）。

安全設計：
  - 額度：全站每天最多真的呼叫 Gemini DAILY_AI_LIMIT 次（agent.LLM_GUARD，讀快取不算；檔案計數＋鎖），
    每位訪客每次瀏覽最多 SESSION_AI_LIMIT 次 AI 動作；提問最多 200 字；當日重要事件同一天最多呼叫一次
  - 金鑰只從環境變數讀取（Streamlit Community Cloud 的 secrets 會設成環境變數），不寫進 repo
  - 訪客自己的 Gemini 金鑰（選用）：只存在該訪客的 session_state 與該次執行的 agent._SESSION（執行緒各自一份），
    不寫入檔案或 log；使用時不計入全站與每次瀏覽的上限
  - 外部連結只顯示白名單媒體自己網域的 http(s) 連結（news.safe_link）；頁面文字跳脫 HTML

輸入：public_site/data/*.json、results/*.csv、knowledge/methodology.md、公開資訊觀測站、證交所 OpenAPI、四家媒體 RSS；
      選用 GEMINI_API_KEY（線上放在 Streamlit Secrets；沒有時顯示程式產生的報告與原文主旨）
輸出：網頁
執行：streamlit run public_site/public_app.py（本機試看；在專案根目錄執行）；部署步驟見 README「線上精簡版」
"""

import json
import os
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # 專案根目錄：共用模組 agent.py、news.py、site_common.py 在這裡
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

import agent  # noqa: E402
import demo_pipeline as dp  # noqa: E402
import news  # noqa: E402
import public_agent as pa  # noqa: E402
import site_common as sc  # noqa: E402  共用版面、回測頁與當日重要事件頁（不匯入本機版）

DAILY_AI_LIMIT = 200         # 全站每天最多真的呼叫 Gemini 幾次（讀快取不算；使用者決定，2026-12-01）
SESSION_AI_LIMIT = 20        # 每位訪客每次瀏覽最多幾次 AI 動作（報告＋提問；2026-12-05 使用者由 10 改為 20）
QUOTA_FILE = dp.BASE / "cache" / "public_quota.json"


@st.cache_resource
def _quota_lock():
    return threading.Lock()   # 同一個伺服器程序內所有訪客共用


def quota_guard():
    """agent.LLM_GUARD：每次真的要呼叫 Gemini 前執行；超過每日上限就停止（改用模板或提示明天再來）。
    訪客用自己的金鑰時不計入全站額度（花的是訪客自己的 Gemini 額度）。"""
    if agent.using_session_key():
        return
    today = pd.Timestamp.now(tz="Asia/Taipei").strftime("%Y-%m-%d")
    with _quota_lock():
        try:
            data = json.loads(QUOTA_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        used = int(data.get(today, 0))
        if used >= DAILY_AI_LIMIT:
            raise agent.LLMError("今天的 AI 使用次數已達上限，請明天再來")
        QUOTA_FILE.parent.mkdir(parents=True, exist_ok=True)
        QUOTA_FILE.write_text(json.dumps({today: used + 1}), encoding="utf-8")


def quota_used_today():
    today = pd.Timestamp.now(tz="Asia/Taipei").strftime("%Y-%m-%d")
    try:
        return int(json.loads(QUOTA_FILE.read_text(encoding="utf-8")).get(today, 0))
    except (OSError, ValueError):
        return 0

PUBLIC_NOTE = ("這是公開的精簡版：只放彙總的回測結果、官方重大訊息與方法說明。"
               "個股分析需要的股價與財報屬於 FinMind 授權資料，不能公開散布，只在研究者本機執行。")


def page_guide():
    """使用說明（2026-12-05 使用者要求）：給第一次來的一般訪客，白話、不放個股數字。"""
    _, mid, _ = st.columns([1, 8, 1])
    with mid:
        st.markdown("## 📘 使用說明")
        st.markdown("這個網站用 AI 和歷史資料，替台股上市公司排出「未來 5 年可能成為多倍股」的潛力名次，"
                    "並說明理由。**它只做排序參考，不預測股價，也不是買賣建議。**")

        st.markdown("#### 三分鐘上手")
        c = st.columns(3)
        with c[0]:
            sc.card("①", "看清單", "到「🚀 高潛力股」看模型排在最前面的 10 檔")
        with c[1]:
            sc.card("②", "點一檔", "看名次、等級、多倍股雷達和重點摘要")
        with c[2]:
            sc.card("③", "問 AI", "按「AI 深入報告」，或點「接下來可以問」、在右側直接提問")
        st.markdown("&nbsp;")

        with st.container(border=True):
            st.markdown("**每一頁可以做什麼**")
            st.markdown(
                "| 頁面 | 可以做什麼 |\n|---|---|\n"
                "| 🚀 高潛力股 | 看當年排名最前面的股票。「顯示」可選前 10 檔、高潛力全部或高＋中；「更多篩選」可選產業與規模。"
                "選過去的分析日（2018–2020），還能看到 5 年後是否真的成為多倍股 |\n"
                "| 🤖 AI 分析 | 單一股票的名次、等級、公司在做什麼、多倍股雷達、重點摘要、AI 深入報告，右側可以問 AI。"
                "上方「上一檔／下一檔」可以照清單順序看下去 |\n"
                "| 📊 回測 | 模型在過去三輪測試中的表現：有沒有比隨便挑好、扣掉交易成本後的報酬 |\n"
                "| 📰 當日重要事件 | 證交所今天的重大訊息精選，以及財經媒體頭條連結 |\n"
                "| 📖 方法說明 | 多倍股怎麼定義、怎麼避免偷看未來的資料、模型與規則怎麼運作 |")

        with st.container(border=True):
            st.markdown("**看懂一檔股票的順序**")
            st.markdown(
                "1. **潛力等級與名次**：當年全市場前 5% 是「高」、5%～20% 是「中」。名次只代表排序\n"
                "2. **多倍股雷達**：看它在全市場的位置、各等級過去真的成為多倍股的比例、和過去多倍股像不像\n"
                "3. **重點摘要**：模型看重的因素、要注意的風險（🚩 規則提醒）、相似的過去案例\n"
                "4. **AI 深入報告**（選用）：AI 再整理為什麼排前面、風險、和過去多倍股比較，以及最近的官方公告\n"
                "5. **問 AI**：例如「為什麼排在前面？」「有什麼風險？」「它是做什麼的？」「跟另一檔比呢？」")

        with st.container(border=True):
            st.markdown("**名詞白話對照**")
            st.markdown(
                "| 名詞 | 白話 |\n|---|---|\n"
                "| 多倍股 | 之後 5 年含息報酬在全市場前 5%，而且營收每年成長 10% 以上 |\n"
                "| 分析日 | 每年 4 月底；模型只用這一天以前已公開的資料 |\n"
                "| 潛力等級 | 當年全市場名次：前 5% 高、5%～20% 中、其餘低 |\n"
                "| 模型分數 | 只用來排序，不是上漲機率 |\n"
                "| 模型主要依據 | 讓這檔排名往前的因素，不代表數值高或低 |\n"
                "| 🚩 盈餘品質 | 帳面上有獲利，但多半還沒變成現金 |\n"
                "| 🚩 估值偏高 | 股價相對淨值或相對獲利，比九成公司都貴 |\n"
                "| 數字來源 | 報告裡每個數字都由程式計算，並由程式核對 AI 寫出的數字 |")

        with st.container(border=True):
            st.markdown("**AI 次數與自己的金鑰**")
            st.markdown(
                f"- 網站的 AI 全站每天最多 {DAILY_AI_LIMIT} 次，每位訪客每次瀏覽最多 {SESSION_AI_LIMIT} 次；"
                "AI 深入報告、每次提問、點「接下來可以問」各算 1 次\n"
                "- 次數用完時，仍然可以看清單、雷達、重點摘要與回測\n"
                "- 想不受次數限制：在「🤖 AI 分析」右側展開「🔑 用自己的 Gemini 金鑰」，照步驟到 Google AI Studio "
                "免費申請後貼上。金鑰只存在這次瀏覽，重新整理後要再貼一次")

        with st.container(border=True):
            st.markdown("**常見問題**")
            st.markdown(
                "- **打開時看到喚醒畫面？** 免費主機 12 小時沒人用會休眠，按按鈕等約半分鐘就好\n"
                "- **為什麼沒有股價和財報數字？** 這些屬於授權資料，不能公開散布；公開版只放分析結果\n"
                "- **排名多久更新？** 每年 4 月底一次；今天的股價漲跌不會改變排名\n"
                "- **「高」等級就會漲嗎？** 不會。過去回測中，即使是「高」等級，多數股票也沒有成為多倍股\n"
                "- **AI 說的可以信嗎？** 報告與回答中的數字都經程式核對；但 AI 不預測股價，也不給買賣建議")
        st.markdown(f'<div class="mbs-foot">ⓘ {sc.DISCLAIMER}</div>', unsafe_allow_html=True)


def page_about():
    _, mid, _ = st.columns([1, 8, 1])
    with mid:
        st.markdown("## 📈 Multibagger Scout")
        st.markdown("台股長期多倍股的研究型 AI Agent：只用分析當時已公開的資料（前一年度年報與月營收），"
                    "評估一家上市公司未來 5 年成為「基本面驅動多倍股」的潛力，並用證據、相似案例與領域規則說明理由。"
                    "報告中的每個數字都由程式計算，再由程式核對 LLM 寫出的數字。")
        st.info(PUBLIC_NOTE)
        c = st.columns(3)
        with c[0]:
            sc.card("多倍股定義", "前 5%", "5 年含息報酬全市場前 5%，且營收年複合成長 ≥ 10%")
        with c[1]:
            sc.card("驗證方式", "3 輪", "只用結果已揭曉的過去資料學習，再拿之後的年份測試")
        with c[2]:
            sc.card("報告數字正確率", "1.000", "E4：Agent 經數字核對；直接用 LLM 為 0.623")
        st.markdown("&nbsp;")
        with st.container(border=True):
            st.markdown("**這個網站有什麼**（完整操作方式見「📘 使用說明」）")
            st.markdown("- 🤖 **AI 分析**：選一檔股票，看名次、等級、模型看重的因素與風險提醒；想深入可產生 AI 深入報告，或直接問 AI\n"
                        "- 📊 **回測**：模型在三輪歷史測試中的表現，包含勝過隨機的程度與扣交易成本後的報酬\n"
                        "- 📰 **當日重要事件**：證交所上市公司重大訊息精選（官方開放資料），以及大型財經媒體的頭條連結\n"
                        "- 📖 **方法說明**：多倍股怎麼定義、怎麼避免偷看未來、模型與規則怎麼運作")
        with st.container(border=True):
            st.markdown("**限制**")
            st.markdown("- 模型只有部分輪次明顯勝過隨機，訊號弱且不穩定；分數只代表排序，不是上漲機率\n"
                        "- 多倍股非常稀少（約 3%），即使排在前面，多數仍不會成為多倍股\n"
                        "- 研究與教學用途，不構成投資建議")
        st.markdown(f'<div class="mbs-foot">ⓘ {sc.DISCLAIMER}</div>', unsafe_allow_html=True)


def own_key():
    return bool(st.session_state.get("pub_user_key"))


def session_left():
    if own_key():
        return 10 ** 9                       # 自己的金鑰：網站不限次數（只受訪客自己的 Gemini 額度限制）
    return SESSION_AI_LIMIT - st.session_state.get("pub_ai_used", 0)


def quota_text():
    if own_key():
        return "🔑 使用你自己的金鑰：網站不限次數"
    return f"這次瀏覽還能問 {max(session_left(), 0)} 次・全站今天還剩 {daily_left()} 次"


KEY_STEPS = f"""
用自己的免費 Gemini 金鑰，就**不受網站每天 {DAILY_AI_LIMIT} 次、每次瀏覽 {SESSION_AI_LIMIT} 次的限制**
（改用你自己 Google 帳號的免費額度）。

**申請步驟（約 2 分鐘）**
1. 用電腦或手機瀏覽器開啟 Google AI Studio 的金鑰頁：<https://aistudio.google.com/apikey>
2. 用你的 Google 帳號登入；第一次使用會出現服務條款，勾選同意後繼續。
3. 按 **「Create API key」（建立 API 金鑰）**。
   - 如果要你選專案，選現有的專案，或按「Create project」讓系統自動建立一個。
4. 畫面會出現一串以 **`AIza`** 開頭的文字，這就是金鑰；按旁邊的複製圖示。
5. 回到這裡，貼到下方欄位，按 **「使用這把金鑰」**。看到「🔑 使用你自己的金鑰」就完成了。

**注意**
- 免費方案通常不需要綁信用卡，但有每分鐘與每天的次數限制（由 Google 決定，可能調整）；
  超過時網站會顯示額度用完，等一下或明天再試即可。
- 免費方案下，Google 可能用你送出的內容改善它的產品；**不要在提問中輸入個人資料**。
- 金鑰**只存在這次瀏覽的記憶體**，不會存檔或寫進紀錄；重新整理或關閉分頁後就要重新貼上。
  金鑰會經過本網站的伺服器轉送給 Google，請只用專門為這個網站建立的金鑰，不要和別人分享。
- 不用時可以按「移除金鑰」；也可以回到同一個 AI Studio 頁面刪除這把金鑰，刪除後立刻失效。
- 如果出現「Gemini 拒絕請求（HTTP 400／403）」，通常是金鑰貼錯或已刪除，請重新複製一次。
"""


def own_key_box(expanded=False):
    """讓訪客改用自己的 Gemini 金鑰（2026-12-05 使用者要求）。金鑰只放在 session_state，不寫入任何檔案或 log。"""
    label = "🔑 已使用你自己的 Gemini 金鑰" if own_key() else "🔑 用自己的 Gemini 金鑰，不受次數限制"
    with st.expander(label, expanded=expanded and not own_key()):
        if own_key():
            st.caption("AI 報告與提問都會用你的金鑰，網站不限次數。金鑰只存在這次瀏覽的記憶體。")
            if st.button("移除金鑰", key="pub_key_clear"):
                st.session_state.pop("pub_user_key", None)
                agent.set_session_key(None)
                st.rerun()
            return
        st.markdown(KEY_STEPS)
        with st.form("pub_key_form", clear_on_submit=True, border=False):
            k = st.text_input("Gemini API 金鑰", type="password", placeholder="貼上 AIza 開頭的金鑰",
                              max_chars=100, autocomplete="off")
            if st.form_submit_button("使用這把金鑰", type="primary"):
                k = (k or "").strip()
                if not k or any(ch.isspace() for ch in k) or len(k) < 20:
                    st.error("看起來不是完整的金鑰，請回 AI Studio 重新複製一次。")
                else:
                    st.session_state["pub_user_key"] = k
                    agent.set_session_key(k)
                    st.rerun()


def use_ai():
    st.session_state["pub_ai_used"] = st.session_state.get("pub_ai_used", 0) + 1


def daily_left():
    """全站今天還剩幾次真實 AI 呼叫（讀快取不算）。"""
    return max(DAILY_AI_LIMIT - quota_used_today(), 0)


DAILY_OUT_NOTE = (f"全站今天的 {DAILY_AI_LIMIT} 次 AI 額度已用完（所有訪客共用），明天再來。"
                  "下方仍可看程式產生的報告與雷達。")


def _goto(sid):
    st.session_state["pub_sid"] = sid


def nav_bar(sid):
    """回清單、上一檔、下一檔（照清單目前的篩選與順序）。"""
    lst = st.session_state.get("pub_nav_list", [])
    i = lst.index(sid) if sid in lst else None
    c = st.columns([1.2, 1, 1, 3])
    if c[0].button("← 回清單", width="stretch"):
        st.switch_page(PAGES["screen"])
    if i is not None:
        c[1].button("◀ 上一檔", width="stretch", disabled=i == 0,
                    on_click=_goto, args=(lst[i - 1] if i > 0 else sid,))
        c[2].button("下一檔 ▶", width="stretch", disabled=i == len(lst) - 1,
                    on_click=_goto, args=(lst[i + 1] if i < len(lst) - 1 else sid,))
        c[3].caption(f"清單第 {i + 1} / {len(lst)} 檔")


def page_ai():
    meta, pack = pa.load_pack()
    s = sc.ss()
    st.markdown("### 🤖 AI 個股分析")
    st.caption(f"排名依 {meta['as_of']} 已公開的資料（共 {meta['count']} 檔上市公司），不是今天的股價。"
               "公開版不含財報與股價的實際數值；AI 寫出的數字都經程式核對。")
    opts = sorted(pack)
    sid = st.selectbox("股票", opts, index=None, placeholder="輸入代號或名稱，例如 2330 或 台積電",
                       format_func=lambda x: f"{x} {pack[x]['name']}", key="pub_sid", label_visibility="collapsed")
    nav_bar(sid)
    if not sid:
        st.info("先在上方輸入一檔股票，或回到「高潛力股」清單點一檔。")
        return
    row = pack[sid]
    main_col, side_col = st.columns([1.8, 1], gap="medium")
    with main_col:
        st.markdown(f'<div class="mbs-head"><span class="sid">{sid}</span><span class="nm">{row["name"]}</span>'
                    f'<span class="meta">{row["industry"]}</span></div>', unsafe_allow_html=True)
        c = st.columns(3)
        with c[0]:
            sc.card("潛力等級", row["level"], "前 5% 高、5%～20% 中", sc.LEVEL_COLOR.get(row["level"]))
        with c[1]:
            sc.card("當年名次", f"{row['rank']}<span style='font-size:0.9rem;color:#9CA3AF'> / {row['n']}</span>",
                    f"{row['year']} 年全市場")
        with c[2]:
            sc.card("模型分數", f"{row['score']:.3f}", "只用來排序，不是上漲機率")
        st.caption(f"模型用 {row['train_years'][0]}–{row['train_years'][1]} 年、5 年後結果已揭曉的資料學習；"
                   f"訓練期間隨便挑一檔，約 {row['base_rate']:.1%} 成為多倍股。{row['tested']}。")

        prof = news.fetch_profile(sid)
        if prof and prof.get("main_business"):
            with st.container(border=True):
                st.markdown(f"**🏢 公司在做什麼**　<span style='color:#9CA3AF;font-size:0.8rem'>公開資訊觀測站</span>",
                            unsafe_allow_html=True)
                st.markdown(f"{prof['main_business']}（{prof['industry']}；成立 {prof['established']}、上市 {prof['listed']}）")

        st.markdown('<a href="#ask-ai" class="mbs-jump">💬 有問題？直接問 AI ↓</a>'
                    '<style>.mbs-jump{display:none}@media (max-width:640px){.mbs-jump{display:block;'
                    'margin:4px 0 10px;font-weight:600}}</style>', unsafe_allow_html=True)   # 只在手機寬度顯示
        public_radar(row, meta)

        rep_key = ("pub_deep", sid, meta["as_of"])
        if rep_key not in s:
            text, ev = pa.template_report(row)
            rep = {"status": "template", "answer": text, "evidence": ev}
        else:
            rep = s[rep_key]
        with st.container(border=True):
            if rep_key in s:
                badge = "✅ AI 深入報告（數字已核對）" if rep["status"] == "ok" else "🧾 程式產生的報告（AI 未通過核對）"
                title = "📝 AI 深入報告"
            else:
                badge, title = "🧾 程式產生", "📝 重點摘要"
            st.markdown(f"#### {title}　<span style='font-size:0.8rem;color:#9CA3AF'>{badge}</span>",
                        unsafe_allow_html=True)
            if rep.get("note"):
                st.caption(rep["note"])
            sc.chat_answer(rep["answer"], {"evidence": rep["evidence"]}, key=f"pubrep_{sid}")
            if rep_key in s:
                deep_news(rep["news"])
            else:
                deep_report_button(row, rep_key)
        suggest_buttons(sid, row)

        with st.expander("🔍 模型看重的因素、規則提醒、相似案例"):
            st.markdown("**模型最看重的因素**（🔺 讓排名往前、🔻 讓排名往後；不代表數值高或低）")
            st.markdown("　".join(f"{'🔺' if f['direction'] == '推高' else '🔻'} {f['feature']}" for f in row["factors"]))
            lv = [(k, v) for k, v in row["levels"].items() if v not in ("中間", "缺值")]
            if lv:
                st.markdown("**在全市場明顯偏高或偏低的項目**")
                st.markdown("\n".join(f"- {k}：{v}" for k, v in lv))
            st.markdown("**領域規則**")
            st.markdown("\n".join(f"- {'🚩' if r['triggered'] else '✅' if r['triggered'] is False else '➖'} "
                                  f"{r['rule']}：{r['text']}" for r in row["rules"]))
            st.markdown("**相似的過去案例**（結果已揭曉；相似不代表會有相同結果）")
            st.markdown("\n".join(f"- {c['stock_id']} {c['name']}（{c['year']} 年，{c['industry']}）：{c['outcome']}"
                                  for c in row["cases"]))
        st.markdown(f'<div class="mbs-foot">ⓘ {sc.DISCLAIMER}　分析結果由研究者本機計算後匯出；公司資料與公告來自公開資訊觀測站、證交所</div>',
                    unsafe_allow_html=True)

    with side_col:
        public_chat(sid, row, rep)


def deep_report_button(row, rep_key):
    """「AI 深入報告」按鈕；額度用完時說明原因並提供自己的金鑰選項。"""
    if daily_left() <= 0 and not own_key():
        st.caption(DAILY_OUT_NOTE)
        own_key_box(expanded=True)
    elif session_left() > 0:
        st.caption("想了解更多？AI 深入報告會再整理：為什麼排在前面、要注意的風險、和過去多倍股比較，"
                   "以及最近的官方公告（約 10～30 秒；算 1 次 AI）。")
        if st.button("🔎 產生 AI 深入報告", type="primary", width="stretch"):
            use_ai()
            with st.spinner("AI 整理分析與近期公告，並核對數字與日期…"):
                sc.ss()[rep_key] = pa.deep_report(row)
            st.rerun()
    else:
        st.caption(f"這次瀏覽的 {SESSION_AI_LIMIT} 次 AI 已用完。")
        own_key_box(expanded=True)


def deep_news(n):
    """深入報告的「最近發生什麼」：官方重大訊息（W 編號，日期與數字已和原文比對）＋媒體標題連結。"""
    st.markdown("**最近發生什麼**　<span style='color:#9CA3AF;font-size:0.8rem'>證交所重大訊息、公開資訊觀測站</span>",
                unsafe_allow_html=True)
    sc.chat_answer(n["answer"], {"evidence": [], "web_items": n["wmap"]}, key="pubdeep_news")
    if n["media"]:
        st.markdown("**相關媒體標題**（只列連結）\n" + "\n".join(
            f"- [{sc.md_safe(m['title'])}]({m['link']})　{m['source']}" for m in n["media"][:5]))
    st.caption("證交所開放資料只提供最近一個發言日的重大訊息；線上版重新啟動後不保留更早的紀錄，"
               "所以這裡通常只看得到最近一兩天。更早的公告請到 [公開資訊觀測站](https://mops.twse.com.tw/mops/#/web/t05st01) 查詢。")


def suggest_buttons(sid, row):
    """「接下來可以問」：點了直接送到右邊的問 AI（算 1 次）。"""
    can_ask = session_left() > 0 and (own_key() or daily_left() > 0)
    if sc.suggest_buttons(pa.suggestions(row), f"pub_sug_{sid}", "pub_pending_q", sid, disabled=not can_ask):
        st.rerun()


def public_chat(sid, row, rep):
    s = sc.ss()
    hist = s.setdefault(("pub_chat", sid), [])
    sess = s.setdefault(("pub_web", sid), {})
    res = {"evidence": rep["evidence"], "web_items": sess.get("web_items", {})}
    st.markdown('<div id="ask-ai"></div>', unsafe_allow_html=True)
    with st.container(key="chatpane", border=True):
        st.markdown(f"**💬 問 AI**　<span style='color:#9CA3AF;font-size:0.8rem'>{quota_text()}</span>",
                    unsafe_allow_html=True)
        if daily_left() <= 0 and not own_key():
            st.caption(DAILY_OUT_NOTE)
        box = st.container(height=400, border=False, key="chatbox")
        with box:
            if not hist:
                st.caption("可以問：「為什麼排在前面？」「有什麼風險？」「它是做什麼的？」「最近有什麼公告？」「門檻怎麼算？」。"
                           "AI 只用公開分析包與官方資料回答，不預測股價。")
            for i, (role, msg) in enumerate(hist):
                with st.chat_message(role):
                    if role == "user":
                        st.markdown(msg.replace("<", "&lt;").replace(">", "&gt;"))
                    else:
                        sc.chat_answer(msg, res, key=f"pub_{sid}_{i}")
        can_ask = session_left() > 0 and (own_key() or daily_left() > 0)
        q = st.chat_input("問點什麼…" if can_ask else ("這次瀏覽的 AI 次數已用完" if daily_left() > 0
                                                     else "全站今天的 AI 額度已用完，明天再來"),
                          key="pub_q", disabled=not can_ask, max_chars=200)
    own_key_box()
    pending = st.session_state.pop("pub_pending_q", None)
    if not q and pending and pending[0] == sid and can_ask:
        q = pending[1]
    if not q:
        return
    use_ai()
    with box:
        st.chat_message("user").write(q)
        with st.spinner("AI 思考中…"):
            try:
                out = pa.ask(q, row, sess, history=hist)
            except agent.LLMError as e:
                out = {"status": "limited", "answer": pa.friendly(e)}
    msg = out["answer"]
    if out.get("external") and out.get("official"):
        msg += "\n\n🌐 外部資料：公開資訊觀測站、證交所重大訊息（數字與日期已和原文比對）。"
    if out.get("media"):
        msg += "\n\n**相關媒體標題**（只列連結）：\n" + "\n".join(
            f"- [{sc.md_safe(m['title'])}]({m['link']})　{m['source']}" for m in out["media"])
    hist += [("user", q), ("assistant", msg)]
    st.rerun()


def page_methodology():
    _, mid, _ = st.columns([1, 8, 1])
    with mid:
        st.markdown("### 📖 方法說明")
        md = (dp.BASE / "knowledge" / "methodology.md").read_text(encoding="utf-8")
        body = "## " + md.split("\n## ", 1)[1]            # 開頭的寫作規則是給維護者的，不顯示
        st.markdown(body.replace("## ", "#### "))
        st.markdown(f'<div class="mbs-foot">ⓘ {sc.DISCLAIMER}</div>', unsafe_allow_html=True)


# ───────────── 高潛力股清單（公開版：只有名次、等級、分數、產業、規模、事後結果，不含財報數值） ─────────────
SCREEN_FILE = Path(__file__).resolve().parent / "data" / "public_screen.json"


@st.cache_data(show_spinner=False)
def load_screen():
    return pd.DataFrame(json.loads(SCREEN_FILE.read_text(encoding="utf-8")))


SHOW_OPTS = sc.SHOW_OPTS


def page_screen():
    meta, pack = pa.load_pack()
    df = load_screen()
    by_id = pack                                 # 代號 → 分析包（只有最新一年）
    _, mid, _ = st.columns([1, 8, 1])
    with mid:
        st.markdown("## 🚀 高潛力股清單")
        fdate = meta["feature_dates"]           # 線上沒有股價資料，分析日由匯出時算好
        st.markdown(f"模型每年 4 月底用當時已公開的財報與營收，替全市場上市公司排名。"
                    f"**目前的排名依 {meta['as_of']} 的資料**（每年更新一次，不是今天的股價）。"
                    "點一檔股票，就能看 AI 分析報告，也可以直接問 AI。")
        st.info("**怎麼用：** ① 在下方清單點一檔股票　→　② 看 AI 分析報告　→　③ 有問題直接問 AI")
        sc.track_record_cards()
        c1, c2 = st.columns([1.2, 2])
        years = sorted(df["year"].unique(), reverse=True)
        year = c1.selectbox("分析日", years, format_func=lambda y: fdate[str(int(y))], key="ps_year",
                            help="過去年份可以對照 5 年後的事後結果，檢驗模型")
        st.session_state.setdefault("ps_show", SHOW_OPTS[0])     # 用 session_state 給預設值，回清單時才能保留選擇
        mode = c2.segmented_control("顯示", SHOW_OPTS, key="ps_show") or SHOW_OPTS[0]
        g = df[df["year"] == year]
        with st.expander("更多篩選（產業、規模）"):
            f1, f2 = st.columns([2, 1])
            inds = f1.multiselect("產業", sorted(g["industry"].dropna().unique()), placeholder="全部產業",
                                  key=f"ps_ind_{year}")
            size = f2.selectbox("規模", ["不限", "大型", "中型", "小型"], key="ps_size",
                                help="依當年市值在全市場的位置：前 20% 大型、後 20% 小型、其餘中型")
        keep = ["高", "中"] if mode == SHOW_OPTS[2] else ["高"]
        v = g[g["level"].isin(keep)]
        if inds:
            v = v[v["industry"].isin(inds)]
        if size != "不限":
            v = v[v["size"] == size]
        n_all = len(v)
        v = v.sort_values("rank")
        if mode == SHOW_OPTS[0]:
            v = v.head(10)
        latest = int(year) == meta["year"]
        show = v[["rank", "stock_id", "name", "industry", "level", "size"]].rename(columns={
            "rank": "名次", "stock_id": "代號", "name": "名稱", "industry": "產業", "level": "等級", "size": "規模"})
        if latest:                               # 分析包只有最新一年，過去年份沒有依據與提醒
            show["模型主要依據"] = [sc.reason_text(by_id[s]) if s in by_id else "—" for s in v["stock_id"]]
            show["提醒"] = [sc.flag_text(by_id[s]) if s in by_id else "" for s in v["stock_id"]]
        has_outcome = v["outcome"].notna().any()
        if has_outcome:
            show["事後：成為多倍股？"] = v["outcome"].map({"是": "✅ 是", "否": "❌ 否", "無法判定": "➖ 無法判定"}).values
        n = int(g["n"].iloc[0]) if len(g) else 0
        more = f"（符合條件共 {n_all} 家，可在「顯示」選全部）" if mode == SHOW_OPTS[0] and n_all > len(v) else ""
        st.caption(f"{fdate[str(int(year))]} 全市場 {n} 家，顯示 {len(v)} 家{more}。"
                   + ("**點一列就能看 AI 分析。**" if latest else ""))
        if v.empty:
            st.caption("沒有符合條件的股票。")
            return
        if latest:
            st.session_state["pub_nav_list"] = list(v["stock_id"])   # 分析頁的「上一檔／下一檔」照這個順序
        sel = st.dataframe(show, hide_index=True, width="stretch", height=min(38 * (len(show) + 1), 560),
                           on_select="rerun" if latest else "ignore", selection_mode="single-row",
                           key=f"ps_tbl_{year}_{mode}_{size}_{len(inds)}",
                           column_config={
                               "模型主要依據": st.column_config.TextColumn(help=sc.REASON_HELP),
                               "提醒": st.column_config.TextColumn(help=sc.FLAG_HELP)})
        if has_outcome:
            lab = v[v["outcome"].isin(["是", "否"])]
            base = g[g["outcome"].isin(["是", "否"])]
            if len(lab) and len(base):
                hit, bhit = (lab["outcome"] == "是").mean(), (base["outcome"] == "是").mean()
                st.caption(f"⚠️ 事後揭曉（分析當時看不到）：清單中可判定的 {len(lab)} 家有 {(lab['outcome'] == '是').sum()} 家"
                           f"成為多倍股（{hit:.1%}）；全市場可判定 {len(base)} 家的比例為 {bhit:.1%}。")
        elif not latest:
            st.caption("這一年的結果還沒揭曉（要 5 年後才知道）。")
        rows = sel.selection.rows if latest and sel and sel.selection else []
        if rows:
            st.session_state["pub_sid"] = show.iloc[rows[0]]["代號"]
            st.switch_page(PAGES["ai"])
        st.markdown(f'<div class="mbs-foot">ⓘ {sc.DISCLAIMER}</div>', unsafe_allow_html=True)


# ───────────── 多倍股雷達（公開版：文字與類別，不含財報數值） ─────────────
def public_radar(row, meta):
    mb = meta["multibagger"]
    with st.container(border=True):
        st.markdown("#### 🚀 多倍股雷達")
        st.caption("多倍股＝之後 5 年含息報酬全市場前 5%，且營收 5 年年複合成長 ≥ 10%。本區由程式計算，不經過 AI。")
        # ① 位置
        pct = row["rank"] / row["n"]
        pos = max(0.5, 100 - pct * 100)
        st.markdown("**① 在當年全市場的位置**")
        st.markdown(
            f'<div style="position:relative;height:14px;border-radius:7px;background:linear-gradient(90deg,'
            f'#334155 0%,#334155 80%,#B45309 80%,#B45309 95%,#B91C1C 95%,#B91C1C 100%);margin:6px 0 4px">'
            f'<div style="position:absolute;left:calc({pos:.2f}% - 7px);top:-3px;width:14px;height:20px;'
            f'border-radius:4px;background:#F9FAFB;border:2px solid #111827"></div></div>'
            f'<div style="display:flex;justify-content:space-between;color:#9CA3AF;font-size:0.75rem">'
            f'<span>後段</span><span>前 20%（中）</span><span>前 5%（高）</span></div>', unsafe_allow_html=True)
        st.markdown(f"排第 **{row['rank']} / {row['n']}**，約為前 **{pct:.1%}**，潛力等級 **{row['level']}**。")
        # ② 等級過去表現
        st.markdown("**② 各等級過去實際成為多倍股的比例（三輪回測）**")
        tr = sc.level_track_record()
        lv = tr.groupby("等級")[["家數", "多倍股"]].sum().reindex(["高", "中", "低", "全體（基準）"]).reset_index()
        lv["比例"] = [f"{k}/{m}（{k / m:.1%}）" for k, m in zip(lv["多倍股"], lv["家數"])]
        st.dataframe(lv[["等級", "比例"]], hide_index=True, width="stretch")
        st.caption("即使是「高」等級，多數股票也沒有成為多倍股；等級只代表相對排序。")
        # ③ 和過去多倍股比一比（文字版）
        st.markdown("**③ 和過去的多倍股比一比**")
        rows = pa.radar_rows(row, meta)
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(f"過去多倍股：特徵年 {mb['pool_years'][0]}–{mb['pool_years'][1]} 結果已揭曉的 {mb['n_winners']} 筆"
                   f"（全體 {mb['n_pool']:,} 筆）。「這檔在全市場」：前 20% 偏高、後 20% 偏低。"
                   "多數特徵上多倍股和一般股票「差不多」，這也說明單看一項指標很難找出多倍股。這是描述，不是預測。")
        # ④ 最像的過去多倍股
        st.markdown("**④ 最像它的過去多倍股**")
        ok = [c for c in row["cases"] if c["outcome"] == "成為多倍股"]
        if ok:
            cols = st.columns(len(ok))
            for col, c in zip(cols, ok):
                with col.container(border=True):
                    st.markdown(f"**{c['stock_id']} {c['name'].replace('*', '＊')}**")
                    st.caption(f"{c['year']} 年｜{c['industry']}｜之後成為多倍股")
            st.caption("用 10 項特徵在當年全市場的相對位置找最接近的過去案例；相似不代表會有相同結果。")
        else:
            st.caption("沒有相似的成功案例。")


def load_secret_key():
    """Streamlit Cloud 的 Secrets：最上層的設定會變成環境變數；若放在 [區塊] 底下則不會，這裡一併找出來。
    只把值放進這個程序的環境變數，不印出、不寫入檔案。"""
    if os.environ.get("GEMINI_API_KEY"):
        return
    try:
        sec = st.secrets
        val = sec.get("GEMINI_API_KEY") or next(
            (v.get("GEMINI_API_KEY") for v in sec.values() if hasattr(v, "get") and v.get("GEMINI_API_KEY")), None)
    except Exception:                          # 本機沒有 secrets.toml 時 st.secrets 會丟例外；改用 .env（agent._api_key）
        return
    if val:
        os.environ["GEMINI_API_KEY"] = str(val).strip()


def main():
    st.set_page_config(page_title="Multibagger Scout", page_icon="📈", layout="wide")
    load_secret_key()
    st.markdown(sc.CSS, unsafe_allow_html=True)
    agent.LLM_GUARD = quota_guard          # 全站每日 AI 上限（只在本程式啟用）
    agent.set_session_key(st.session_state.get("pub_user_key"))   # 訪客自己的金鑰；沒有就清除，改用網站金鑰
    sc.ss()
    # 換頁時 Streamlit 會清掉沒顯示的元件狀態；清單篩選重新指定一次，回清單時才會保留
    for k in [k for k in st.session_state if isinstance(k, str) and
              (k in ("ps_year", "ps_show", "ps_size") or k.startswith("ps_ind_"))]:
        st.session_state[k] = st.session_state[k]
    st.navigation(list(PAGES.values()), position="top").run()


PAGES = {
    "screen": st.Page(page_screen, title="高潛力股", icon="🚀", default=True, url_path="screen"),
    "guide": st.Page(page_guide, title="使用說明", icon="📘", url_path="guide"),
    "ai": st.Page(page_ai, title="AI 分析", icon="🤖", url_path="ai"),
    "backtest": st.Page(sc.page_backtest, title="回測", icon="📊", url_path="backtest"),
    "news": st.Page(sc.page_news, title="當日重要事件", icon="📰", url_path="news"),
    "methodology": st.Page(page_methodology, title="方法說明", icon="📖", url_path="methodology"),
    "about": st.Page(page_about, title="關於", icon="ℹ️", url_path="about"),
}


main()
