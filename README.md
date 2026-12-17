# Multibagger Scout（台股潛力股偵察員）

## 🌐 線上試用：[點我開啟網站](https://aiot-finalproject-multibaggerscout-aiagent-jq7jh2gv47qpqhvptxq.streamlit.app/)

> 網址：https://aiot-finalproject-multibaggerscout-aiagent-jq7jh2gv47qpqhvptxq.streamlit.app/ 
> 免費主機 12 小時沒人使用會休眠，打開時若看到喚醒畫面，按一下按鈕等約半分鐘即可。
>
> 不用安裝，打開就能用：高潛力股清單（預設前 10 檔）、使用說明、AI 個股分析（多倍股雷達、AI 深入報告與對話；可用自己的 Gemini 金鑰不受次數限制）、回測成果、當日重要事件、方法說明、關於。
> 線上是公開精簡版，不含財報與股價的實際數值（FinMind 授權）；完整版（K 線、財報數字）需在本機執行，見 [USAGE.md](USAGE.md)。

## 📄 期末論文：[Multibagger_Scout_paper.pdf](paper/Multibagger_Scout_paper.pdf)（IEEE 研討會論文格式；LaTeX 原始檔 [paper/main.tex](paper/main.tex)）

**Multibagger Scout: A Point-in-Time AI Agent for Identifying Potential High-Return Stocks in Taiwan**

使用者輸入一家台灣上市公司，Agent 只使用「當時已公告」的公開資料，判斷它未來 5 年是否具備「暴漲股」特徵，並用歷史相似案例與財報證據說明理由。

> **免責聲明**：本專題為大學課程的研究與教學用途，所有輸出皆不構成任何投資建議。投資有風險，請自行判斷。

📘 **怎麼啟動、怎麼操作、每個畫面怎麼看：見 [USAGE.md（使用說明）](USAGE.md)**

完整系統設計請見 **[DESIGN.md](DESIGN.md)**。

---

## 這個專案在做什麼

### 一句話

> 回到過去任何一年的 4 月底，只看「當時大家都看得到」的財報和股價，找出哪些台股公司在接下來 5 年最有可能大漲，並且說清楚為什麼。

### 要解決的問題

「暴漲股」（multibagger）指的是幾年內股價翻好幾倍的公司。研究發現，股市的長期報酬集中在極少數這類股票上，所以如果能提早找到它們的共同特徵，對投資人和財金教學都有幫助。

但事後回頭看，很容易覺得「當初明明看得出來」。實際上，常見的選股分析有四個陷阱：

| 陷阱 | 例子 | 本專題怎麼避免 |
|---|---|---|
| **偷看未來** | 用 2015 年的資料做判斷，卻不小心用到 2015 年 4 月還沒公布的年報 | 財報與月營收只用前一年度（4 月底時一定已公布），股價只用分析日前的交易資料 |
| **只看活下來的公司** | 只分析現在還上市的公司，忽略中途下市的失敗案例，結果看起來特別好 | 樣本包含後來下市的公司 |
| **把炒作當成機會** | 冷門股被少數人拉抬，或剛好在高點結算，報酬看起來很驚人，但公司本身沒有成長 | 暴漲股還必須有營收的實質成長；排除成交量最低 10% 的冷門股；結束價取最後 20 個交易日（約一個月）平均 |
| **AI 亂編數字** | 直接問 ChatGPT「這檔股票會不會漲」，它可能編造財報數字，或憑記憶「知道」後來的結果 | 數字全部由程式計算，AI 只負責解釋，而且報告中的數字會自動核對 |

### 使用者會拿到什麼

在網頁輸入**股票代號**和**分析日期**，系統會產生一份分析報告，例如（格式示意，非實際結果）：

```
【分析對象】某公司（代號 XXXX）　分析日：20XX-04-30

潛力等級：中高
模型分數：0.XX（訓練期正例率 X%）

✅ 支持的證據
   - 年營收成長率高於全市場 XX% 的公司
   - 自由現金流殖利率偏高，股價相對便宜

⚠️ 反對的證據
   - 營業現金流遠低於淨利，獲利可能不是真的現金

📚 歷史上的相似案例
   - 成功：公司 A（20XX 年）→ 5 年後成為基本面驅動暴漲股
   - 失敗：公司 B（20XX 年）→ 特徵相似，但沒有大漲

❓ 不確定性：歷史上特徵相似的案例不多，判斷依據有限
```

使用者也可以繼續追問，例如「為什麼營業現金流低於淨利是警訊？」，或問同業比較、歷年變化、公司近況。網站另有**高潛力股清單**（列出某年模型分數最高的公司）和**回測成果**頁面，見下方 [網站](#網站)。

> **關於分析日期**：系統以每年 **4 月底**為判斷時點（前一年年報已全部公告）。輸入其他日期時，會自動退回「不晚於該日的最近一個 4 月底」，例如輸入 2024-10-15，實際以 2024-04-30 的資料分析。
>
> **關於相似案例**：案例的結果要 5 年後才知道，所以只會從「分析日往前 5 年以上」的歷史中找。資料從 2013 年開始，分析日早於 2018 年 4 月時不會顯示相似案例。

### 系統怎麼運作

```
① 收集資料 → ② 計算特徵 → ③ 模型預測 → ④ 找證據 → ⑤ AI 寫報告 → ⑥ 數字核對
```

1. **收集資料**：從 FinMind 抓所有上市公司（含已下市）的財報、月營收、股價、除權息資料
2. **計算特徵**：只用前一年度的年報與月營收、分析日前的股價，算出 10 項指標＋產業類別，例如本益比、ROE、年營收成長率、過去一年漲幅
3. **模型預測**：用 LightGBM 算出這家公司成為「未來 5 年報酬前 5%，而且營收有實質成長」的模型分數
4. **找證據**：
   - SHAP：哪些指標把模型分數推高、哪些拉低
   - 相似案例：歷史上指標最像的公司，後來漲了還是沒漲
   - 領域規則：檢查盈餘品質、估值過高兩種警訊，並附上規則說明與文獻出處
5. **AI 寫報告**：大型語言模型（LLM）把上面的結果整理成看得懂的文字
6. **數字核對**：程式檢查報告中的每個數字都和計算結果一致，不一致就重寫

### 怎麼知道它有沒有用

用 2013–2020 年的歷史資料做回測：只用過去的資料訓練模型，再拿它預測「之後」的年份，看預測排名前 20、前 50 名中，有多少家真的成為暴漲股。同時和隨機挑選、單一指標選股、買進持有 0050 等方法比較。詳細實驗設計見 [DESIGN.md](DESIGN.md) 第 11 節。

### 名詞小辭典

| 名詞 | 意思 |
|---|---|
| 暴漲股（multibagger） | 本專題定義為：未來 5 年含息報酬排名全體上市股票**前 5%**，**而且**同期營收年複合成長 ≥ 10% 的公司（延伸目標會再加入 EPS 條件）。只看報酬前 5% 的版本作為對照 |
| 基準率 | 訓練期資料中暴漲股所占的比例；模型分數要和它比，才知道高不高（評估時改用同輪可評估母體的實際正例率） |
| 含息報酬 | 股價漲跌加上配息配股，並假設股利再投入同一檔股票 |
| Point-in-Time（時間一致） | 只使用分析當時已經公開的資料 |
| 回測 | 用歷史資料模擬「如果當時用這個方法，結果會怎樣」 |
| Agent | 能自己規劃步驟、呼叫工具、整合結果的 AI 系統 |

---

## 專題狀態：核心目標與主要延伸目標已完成（2026-12-17）

### 已完成

- [x] 資料可行性驗證（`verify_data.py`）：抽樣 30 檔（上市中 20、已下市 10），確認 7 種資料的可得性、起始年份、研究樣本量
- [x] 用「每日股價＋除權息結果」自行計算 5 年含息報酬（免費 API 不提供還原股價）
- [x] 台積電 4 季 EPS 與收盤價，與券商 App 核對 5/5 一致；另以 Yahoo 股市核對 4 季 EPS、3 個月營收、收盤價，8/8 一致（[`results/tsmc_crosscheck.csv`](results/tsmc_crosscheck.csv)）
- [x] 系統設計文件（`DESIGN.md`）與規劃中程式的骨架
- [x] 全市場資料收集（[`collect_data.py`](collect_data.py)）：1,322 檔（含 2012 年後下市）× 7 種資料，9,256 個任務 0 失敗；之後補抓減資、分割參考價，以及延伸用的外資持股與三大法人買賣超，共 11 種，皆 0 失敗；2026-11-12 研究範圍改用證交所上市清單與終止上市名單，為 1,171 家（現在上市 1,089、2012 年後終止上市 82）；可中斷接續、自動等待 API 額度。結果見 [`results/collect_summary.md`](results/collect_summary.md)
- [x] 資料管線 Demo 網頁（早期雛形）：示範特徵、5 年含息報酬與營收成長的計算（有全市場資料就用全市場，否則用 30 檔抽樣）（[`app.py`](local_site/app.py)、[`demo_pipeline.py`](demo_pipeline.py)），見下方 [早期資料管線 Demo](#早期資料管線-demo)

### 核心目標（全部完成）

- [x] Point-in-Time「公司 × 年份」資料集：主要標記（報酬前 5%＋營收成長）、對照標記（[`build_dataset.py`](build_dataset.py)）：2013–2020 年 6,193 列，`y_main` 正例 190 筆（各年 2.1%～3.9%）；各年統計見 [`results/dataset_summary.csv`](results/dataset_summary.csv)
- [x] LightGBM 與邏輯迴歸，三輪 walk-forward（[`train.py`](train.py)）：參數事先固定，含時間一致性 assert；訓練正例 17 / 41 / 57 筆，各輪筆數見 [`results/train_summary.csv`](results/train_summary.csv)（評估見下方 E1–E3）
- [x] 實驗 E1 排序品質（[`evaluate.py`](evaluate.py)）：LightGBM、邏輯迴歸、隨機 1,000 次、低 P/B、高 ROE、Yartseva 啟發規則；結果見 [`results/e1_ranking.csv`](results/e1_ranking.csv) 與 DESIGN 11.5
- [x] 實驗 E2 組合表現（[`evaluate.py`](evaluate.py)）：每輪前 50 檔等權買進持有 vs 0050、隨機 50 檔（毛報酬；扣交易成本的版本見延伸目標）；結果見 [`results/e2_portfolio.csv`](results/e2_portfolio.csv) 與 DESIGN 11.5
- [x] 實驗 E3 特徵關聯（[`evaluate.py`](evaluate.py)）：五等分正例率與 8 年穩定性、三組中位數（依下市分層）、LightGBM SHAP；結果見 `results/e3_*.csv` 與 DESIGN 11.5
- [x] 2 條領域規則（盈餘品質、估值過高），附固定說明與文獻出處（[`rules.py`](rules.py)、[`knowledge/`](knowledge/)）：Sloan (1996)、Lakonishok et al. (1994)，門檻只用訓練特徵年計算（[`results/rule_thresholds.csv`](results/rule_thresholds.csv)）
- [x] LLM Agent（[`agent.py`](agent.py)）：模型分數與當年名次、SHAP、kNN 相似案例、領域規則、Gemini（`gemini-3.5-flash-lite`）報告與數字核對（最多 3 輪，失敗改用模板報告）、追問；`python agent.py` 自我檢查
- [x] 實驗 E4 報告品質（[`evaluate.py`](evaluate.py)）：Agent vs 直接 LLM，90 個樣本 × 3 次；數字正確率 Agent 1.000、直接 LLM 0.623（差 +0.377，95% 信賴區間 0.359～0.397），Agent 模板退回率 10.4%；結果見 [`results/e4_summary.csv`](results/e4_summary.csv) 與 DESIGN 11.5
- [x] Streamlit 個股分析頁（[`local_site/analysis_page.py`](local_site/analysis_page.py)，`local_site/app.py` 分頁④）：F1–F4 皆為真資料；分析日 2018–2026 可評分（2021 年起為上線版模型，無測試結果）

### 延伸目標（視時程加入）

- [x] 基本面確認加入 EPS 條件（另存為 `y_main_eps`；幾乎不篩選，主要標記仍只用營收，見 DESIGN 11.4）
- [x] E5 敏感度分析（[`evaluate.py`](evaluate.py)）：對照標記 `y_raw` 與營收門檻 5% / 10% / 15% 各自重訓 LightGBM；門檻 10%、15% 勝過隨機的輪次多於 `y_raw` 與 5%，沒有單一門檻三輪皆最好；結果見 [`results/e5_sensitivity.csv`](results/e5_sensitivity.csv) 與 DESIGN 11.5（觀察期 3 年、結束價 5 / 60 日列為 Future Work）
- [x] 對話式網站（[`local_site/chat_app.py`](local_site/chat_app.py)，2026-12-01，只在本機）：首頁高潛力股清單（全市場篩選 F5 第一版）、K 線、多倍股雷達、右側可收合對話（追問可問方法、同業比較、歷年變化、公司介紹與近況）
- [x] 新聞與公司資訊（[`news.py`](news.py)）：證交所重大訊息與公開資訊觀測站公司基本資料（Gemini 整理，數字與日期回原文核對）；經濟日報、工商時報、TechNews、MoneyDJ 只列標題與連結（這些網站不允許 AI 使用內容）
- [ ] E4 使用者人工評分
- [x] 網站回測成果頁（F6）與全市場篩選的條件篩選（產業、市值）：`chat_app.py`「回測」頁與首頁
- [x] E2 納入交易成本（[`results/e2_portfolio_net.csv`](results/e2_portfolio_net.csv)）：手續費與證交稅，報酬約少 1 個百分點，結論不變
- [x] 線上精簡版 [`public_site/public_app.py`](public_site/public_app.py)（高潛力股清單、AI 分析與多倍股雷達、回測、當日重要事件、方法說明；不含 FinMind 數值；每日 AI 上限），已模擬部署測試
- [x] 實際部署至 Streamlit Community Cloud：[線上網站](https://aiot-finalproject-multibaggerscout-aiagent-jq7jh2gv47qpqhvptxq.streamlit.app/)（主檔 `public_site/public_app.py`）
- [x] 期末論文（IEEE 研討會論文格式）：[PDF](paper/Multibagger_Scout_paper.pdf)、[LaTeX](paper/main.tex)；架構圖、資料集與切分、E1–E5 完整結果、潛力等級命中、網站實作

各項目未完成時的替代方案見 [DESIGN.md](DESIGN.md) 第 2.3 節。

### 不納入本專題（列為 Future Work）

RAG 知識庫、補齊已下市公司財報、其他領域規則（資產成長快於 EBITDA 成長、景氣循環股）、使用季報與當年度月營收。

---

## 網站

網站有兩個版本，數字一律由程式計算，AI 寫的文字中的數字都會自動核對：

| 版本 | 網址／啟動 | 內容 |
|---|---|---|
| **線上公開版** | [點我開啟](https://aiot-finalproject-multibaggerscout-aiagent-jq7jh2gv47qpqhvptxq.streamlit.app/)（`public_site/public_app.py`） | 高潛力股、使用說明、AI 分析、回測、當日重要事件、方法說明、關於；不含財報與股價數值 |
| **本機完整版** | `streamlit run local_site/chat_app.py`（`local_site/chat_app.py`） | 再加上 K 線、財報數值、各年份的分析、新聞頁 |

操作方式與每個畫面怎麼看見 [USAGE.md](USAGE.md)。

### 線上公開版

| 分頁 | 內容 |
|---|---|
| 🚀 高潛力股 | 最新一年模型名次前 10 檔（可展開為高潛力全部或高＋中），附等級、模型主要依據、規則提醒、產業與規模 |
| 📘 使用說明 | 第一次使用的操作步驟 |
| 🤖 AI 分析 | 輸入股票代號：多倍股雷達、重點摘要、AI 深入報告、建議追問與自由提問（可貼自己的 Gemini 金鑰） |
| 📊 回測 | E1 排序品質、E2 前 50 檔 vs 0050、各潛力等級命中比例、E5 不同定義（只讀 `results/`） |
| 📰 當日重要事件 | 證交所重大訊息精選（數字與日期回原文核對）＋媒體頭條連結 |
| 📖 方法說明、ℹ️ 關於 | 方法、資料來源、限制與免責聲明 |

線上版只放**不含 FinMind 個股原始數值**的內容（2018–2020 的清單另附事後結果）；K 線與財報數值只在本機的 `chat_app.py`。

**公開分析包**（`public_site/data/public_pack.json`）由 `python export_public.py` 在本機匯出：最新一年每檔的名次、等級、分數、模型看重的因素（推高或拉低）、特徵在全市場偏高或偏低、規則是否觸發、相似案例；不含財報、股價、特徵值與門檻。每年重跑 `build_dataset.py`、`train.py` 後要再匯出一次。

| 安全設計 | 說明 |
|---|---|
| 不散布授權資料 | 不讀 `data/`、`models/`；只用 repo 內的彙總結果與官方開放資料 |
| 限制 AI 用量 | 全站每天最多 200 次真實呼叫 Gemini（讀快取不算，超過改用程式產生的報告）；每位訪客每次瀏覽最多 20 次；提問最多 200 字；當日精選每天最多呼叫一次 |
| 金鑰不進 repo | 只從環境變數讀取；`.env`、`.streamlit/secrets.toml` 都在 `.gitignore` |
| 訪客自己的金鑰（選用） | 只存在該訪客這次瀏覽的記憶體，不寫入檔案或 log；使用時不計入全站與每次瀏覽上限 |
| 連結安全 | 媒體連結只接受該媒體自己網域的 http(s)；頁面文字跳脫 HTML |
| 不洩漏設定 | 訪客模式隱藏開發者選單、不顯示錯誤細節（`.streamlit/config.toml`） |

**部署步驟（2026-12 已完成部署；以下供重新部署參考）**：

1. 本機先試看（在專案根目錄執行）：`streamlit run public_site/public_app.py`
2. 確認 repo 沒有 `data/`、`models/`、`cache/`、`.env`（`git status` 與 GitHub 網頁各看一次）
3. 到 [Streamlit Community Cloud](https://share.streamlit.io/) 用 GitHub 登入 → New app → 選本 repo、分支 `main`、主檔案（Main file path）填 **`public_site/public_app.py`**；Advanced settings 的 Python 版本選 **3.12**（`requirements.txt` 已固定為本機測過的套件版本）
4. （建議）Advanced settings → Secrets 填入 `GEMINI_API_KEY = "..."`；不填時「當日重要事件」改列原文主旨，AI 深入報告與提問只有自己貼金鑰的訪客能用
5. 部署後檢查：七個分頁都能開、沒有個股股價或財報數字、看不到開發者選單；「當日重要事件」與個股的「公司在做什麼」有內容（確認證交所與公開資訊觀測站從雲端主機連得到）
6. **之後更新**：push 到 `main` 後網站會自動拉新程式，但不會重新載入已匯入的模組；改到 `site_common.py`、`agent.py`、`news.py`、`public_site/public_agent.py` 等被匯入的檔案時，要到 Manage app →「⋮」→ **Reboot app** 重新啟動，否則可能出現 AttributeError

> 線上的 `cache/` 是暫存的：網站休眠喚醒或重新部署後會清空，因此 ① 每日 200 次的計數會重新計算；② 重大訊息只看得到證交所最近一個發言日（不會累積歷史）；③ AI 回應快取要重新建立。作業展示用途可以接受，正式服務需改用外部儲存。
>
> 名次、分數等分析結果由 FinMind 資料衍生，正式公開前建議再確認授權（例如詢問老師或查看 FinMind 使用條款）。訪問密碼目前沒有加，需要時可以再加。

### 本機完整版

對話式網站，只在本機執行（含 K 線與財報數值，FinMind 授權不允許公開），需要先跑完 `build_dataset.py`、`train.py`（步驟見下方「早期資料管線 Demo」的指令與 [USAGE.md](USAGE.md)）。

```bash
streamlit run local_site/chat_app.py --server.address localhost --server.port 8503 --theme.base dark
python collect_data.py --update-prices   # （選用）補抓上市中股票與 0050 的最新股價，K 線才會畫到最近（約 1,100 次 API）
```

| 頁面 | 內容 |
|---|---|
| 首頁 | 高潛力股清單：選分析日，列出當年模型分數前 5%（可加列前 20%），可依產業、最低市值篩選，點一列開啟分析；2020 年以前另列事後結果 |
| 分析 | K 線（只畫到分析日）、評分卡、多倍股雷達（全市場位置、各等級過去命中比例、與過去多倍股比較、最像的過去多倍股、事後結果）、Agent 報告；右側可收合的對話：可追問報告、方法（門檻怎麼算）、同業比較、歷年變化、公司在做什麼（公開資訊觀測站主要業務）、公司近況（只用於最新一年的分析日）；K 線可顯示分析日之後的走勢（淡藍底色，模型不使用） |
| 回測 | E1 排序品質（各方法 vs 隨機區間）、E2 前 50 檔 5 年報酬 vs 0050、各潛力等級命中比例、E5 不同定義（只讀 `results/`） |
| 新聞 | 當日重要事件：證交所重大訊息由 Gemini 精選（數字與日期回原文核對）；經濟日報、工商時報、TechNews、MoneyDJ 的 RSS 只列標題與連結（不交給 AI）；目前分析股票的近期消息 |
| 歷史 | 本次開啟後分析過的股票 |

### 早期資料管線 Demo

> 資料管線雛形：示範特徵與 5 年結果的計算，非模型預測，也不是選股建議。研究與教學用途，不構成投資建議。

在正式訓練模型之前，先把「特徵怎麼算、5 年後的結果怎麼判定」做成可以操作的網頁，確認計算規則照 [DESIGN.md](DESIGN.md) 實作。這個網頁**不訓練模型、不接 LLM、不呼叫 API**，只讀本機資料：有 `collect_data.py` 抓好的全市場資料（`data/raw/`）就用全市場，否則用 `verify_data.py` 的 30 檔抽樣（`cache/`）。頁面標示資料來源 FinMind（FinMind 授權要求）。

| 分頁 | 內容 |
|---|---|
| ① 我們要找什麼樣的股票 | 用白話說明主要標記，並自動挑出三個例子：報酬遠高於 0050 且營收有成長、報酬高但營收沒成長、期間下市而無法判定 |
| ② 時光機 | 選股票與特徵年，看當時可用的 10 項特徵（每項標明來源資料與公告時間、缺值原因）與 5 年後的結果 |
| ③ 總表 | 每檔每年一列，可排序、可篩選 |

② 時光機、③ 總表與 ① 的個股例子會顯示 FinMind 原始數值，只在本機有原始資料（`data/raw/` 或 `cache/`）時出現；沒有原始資料時只顯示 ① 的說明文字與 ④ 個股分析。

![我們要找什麼樣的股票](results/demo/1_target.png)

<details>
<summary>其他兩個分頁的截圖</summary>

![時光機](results/demo/2_time_machine.png)

![30 檔總表](results/demo/3_table.png)

</details>

**在自己電腦上執行**（網頁只在本機開啟；FinMind 不允許再散布原始資料，所以原始資料不上傳、沒有公開網址）：

```bash
pip install -r requirements.txt
python verify_data.py      # 抓 30 檔抽樣資料到 cache/（約 215 次 API，抓過就不再抓；股票清單也從這裡來）
python collect_data.py     # （選用）抓全市場資料到 data/raw/（約 9,300 次 API，約 4～5 小時，可中斷接續）
                           #   進度：python collect_data.py --status
python -c "import verify_data as v; [v.fetch(d, '0050', v.START_DATE) for d in ('TaiwanStockPrice', 'TaiwanStockDividendResult')]"
                           # 補抓 0050 作為對照（2 次 API）
python build_dataset.py    # 分頁④需要：2013–2020 資料集＋2021–2026 特徵（需全市場資料）
python train.py            # 分頁④需要：三輪模型＋上線版模型
streamlit run local_site/app.py --server.address localhost   # 瀏覽器開啟 http://localhost:8501（全市場第一次開啟約需 4 分鐘計算特徵，之後讀本機快取）
```

分頁④「個股分析」的 LLM 報告與追問需要在 `.env` 設定 `GEMINI_API_KEY`；沒有金鑰時仍可使用，報告改為程式產生的模板報告。

計算規則與限制（例如正式資料集建立前不做前 5% 排名、減資與分割的還原、興櫃期間排除、價格異常與 IFRS 口徑改變的處理）見 [DESIGN.md](DESIGN.md) 第 11.3 節。

---

## 快速開始

1. 安裝 **Python 3.11 以上**（建議 3.12；`requirements.txt` 固定的 pandas 3 需要 3.11 以上）
2. 下載專案並安裝套件：

   ```bash
   git clone https://github.com/yui000130/AIoT-FinalProject-MultibaggerScout-AIagent.git
   cd AIoT-FinalProject-MultibaggerScout-AIagent
   pip install -r requirements.txt
   ```

3. （選用）設定 API Token：把 `.env.example` 複製成 `.env`，填入 FinMind Token。
   不註冊也能執行（免費額度約每小時 300 次）；註冊後約每小時 600 次。

   **取得 Token**：到 [FinMind 官網](https://finmindtrade.com/) 免費註冊並登入，在會員頁面複製 API Token。
   API 使用說明請見 [FinMind 文件](https://finmind.github.io/)。

   ```bash
   cp .env.example .env      # Windows PowerShell：Copy-Item .env.example .env
   ```

   > `.env` 已被 `.gitignore` 排除，**請勿上傳到 GitHub**。

4. 執行資料驗證：

   ```bash
   python verify_data.py
   ```

   約使用 215 次 API。抓過的資料會快取在 `cache/`，重跑不會再花次數；如果中途次數用完，一小時後重跑會接著抓。

5. （選用）在本機開啟網站：見上方 [網站](#網站) 與 [USAGE.md](USAGE.md)。

### `verify_data.py` 輸出檔案（`output/`）

| 檔案 | 內容 |
|---|---|
| `1_sample_coverage.csv` | 30 檔抽樣股票 × 7 種資料：是否抓到、筆數、最早與最晚日期 |
| `2_dataset_summary.csv` | 各資料集在上市中與已下市公司的抓取率、最早日期 |
| `3_sample_size_estimate.csv` | 每個視窗起始年的樣本量推估（現存公司數與含下市公司的上限） |
| `3_delisting_by_year.csv` | 2012 年後每年下市櫃家數 |
| `4_five_year_returns.csv` | 抽樣股票的 5 年價格報酬與含息報酬示範 |
| `4_tsmc_total_return.png` | 台積電 2019-04 → 2024-04 價格指數與含息報酬指數比較圖 |
| `5_tsmc_crosscheck.csv` | 台積電 EPS、月營收、收盤價核對表（空欄位供填入看盤 App 數值） |
| `summary.md` | 以上結果的 Markdown 總結 |

---

## 資料來源與授權

| 來源 | 用途 | 說明 |
|---|---|---|
| [FinMind](https://finmindtrade.com/) | 財報、月營收、股價、本益比、除權息、上市與下市名單 | 免費方案**限非商業用途**；本專題僅用於課程研究 |

- FinMind 免費版**不提供還原股價與市值**：含息報酬由「每日股價＋除權息結果」自行計算；市值規劃由股價與股本自行計算。
- `cache/` 與 `output/` 為 API 原始資料與衍生結果，已排除於版本控制之外，不在 repo 中重新散布。

---

## 目錄結構

```
.
├── README.md                 # 本檔案
├── DESIGN.md                 # 系統設計文件
├── requirements.txt          # Python 套件
├── .env.example              # 環境變數範本（Token、API 端點）
├── .gitignore
├── .streamlit/               # Streamlit 設定（訪客模式隱藏開發者選單）
├── .devcontainer/            # GitHub Codespaces／Dev Container 設定
├── verify_data.py            # 已完成：資料可行性驗證
├── demo_pipeline.py          # 已完成：Demo 用的 Point-in-Time 計算（全市場或 30 檔抽樣）
├── collect_data.py           # 已完成：全市場資料收集（可中斷接續）
├── build_dataset.py          # Point-in-Time 特徵與標記資料表（→ data/dataset.parquet；2021–2026 特徵 → data/live_features.parquet）
├── train.py                  # 已完成：LightGBM 與邏輯迴歸三輪 walk-forward 訓練；個股分析用的上線版模型
├── evaluate.py               # 已完成：E1–E3 回測、Baseline 比較與特徵關聯；E4 報告品質；E5 敏感度分析
├── rules.py                  # 領域規則檢查（盈餘品質、估值過高）
├── agent.py                  # 已完成：LLM Agent（工具、報告、數字核對、追問）
├── news.py                   # 證交所重大訊息與媒體 RSS（快取在 cache/news/，不上傳）
├── export_public.py          # 匯出公開分析包與清單 → public_site/data/*.json（不含 FinMind 數值）
├── site_common.py            # 兩個網站共用：版面、報告呈現、回測頁、當日重要事件頁（只讀 results/ 與官方資料）
├── public_site/              # 線上精簡版（可公開部署；Streamlit Cloud 主檔 public_site/public_app.py）
│   ├── public_app.py         # 高潛力股、AI 分析（深入報告、自己的金鑰）、回測、當日重要事件、方法說明、關於
│   ├── public_agent.py       # 線上版 AI Agent（只用公開分析包與官方資料）
│   └── data/                 # 公開分析包與清單（export_public.py 匯出，會上傳）
├── local_site/               # 本機版（含 FinMind 數值，只在本機執行）
│   ├── chat_app.py           # 對話式網站（高潛力股清單、K 線、多倍股雷達、報告、對話）
│   ├── app.py                # 資料管線 Demo＋個股分析頁（舊版）
│   └── analysis_page.py      # 個股分析頁（F1–F4；按下按鈕才呼叫 Gemini）
├── USAGE.md                  # 使用說明
├── knowledge/                # 規則說明與文獻出處
│   └── README.md
├── results/                  # 驗證結果、Demo 截圖、訓練筆數與實驗 E1–E5 結果
│   ├── README.md
│   └── demo/                 # Demo 網頁截圖
├── paper/                    # 期末論文：PDF（Multibagger_Scout_paper.pdf）、LaTeX（main.tex）、OpenSpec 章節規格、專業摘要
│   └── README.md
├── cache/                    # 執行後產生：API 回應快取（不上傳）
└── output/                   # 執行後產生：驗證結果（不上傳）
```

---

## 主要參考文獻

完整清單與編號見 [DESIGN.md 參考文獻](DESIGN.md#參考文獻)；每篇在專題中的用途與讀到的結論見 [`knowledge/`](knowledge/)。

- 多倍股與長期報酬：Yartseva (2025)；Bessembinder et al. (2023, *FAJ*)；Bessembinder (2020, Extreme Stock Market Performers Part IV)
- 特徵的近年與台股依據：Jensen, Kelly & Pedersen (2023, *JF*)；Bui et al. (2023, *Pacific-Basin Finance Journal*)；Gu, Kelly & Xiu (2020, *RFS*)
- 領域規則：Sloan (1996, *The Accounting Review*)；Lakonishok, Shleifer & Vishny (1994, *JF*)
- Agent 設計：Chen et al. (2023, Program of Thoughts)；He et al. (2025, Chronologically Consistent LLMs)

## 組員與分工

| 組員 | 提案階段 | 期末負責 |
|---|---|---|
|  | 動機與文獻 | Agent（LLM）與 Streamlit 網站 |
|  | 領域研究 | 領域規則、知識庫、使用者評估、簡報與影片統籌 |
|  | 技術與資料 | 資料收集、資料集、模型與回測 |
