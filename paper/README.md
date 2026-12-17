# Multibagger Scout｜論文與報告文件

台股潛力股探勘 AI Agent（Multibagger Scout）的期末論文（IEEE 研討會論文格式，原以 ICEIB 2027 為目標；課程作業，不投稿）與報告工作區。

**2026-11-26 更新**：論文依系統設計文件 [`DESIGN.md`](../DESIGN.md) **v0.8** 與實際實驗結果（E1–E4）重寫；同日補上延伸實驗 E5（標記定義敏感度）。論文中的數字都來自本 repo 根目錄的 [`results/`](../results/)。

**位置說明**：本資料夾原本是獨立的 repo [AIoT-DIC4](https://github.com/yui000130/AIoT-DIC4)，2026-11-26 搬進本 repo（含當天尚未推上 DIC4 的 E5 修改）；之後論文只在這裡修改，AIoT-DIC4 不再更新。沒有搬入的檔案：`IEEEtran.pdf`（舊版 PDF；本 repo 只上傳 Overleaf 編譯的期末論文 PDF）、`.agents/`（OpenSpec 的 AI 助手技能設定）。

## 文件總覽

| 文件 | 內容 | 狀態 |
| --- | --- | --- |
| [期末論文 PDF](Multibagger_Scout_paper.pdf) | `main.tex` 在 Overleaf 編譯的結果 | 2026-12-17；改 `main.tex` 後要重新編譯並覆蓋這個檔案 |
| [論文原始檔 (LaTeX)](main.tex) | IEEE `IEEEtran` 雙欄研討會論文格式（課程作業，不投稿、不限頁數），章節對應 A–Z 規範 | 2026-12-17 依 v0.9 擴充：架構圖、資料集與切分表、完整 E1–E5、潛力等級命中、網站實作；本機沒有 LaTeX，在 Overleaf 編譯 |
| [OpenSpec 論文規格設定](openspec/config.yaml) | ICEIB + A–Z 寫作規範與 `000`–`006` 章節 Changes | 2026-11-26 更新 |
| [專業摘要](專業摘要.md) | 約 500 字中文專業摘要 | 2026-11-26 加入實驗結果 |
| [專題設計規範檢核](專題設計規範檢核.md) | 依 A2Z outline（2020 A-Z SOP）逐章檢核 | 原檢核保留，開頭加上目前補齊狀態 |
| [A–F 最新研究證據補強](Multibagger%20Scout%20A–F%20最新研究證據補強.md) | Abstract A–F 的研究數據、案例新聞與引用清單 | 未更動（素材來源，論文只引用其中可查證的部分） |
| [A–Z 檢核資訊圖表](MultibaggerScout_A2Z_A4.png) | A4 橫式資訊圖表 | 舊版（依提案階段繪製） |

## 論文的 A–Z 對應

| 章節 | A–Z 項目 | 內容 |
| --- | --- | --- |
| Abstract | A–F | 動機、挑戰、方法、資料與設計、實驗、**實際結果** |
| I. Introduction | G–L | 背景、四個挑戰、文獻與缺口、RQ1–RQ3 與貢獻、章節結構 |
| II. Related Work | M–O | 四個文獻流派、本研究定位、**4 流派 × 5 面向**比較矩陣（Table I） |
| III. Proposed Design | PA–PM | 目標與 PoT 原則、數學定義（含息財富、20 日平均、前 5% 標記、營收 CAGR、UNKNOWN、時間一致性限制）、8 模組架構、Algorithm 1–2、**真實案例走訪**（1310 台苯，2018-04-30） |
| IV. Experiments | Q–V | 資料與三輪 walk-forward、固定參數表（不調參）、指標與基準、事先固定的判準、E1–E5 結果、效度威脅 |
| V. Conclusion | W–Z | 方法總結、優勢、成果、限制與未來工作 |

## 主要結果（摘自論文）

- **E1 排序品質**：LightGBM 的 PR-AUC 在第 1、3 輪高於隨機 1,000 次的第 95 百分位（0.082、0.081）；邏輯迴歸、低 P/B、高 ROE、Yartseva 啟發規則三輪都在隨機範圍內
- **E2 組合表現**：LightGBM 前 50 的 5 年毛報酬 +62.9% / +195.8% / +157.8%，0050 為 +75.3% / +125.8% / +135.4%；只有第 3 輪高於隨機第 95 百分位
- **E3 特徵關聯**：過去 12 個月報酬與年營收成長率的關聯最明顯；Yartseva 的美股十倍股方向在台股大多不成立
- **E4 報告品質**：數字正確率 Agent 1.000、直接 LLM 0.623（差 +0.377，95% 信賴區間 0.359～0.397）；Agent 模板退回率 10.4%
- **E5 標記敏感度（延伸）**：只看報酬前 5% 或營收門檻 5% 時，LightGBM 三輪只有第 3 輪 PR-AUC 高於隨機；門檻 10%、15% 勝過隨機的輪次與指標較多，沒有單一門檻三輪皆最好；主要標記維持 10%

## 待辦

- 2026-12-17 已在 Overleaf 編譯（9 頁）並檢查版面：圖 1、表格位置、E4／E5 表格寬度都正常；之後改 `main.tex` 要重新編譯並覆蓋 `Multibagger_Scout_paper.pdf`
- 引用 [1][6][7][8][11] 已上網核對（12-17）；[3] S&P 網站擋自動讀取，需手動核對 Introduction 那句「前四分之一基金幾乎無法連續五年留在前四分之一」
- 作者與單位已確認：陳怡安 Yi-An Chen、許雁婷 Yan-Ting Hsu、游雅筑 Ya-Jhu You；中興大學資工系
