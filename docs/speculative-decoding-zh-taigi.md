# Whisper 推測式解碼：華語與台語

Gufo HIP 可用多語版 `whisper-base` 加速 `large-v2` 的華語或日語短片純文字轉錄。開啟時間戳或需要跨視窗時，仍由 `large-v2` 單獨解碼。英文用 `distil-large-v2`。台語實驗中，Breeze-ASR-26 單跑較快：21.43 秒拼接樣本的本機 HTTP 延遲是 615.5 ms，加 Base 草稿反而變慢。

> 0.2.0 的 Breeze 支援台語純文字轉錄；直接讀取官方兩個分片。不提供台語自動語言偵測、分段時間戳或推測式解碼。以下加草稿的數據來自舊版隔離實驗。

## 台語目標：Breeze-ASR-26

[Breeze-ASR-26](https://huggingface.co/MediaTek-Research/Breeze-ASR-26) 以 Whisper `large-v2` 為基礎，使用 80 個 Mel 頻帶、32 層解碼器與 51,865 個 token。模型把台語語音轉成華語漢字，不是輸出台語正字。

### 原生 HIP 速度

以 Gufo v0.45.0、擴充版本 `c15fda5721` 在 Radeon 8060S 實測。該原型將 [Breeze 官方權重 `7b99268`](https://huggingface.co/MediaTek-Research/Breeze-ASR-26/tree/7b992682e7f5ceedd0a41ebec240f01ba469d19e) 的兩個 F32 分片無損合併並逐位元組核對；0.2.0 正式路徑不需合併。

錄音來自[數發部台語示範語料測試集 `bd6f662`](https://huggingface.co/datasets/adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-hokkien-sample/tree/bd6f66281acd082d26cd5e40f8d6289e2adf40d1)。拼接樣本按表格順序排列，段間各插入 0.4 秒靜音。速度對照統一指定 `zh` 前綴、關閉時間戳；暖機後各量五次取中位數，含本機 HTTP 上傳與回傳，不含模型載入。

| 台語錄音 | 秒數 | 原版 large-v2 | Breeze 單跑 | Breeze＋多語 Base ×4 | 草稿採用 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `test-000000010` | 4.36 | 247.0 ms | 229.8 ms | 248.2 ms | 2 / 4 |
| `test-000000026` | 4.43 | 312.5 ms | 350.6 ms | 406.3 ms | 6 / 28 |
| `test-000000067` | 5.94 | 321.2 ms | 294.7 ms | 339.0 ms | 3 / 21 |
| `test-000000097` | 5.51 | 311.7 ms | 312.9 ms | 373.2 ms | 4 / 25 |
| 四段拼接 | 21.43 | 520.0 ms | 615.5 ms | 715.8 ms | 17 / 80 |

Breeze 單跑拼接樣本時，處理速度約為即時的 **34.8 倍**。加 Base 後，五組延遲增加約 8–19%，輸出 token 與 Breeze 單跑完全一致。原版 `large-v2` 只作為同錄音的速度對照；草稿輸出一致性以 Breeze 單跑為準。

拼接樣本自動偵測為 `lo`，不能視為台語辨識結果。兩段獨立錄音與拼接樣本開啟時間戳後均無分段。語料標註是台語正字，與 Breeze 的華語用字不同，因此本輪不計字元錯誤率；未測超過單視窗的台語音檔。

## 另測的華語草稿：BELLE

[Belle-distilwhisper-large-v2-zh](https://huggingface.co/BELLE-2/Belle-distilwhisper-large-v2-zh) 是 2 層解碼器的華語草稿。雖然 BELLE 和 Breeze 的 `added_tokens.json` 檔案不同，與各自的 `vocab.json` 合併後，51,865 個 token ID 完全一致。另在 Transformers／ROCm FP16 用三個樣本測試，讓 BELLE 跑獨立 encoder：只採用 8 / 212 個候選，輸出 token 完全一致，但三組都比 Breeze 單跑慢。這不是 Gufo 原生 HIP 的效能。

若要再測專用草稿，可考慮以 Breeze 為教師、凍結其 encoder，只蒸餾較淺的解碼器。`distil-large-v2` 官方權重只針對英文，不是華語或台語草稿。v3 系列的多語草稿也不能直接替代 v2 草稿，因為其 Mel 輸入和時間戳 token ID 不同。

## 判定依據

以含台語／華語交錯的真實錄音，分開測有無時間戳。記錄每輪連續接受的草稿 token 數、草稿成本與端到端延遲。對照同一個 Breeze 目標不做推測時的 token 序列和分段時間戳；接受率高但沒有實際加速，或批次驗證改變輸出，都不能視為通過。

來源：[Breeze Taigi 論文與資料說明](https://arxiv.org/abs/2603.19259)、[Whisper 與 Distil-Whisper 的推測式解碼參考](https://huggingface.co/blog/whisper-speculative-decoding)。
