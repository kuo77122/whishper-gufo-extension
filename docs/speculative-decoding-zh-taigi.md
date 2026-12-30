# Whisper 推測式解碼：華語與台語

Gufo HIP 可用多語版 `whisper-base` 加速 `large-v2` 的華語或日語短片純文字轉錄。開啟時間戳或需要跨視窗時，仍由 `large-v2` 單獨解碼。英文用 `distil-large-v2`；台語尚未驗證，不能沿用華語或英文的草稿接受率。Breeze-ASR-26 適合當台語測試的目標模型，不適合當草稿。

## 台語目標：Breeze-ASR-26

[Breeze-ASR-26](https://huggingface.co/MediaTek-Research/Breeze-ASR-26) 以 Whisper `large-v2` 為基礎，使用 80 個 Mel 頻帶、32 層解碼器與 51,865 個 token。模型把台語語音轉成華語漢字，不是輸出台語正字。

既有 Gufo HIP 路徑可重用相同模型形狀，但目前載入器只接受單一 `model.safetensors`，Breeze 則發布了兩個 safetensors 分片和索引。先支援讀取分片或無損合併，再以 Breeze 自己的生成設定建立無草稿基準。核對語言前綴、時間戳模式與跨視窗行為，不拿 OpenAI 原版 `large-v2` 的輸出當成 Breeze 的基準。

## 另測的華語草稿：BELLE

[Belle-distilwhisper-large-v2-zh](https://huggingface.co/BELLE-2/Belle-distilwhisper-large-v2-zh) 是 2 層解碼器的華語候選。它與 Breeze-ASR-26 的 `vocab.json` 在 Hugging Face 上有相同的 blob ID，但 `added_tokens.json` 不同。接入前須核對控制及時間戳 token 的實際 ID 和語義，而不是只驗詞彙大小。BELLE 經全量微調，不能假設能直接使用 Breeze 的 encoder 輸出；若要各跑一次 encoder，兩者耗時都要算進端到端結果。

華語辨識準確率不能預測 BELLE 對台語語音的草稿接受長度。若真實台語錄音上的接受率不足，可考慮以 Breeze 為教師、凍結其 encoder，只蒸餾一個較淺的解碼器。`distil-large-v2` 官方權重只針對英文，不是華語或台語草稿。v3 系列的多語草稿也不能直接替代 v2 草稿，因為其 Mel 輸入和時間戳 token ID 不同。

## 判定依據

以含台語／華語交錯的真實錄音，分開測有無時間戳。記錄每輪連續接受的草稿 token 數、草稿成本與端到端延遲。對照同一個 Breeze 目標不做推測時的 token 序列和分段時間戳；接受率高但沒有實際加速，或批次驗證改變輸出，都不能視為通過。

來源：[Breeze Taigi 論文與資料說明](https://arxiv.org/abs/2603.19259)、[Whisper 與 Distil-Whisper 的推測式解碼參考](https://huggingface.co/blog/whisper-speculative-decoding)。
