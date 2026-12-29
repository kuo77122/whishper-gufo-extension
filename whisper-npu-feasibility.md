# Whisper large-v3-turbo 在 Gufo／AMD XDNA 2 的可行性

**大目標：讓 Gufo 原生的 Whisper Turbo 擴充在 Strix Halo 上端到端追平並力求超過同機 whisper.cpp Vulkan，同時保留不占用 iGPU 的轉錄路徑。** NPU 路徑優先沿用 Gufo 的核心、權重池和派送，並明確揭露 CPU、NPU 的模型分工。NPU＋GPU 與純 GPU 各自驗證後才決定是否納入。whisper.cpp、FastFlowLM、FlexML、ONNX Runtime 和 Python 都不是正式推論相依；NPU 路徑需要 Gufo、XRT、Linux `amdxdna`、韌體與匹配的 NPU 核心。

本評估以 Linux／Strix Halo 為目標，對照 Gufo v0.45.0、whisper.cpp、OpenAI／AMD 模型檔和本機 Cohere extension。Gufo v0.45.0 未內建 Whisper；本專案的 `whisper_turbo` provider 已支援 CLI／HTTP，NPU＋CPU 路徑已達第一階段的品質與速度門檻，還未追平 Vulkan。Gufo 內建 Qwen3-ASR 的 [`--npu`](https://github.com/gufo-org/gufo/blob/v0.45.0/docs/models/qwen3-asr.md#on-the-npu) 不適用於 Whisper 權重。

 如果只要求在 NPU 上提供 Whisper Turbo 的轉錄 API，不一定要由 Gufo 載入，可以先採用 [FastFlowLM 的獨立服務](https://fastflowlm.com/docs/models/whisper/)。它使用自己的 [Turbo NPU 套件](https://huggingface.co/FastFlowLM/Whisper-V3-Turbo-NPU2)，不是 Gufo extension。[官方基準](https://fastflowlm.com/docs/benchmarks/whisper_results/)明列編碼器與逐 token 解碼器都用 NPU（仍有 CPU 步驟），在 Strix Halo 上量得 606 ms／編碼視窗、20.0 ms／解碼 token，6.4 秒片段端到端 1.16 秒。這是同機比較的基準，不是 Gufo 版的預測。Lemonade 的[套件支援矩陣](https://lemonade-server.ai/docs/dev/backends-reference/#support-matrix)把 Linux XDNA2 列在 FastFlowLM、`whispercpp:npu` 列在 Windows；這是 Lemonade 的發行範圍，不等於上游 whisper.cpp 不支援 Linux。

whisper.cpp Vulkan 和 FastFlowLM 只用於同機速度對照，不屬於原生擴充的建置或執行相依。

## Gufo 原生架構

Gufo 的 [ASR probe](https://github.com/gufo-org/gufo/blob/v0.45.0/src/ext/runtime.cpp#L162-L169) 取第一個匹配，[模組載入器](https://github.com/gufo-org/gufo/blob/v0.45.0/src/ext/extension_host/extension_modules.cpp#L116-L138) 會拒絕同能力的重複 artifact key／model ID。擴充用獨立 provider ID，只認 Turbo 的設定及權重，不認其他 Whisper 變體。唯一需要對 Gufo 暴露的執行接點是 `AsrRunner`。

Cohere 已證明獨立 Gufo extension 可以把編碼器的權重矩陣交給 XDNA 2、CPU 做 attention 與其他算子，並以 CPU AVX-512 VNNI 跑 int8 逐 token 解碼。作者在 Linux／Ryzen AI Max+ PRO 395 上，對 270 筆平均 12.8 秒的韓文 FLEURS 錄音，量到 HTTP 延遲中位數 0.43 秒、CPU 時間中位數 0.49 秒；這是 [Cohere／Gufo v0.42.0 的實測](https://github.com/mminggmmingg/cohere-transcribe-gufo-extension#results)，不是 Whisper 預測值。

| 階段 | 可沿用 | Whisper 需要新實作 |
| --- | --- | --- |
| 載入與服務 | manifest、模型鎖定檔、[`AsrRunner`](https://github.com/gufo-org/gufo/blob/v0.45.0/src/ext/asr.hpp)、CLI／HTTP、取消、Gufo [JSON／safetensors 讀取](https://github.com/gufo-org/gufo/blob/v0.45.0/include/gufo/ext/safetensors.hpp) | 精確辨識 Turbo checkpoint；FP16 按矩陣轉成浮點數後打包，不能把 FP16 位元直接讀成 BF16，不複製整份模型 |
| 前處理 | Gufo [音訊解碼](https://github.com/gufo-org/gufo/blob/v0.45.0/include/gufo/ext/audio.hpp)及[重採樣](https://github.com/gufo-org/gufo/blob/v0.45.0/include/gufo/ext/experimental/audio_resample.hpp)；HTTP 已給 16 kHz mono PCM 就不重採樣 | 參考 [Qwen3-ASR 的 128-bin Whisper 式 log-mel](https://github.com/gufo-org/gufo/blob/v0.45.0/src/models/qwen3_asr/audio.cpp#L336-L404)，移植必要算式並保留授權，不連結 Qwen 模型內部介面。補零與切窗順序以 OpenAI 為準 |
| 編碼 | `BfpGemm` 常駐 QKV／輸出投影／FFN；既有 [Gufo 主機算子](https://github.com/gufo-org/gufo/blob/v0.45.0/src/platform/npu/host_ops.hpp)可用於 CPU 對照 | 兩層 Conv1d、位置編碼與 32 層資料流；交付路徑的 attention 在 NPU 上跑，AMD 預編譯核心是已量測的實驗對照 |
| 解碼 | 參考 Gufo 內建模型及 extensions 的 NPU 派送、權重常駐和 KV cache 做法；逐 token 真機測完才選核心 | 四層 decoder 的 self-attention、cross-attention、投影、FFN 和詞彙表投影在 NPU 上跑；CPU 負責 Whisper byte-level BPE、控制 token 和取樣。448 個文字位置包含提示 |
| 長音訊與時間戳 | Gufo 服務、段落結果欄位、取消與計時 | Whisper 的語言偵測、靜音判斷、跨視窗提示與 timestamp token 規則。首版只做原生段落時間戳，先不做需要 cross-attention 權重和 DTW 的字級對齊 |

維度與行為來自 [Turbo config](https://huggingface.co/openai/whisper-large-v3-turbo/raw/main/config.json)、OpenAI 的[音訊前處理](https://github.com/openai/whisper/blob/main/whisper/audio.py)、[模型結構](https://github.com/openai/whisper/blob/main/whisper/model.py)、[長音訊轉錄](https://github.com/openai/whisper/blob/main/whisper/transcribe.py)與[字級時間戳](https://github.com/openai/whisper/blob/main/whisper/timing.py)。Turbo 不當成語音翻譯模型使用，見 [OpenAI 的說明](https://github.com/openai/whisper#command-line-usage)。

 **最大的效能風險是固定 30 秒視窗，不是權重放不下。** 參考路徑補齊到 3,000 個 mel frames，兩層卷積輸出 1,500 列；Cohere 的編碼器是每 80 ms 一列，平均 12.8 秒約 160 列。Whisper 權重較小（[OpenAI 列 809M](https://github.com/openai/whisper#available-models-and-languages)，[FP16 檔約 1.62 GB](https://huggingface.co/openai/whisper-large-v3-turbo/tree/main)），但短音檔仍會走完整視窗。CPU 的全域 attention 隨序列長度平方成長；主機打包、取回結果、快取同步與 NPU 派送也會消耗時間。不要直接裁掉 padding 當成無損最佳化；那會改變參與 attention 的位置，須另跑品質測試。

原生路線先測整個 encoder block，不只測單一 GEMM。用 `M=1500`、`K/N=1280/3840`、`1280/1280`、`1280/5120`、`5120/1280` 覆蓋 QKV、輸出投影和兩個 FFN，分開計 NPU busy time、打包／同步、CPU attention。把 BFP16 誤差、GGML／CPU decoder 量化誤差分開驗證。Gufo v0.45.0 的 [`BfpGemm`](https://github.com/gufo-org/gufo/blob/v0.45.0/src/platform/npu/bfp_gemm.hpp) 適用多列矩陣，將列切成 512 或 128 的批次，輸出按 1,024 分組；初版用現有核心，不先做自製 NPU 核心。固定 [`experimental/npu.hpp`](https://github.com/gufo-org/gufo/blob/v0.45.0/include/gufo/ext/experimental/npu.hpp) 的已驗證 Gufo 版本，確認 XRT、NPU 核心資產和 memlock。若 CPU attention 佔主要時間，再評估資料留在 NPU 的融合核心；Gufo 的 [Qwen3-ASR 語音 encoder](https://github.com/gufo-org/gufo/blob/main/src/models/qwen3_asr/npu/audio_encoder.cpp) 是不同模型的參考，不是可直接替換的實作。

## 與 Radeon 8060S 的公開基準

| 平台與後端 | 音訊 | 轉錄時間 |
| --- | ---: | ---: |
| [Strix Halo XDNA 2／FastFlowLM](https://fastflowlm.com/docs/benchmarks/whisper_results/) | 6.4 秒 | 1.16 秒 |
| [Radeon 8060S／Mauna Vulkan](https://github.com/liberation-data/mauna/blob/main/bench/results.md#2026-12-09t2209z-whisper-large-v3-turbo-vulkan)，熱機 5 次 p50 | 3.0 秒英文、8.9 秒義大利文 | 分別為 0.768 秒、0.959 秒 |
| [Radeon 8060S／whisper.cpp Vulkan Q5_0](https://www.reddit.com/r/StrixHalo/comments/1t5dk9s/flm_on_strix_halo_linux_where_i_think_the_npu_fits/) | 約 11 秒 JFK | 0.511 秒（whisper.cpp 計時） |

三組皆為 Turbo，但不是同一段音訊、權重格式或計時方式。與 1.16 秒相比，這些 GPU 紀錄少約 0.20–0.65 秒，不能當成同一段 6.4 秒錄音的硬體差值。同一篇 JFK 測試約 2.50 秒的 NPU 數字來自舊版 FastFlowLM 0.9.40，以 HTTP 請求計時，也不能視為新版 NPU 慢 5 倍。

## 本機 Radeon 8060S 與 XDNA 2 同檔比較

Ryzen AI MAX+ 395，平台電源模式 `performance`。iGPU 使用 Lemonade 發行的 whisper.cpp v1.8.4、Vulkan RADV、Turbo Q5_0，設定 8 個 CPU 執行緒，日誌確認 `Vulkan0`；NPU 使用 FastFlowLM v1.0.16 獨立 ASR（`Whisper-V3-Turbo-NPU2`／`model.q4nx`，`--pmode performance`）。重新登入後，直接由 memlock `unlimited` 的 shell 啟動 NPU 服務。兩者各用同一批音檔、英文、`verbose_json`；每檔暖機一次，再量連續 20 次 loopback HTTP 完整回應，不含模型載入。JFK 為 [whisper.cpp 的 `jfk.wav`](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/samples/jfk.wav)，其他是同段本機合成英文語音的不同長度。

| 音檔 | Vulkan P50／P95 | FastFlowLM NPU P50／P95 | iGPU 速度倍率（NPU P50 ÷ iGPU P50） |
| --- | ---: | ---: | ---: |
| 3.0 秒 | 374／376 ms | 822／907 ms | 2.20× |
| 6.4 秒 | 400／404 ms | 1,358／1,388 ms | 3.40× |
| 11.0 秒 JFK | 407／410 ms | 1,202／1,210 ms | 2.95× |
| 30.0 秒 | 714／722 ms | 3,469／3,491 ms | 4.86× |
| 41.86 秒 | 826／831 ms | 5,219／5,246 ms | 6.32× |

兩邊各 100 次皆回傳非空轉錄，同檔在同一後端的 20 次文字一致；兩個後端的文字忽略空白後只有 6.4 秒測例出現末尾省略號差異。Vulkan 固定溫度 0、停用提高溫度重試；NPU 保留預設策略，日誌顯示這批沒有重解碼。兩者量化、視窗推進、token 數及推論實作不完全相同，倍率是**整個轉錄路徑**，不是硬體算力倍率。GPU 測試前後讀值 45°C／60°C，NPU 測試前後 GPU 讀值 46°C／46°C；未刻意共跑 LLM，不能推論共跑效能。

**JFK 是與舊公開測試最直接的對照。** 這次同檔熱機 HTTP 中位數是 0.407 秒對 1.202 秒，約 2.95×，不是舊文的約 4.9×；不能把所有差距都歸因於版本，因為舊文也混用了引擎計時與 HTTP。FastFlowLM 在 JFK 的編碼中位數約 576 ms（含約 205 ms 的 encoder attention），日誌記 31 個 decoder steps。30.0 與 41.86 秒測例都跑兩個編碼視窗及 115／152 個 decoder steps；即使加速編碼，也不能忽略長音檔的逐 token 成本。若只求單獨轉錄延遲，現成 iGPU 路徑先當優先選項；NPU 移植的價值須另以 iGPU 跑 LLM 時的共跑吞吐驗證。

## Gufo 原生：Whisper Turbo 編碼器第 0 層

使用同一段 11 秒 `jfk.wav`、OpenAI checkpoint `41f01f3` 的原始權重。以 NumPy 計算 log-mel、卷積、位置編碼及獨立 FP32 參考結果，再把 `1,500 × 1,280` 的輸入交給 Gufo v0.45.0 的 `BfpGemm` 和 CPU 算子。只算**已載入權重的第 0 層**：含 attention、FFN、正規化及殘差，不含音訊前端、其餘 31 層或文字解碼。

| Gufo CPU pool 執行緒 | 整層 P50 | 整層 P95 | CPU attention 平均 | 四個 NPU 投影忙碌時間 P50 |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 50.93 ms | 58.37 ms | 42.81 ms | 4.04 ms |
| 16 | 31.80 ms | 37.09 ms | 24.37 ms | 3.65 ms |
| 32 | 26.57 ms | 27.85 ms | 18.67 ms | 3.83 ms |

Strix Halo、`performance`，每組熱機後量 20 次。32 執行緒下，Gufo 日誌的四個投影合計平均打包 1.00 ms、NPU 3.86 ms、解包 1.91 ms；不是整層 wall time 減去 NPU busy time 的差額。三組的參考相對 L2 都是 1.40%，cosine 0.999902；這只驗證單層數值，不能代替整模型 CER/WER。CPU attention 在 32 執行緒組仍約占整層平均 70%，先優化 attention／資料佈局，再決定是否擴寫或搬移 decoder。不拿一層時間乘 32 當成完整 encoder 的實測。

重跑入口：`bench/prepare_encoder_fixture.py` 使用官方 safetensors、16 kHz PCM16 WAV 和 OpenAI `mel_filters.npz` 產生 fixture；`bench/CMakeLists.txt` 指定 `GUFO_SOURCE_DIR` 和 `GUFO_PORTABLE_DIR` 為同版 Gufo 來源及發行包，編譯 `encoder_block`；`bench/run_encoder_block.sh` 使用發行包既有的 XRT 環境。NumPy 僅用於離線參考，不與原生執行檔連結。

## Gufo 原生：20 heads 全域 attention

以 JFK 第 0 層投影後的同一組 Q/K/V，比較 Gufo CPU `host::Attention` 與 Gufo v0.45.0 `BfpGemm` 的非因果 attention。每 head 為 1,500 個 query、1,500 個 key、維度 64，沒有縮短音訊窗。NPU 路徑含 Q/K/V 打包、NPU `QKᵀ`、CPU BF16 softmax、NPU `PV`、寫回 FP32；兩邊都不把共用的 QKV 投影算進去。Strix Halo／`performance`、Gufo CPU pool 32 執行緒，每組暖機後交錯量 20 次 CPU 與 20 次 NPU 路徑。

| 每批 heads | CPU P50／P95 | NPU 路徑 P50／P95 | NPU 路徑 P50 減少 |
| ---: | ---: | ---: | ---: |
| 4 | 19.98／20.88 ms | 19.74／20.11 ms | 1.2% |
| 10 | 20.87／21.94 ms | 17.94／18.41 ms | 14.0% |
| 20 | 20.98／22.10 ms | 17.56／17.95 ms | 16.3% |

20 heads 同批時，平均打包／準備 2.17 ms、`QKᵀ` 7.26 ms、CPU softmax 1.82 ms、`PV` 6.36 ms；兩次 NPU 投影的 busy time 合計約 8.56 ms。其餘約一半是主機工作及往返，不能全歸因於傳輸。這個路徑以主機端 BF16 暫存 20 × 1,500 × 1,500 個 score，約 90 MB。各分組對 CPU attention 的相對 L2 皆為 0.529%、cosine 0.999986；另實測 7-head 分組的非整除尾批與拒絕 21-head 分組。

`bench/attention.cpp` 由同一個 CMake 專案的 `attention` 目標建置，沿用 `bench/run_encoder_block.sh` 啟動。結果支持把全域 attention 移到 NPU，但通用雙 GEMM 只省約 3.42 ms／層；若要大幅改善，下一個候選是讓 `QKᵀ → softmax → PV` 不必把整張 score 矩陣寫回主機的融合核心。這不是完整 encoder 或轉錄的速度。

## XDNA 2：Whisper 融合 attention

**同輸入下，融合核心把 attention 的熱機 P50 從 17.501 ms 降到 4.379 ms，約 4.0×。** 使用 FastFlowLM v1.0.16 隨附的 AMD `encoder_attn.xclbin`，由 Gufo v0.45.0 發行包的 XRT 直接執行，不啟動 FastFlowLM，也未透過 Gufo 的 NPU 派送介面。兩個執行檔各用同一份 JFK 第 0 層 FP32 Q/K/V、32 個 CPU 執行緒與 20 次熱機量測；各自與 CPU 參考交錯執行。維度是 20 heads × 64、1,500 個有效位置；融合核心補到 1,536 列並遮罩額外的 key。

| 路徑 | P50 | P95 | 對 CPU 的相對 L2 |
| --- | ---: | ---: | ---: |
| Gufo CPU（融合組內） | 21.122 ms | 22.017 ms | 參考 |
| Gufo 雙 GEMM＋CPU softmax | 17.501 ms | 18.028 ms | 0.508% |
| AMD 融合核心＋XRT | 4.379 ms | 4.904 ms | 0.340% |

融合組分段 P50：BF16 打包與同步到裝置 0.449 ms，派送與等待 3.767 ms，同步回主機與解包 0.164 ms。這條路徑不把約 90 MB 的 score 搬回主機。數值驗證只涵蓋這組 attention 輸出，不等於轉錄品質驗證。

`bench/prepare_encoder_fixture.py --save-qkv` 輸出共用的 `qkv.f32`。`bench/CMakeLists.txt` 的選用 `fused_attention` 目標需要 `AMD_FLM_SOURCE_DIR`、與可攜版配對的 `XRT_INCLUDE_DIR`（含生成的版本標頭）、`XRT_COREUTIL_LIBRARY` 和 UUID 開發標頭；組譯器只用來生成派送用 ELF，不連結 FastFlowLM 推論引擎。`fused_attention` 的 `--check` 不開啟 NPU，可先驗證輸入和 ELF。

這組只量 attention，不含 QKV／輸出投影、FFN 或解碼；不能把 4.0× 當成整體加速。

## XDNA 2：融合 attention 接進第 0 層

**融合 attention 把整層熱機 P50 從 27.36 ms 降到 16.54 ms（1.65×，少 39.5%）。** 同一個程序保留 Gufo `BfpGemm` 的 QKV、輸出投影和 FFN，交替量 CPU attention 與 AMD 融合 attention；兩條路徑共用權重、輸入和 32 執行緒 CPU pool。JFK 第 0 層、`performance`，三輪各量每路徑 30 次，表列各輪分位數的中位數，不含權重載入或裝置初始化。

| 路徑 | 整層 P50／P95 | Attention P50 | 對 FP32 整層輸出的相對 L2 |
| --- | ---: | ---: | ---: |
| Gufo 投影＋CPU attention | 27.362／28.413 ms | 19.608 ms | 1.397% |
| Gufo 投影＋AMD 融合 attention | 16.542／17.121 ms | 6.930 ms | 1.413% |

融合派送＋等待 P50 在整層內為 6.326 ms；用相同 QKV 和緩衝區連跑融合核心、不派送 GEMM 時為 3.700 ms。融合後的 Gufo 輸出投影也從 1.126 ms 增至 3.324 ms。這些是交替執行時觀察到的延遲差，不是驅動單獨量出的上下文切換時間。整層數值均通過參考誤差驗證；融合版 cosine 為 0.99990018。

重跑使用 `encoder_block_fused FIXTURE_DIR 30 1 XCLBIN`，透過原有 `bench/run_encoder_block.sh` 啟動；`1` 是 pool shares，在這台機器上使用 32 個執行緒。結果支持優先處理融合核心與投影的派送切換，再驗多層延遲；不能由第 0 層推定其餘 31 層或完整轉錄的加速。

## XDNA 2：連續四層（第 0–3 層）

**整段 P50 由 115.177 ms 降到 65.717 ms，約 1.75×。** 沿用 JFK、OpenAI `41f01f3` checkpoint、Gufo v0.45.0 與 AMD v1.0.16 融合核心。各層載入自己的權重，上一層的實際輸出直接餵下一層。同一程序交錯跑兩條路徑，Strix Halo／`performance`、32 個 CPU 執行緒，三輪各 30 次／路徑。下表是各輪分位數的中位數。

| 路徑 | 四層 P50 | 四層 P95 | 第 3 層輸出對 FP32 的相對 L2 |
| --- | ---: | ---: | ---: |
| Gufo 投影＋CPU attention | 115.177 ms | 194.571 ms | 1.845% |
| Gufo 投影＋AMD 融合 attention | 65.717 ms | 93.415 ms | 1.862% |

三輪配對 P50 加速分別為 **1.86×／1.75×／1.74×**。絕對延遲波動較大：CPU 組 P95 為 115.697–199.213 ms，融合組為 66.519–93.582 ms。測試期間主機另有使用者工作負載，可能影響尾延遲；未做受控對照，不能確認原因或把 P95 當穩定上限。兩條路徑四層都通過 FP32 檢查；融合組各層相對 L2 為 1.413%、1.570%、1.798%、1.862%。

- **派送差值四層都有。** 各層融合派送＋等待 P50 為 6.278–6.289 ms；同一程序拿最後一層 QKV 連跑融合、不派送 GEMM 時為 3.680 ms。每層輸出投影 P50 也從 1.185–1.207 ms 增至 3.280–3.304 ms。這是共存時的延遲差，不是純上下文切換時間。
- **搬運與記憶體。** 四層 BF16 打包＋送出 P50 為 1.810 ms，取回＋解包為 0.689 ms。準備時間 213.231 ms，不計入熱機；Gufo 權重池用 119.25 MiB（配置 128 MiB），整個測試程序峰值 RSS 中位數約 473 MiB，不等於 NPU 專用記憶體用量。

重跑：用 `bench/prepare_encoder_fixture.py --layers 4` 產生資料；由 `bench/run_encoder_block.sh` 啟動 `encoder_block_fused FIXTURE_DIR 30 1 XCLBIN 4`。記錄依專案第 0 層慣例從 0 編號。

## XDNA 2：連續八層（第 0–7 層）

**整段 P50 由 292.276 ms 降到 147.455 ms，約 1.98×。** 硬體、版本、JFK 輸入、CPU 執行緒數與四層相同，改用八組原始權重；前四層 FP32 參考與四層實驗逐位元一致。同一程序交錯量三輪，每輪每條路徑 30 次。表列各輪分位數的中位數。

| 路徑 | 八層 P50 | 八層 P95 | 第 7 層輸出對 FP32 的相對 L2 |
| --- | ---: | ---: | ---: |
| Gufo 投影＋CPU attention | 292.276 ms | 320.712 ms | 1.641% |
| Gufo 投影＋AMD 融合 attention | 147.455 ms | 156.313 ms | 1.655% |

三輪配對 P50 加速為 **2.07×／1.96×／1.68×**，CPU 組 P95 為 315.974–331.458 ms，融合組為 154.722–175.858 ms。測試沒有隔離背景工作，輪前後的主機一分鐘負載平均為 2.15–12.67，包含基準本身；不據此歸因，也不把四層與八層的絕對時間當受控擴展曲線。三輪共 48 個逐層數值檢查全通過，融合組最大相對 L2 為 1.877%（第 4 層），末層降到 1.655%。

- **派送差值八層都看得到。** 各層融合派送＋等待 P50 為 6.781–6.947 ms；最後一層的同一份 QKV 單獨連跑則為 3.999 ms。每層輸出投影也從 1.215–1.251 ms 增至 3.640–3.725 ms。這是交替執行時的額外延遲，不是單獨量出的上下文切換成本。
- **搬運與記憶體。** 八層 BF16 打包＋送出 P50 為 4.022 ms，取回＋解包為 1.558 ms。準備時間 233.154 ms，不計入熱機。Gufo 權重池用約 238.5 MiB（配置 256 MiB），程序峰值 RSS 中位數約 631 MiB。

重跑：將四層資料生成指令的 `--layers 4` 改成 `--layers 8` 並寫到新目錄，再用 `bench/run_encoder_block.sh` 啟動 `encoder_block_fused FIXTURE_DIR 30 1 XCLBIN 8`。原始輸出、投影日誌及負載摘要分別留在本機測試目錄的 `stack8-{1,2,3}.{stdout,stderr,meta}`。

## XDNA 2：共用 NPU 上下文探針

**現有 Gufo BfpGemm 與 AMD 融合 attention 的預編譯資產，不能直接靠 XRT 登記或追加設定來共用上下文。** 假設是：兩者都使用八欄、也都匯出 `MLIR_AIE`，也許能在不改核心的情況下共用。使用原始資產、Gufo v0.45.0 隨附的 XRT（`06c43a7`）和 AMD v1.0.16；探針只開啟上下文、登記設計並嘗試設定，不提交跨設計的 NPU 工作。

| 不變更原始資產的測法 | 真機結果 |
| --- | --- |
| 比較三個載入映像（PDI） | `bfpgemm`、`bfpgemm_s`、`encoder_attn` 各自有不同 PDI；同為八欄和 `MLIR_AIE` 不代表相容。 |
| 在 Gufo 上下文建立後，於同一裝置登記 attention xclbin | 兩個 Gufo GEMM 上下文仍回報各自原本的 xclbin UUID。登記第二個設計沒有改變現有上下文。 |
| 把 attention 的指令 ELF 交給兩個 Gufo 上下文的 `add_config` | 兩者皆回 `ELF is missing xrt configuration info`。它是控制指令，不是包含配置資訊的完整 ELF。 |
| 對照：把同一個指令 ELF 綁到 attention 自己的上下文 | 開啟核心成功。另重跑原有八層路徑、每組 2 次，兩組仍通過 FP32 參考驗證。 |

重跑：建置 `context_probe`，用 `bench/run_encoder_block.sh` 啟動 `context_probe ATTENTION_XCLBIN BFPGEMM_XCLBIN BFPGEMM_S_XCLBIN`。原始輸出留在本機測試目錄的 `context-probe.log`。

**淘汰只改宿主端綁定的做法。** 這不否定重新編譯後共用上下文；要證明那條路，先做一份相容的 AIE 配置，讓一個小型 GEMM 和 attention 片段在同一上下文交替派送，用同一份 GEMM 權重緩衝區並驗證輸出。通過後再跑原本的八層對照。不要把這次的設定拒絕解讀成已量到效能收益。

## 優化決策紀錄

| 實驗 | 想驗證的問題 | 結果如何改變決策 |
| --- | --- | --- |
| 同機跑 Vulkan 與 FastFlowLM | NPU 轉錄是否已比 iGPU 快？ | 沒有。保留 Vulkan 當端到端速度基準，不把 FastFlowLM 的差距直接歸因於硬體。 |
| Gufo 單層：NPU 投影＋CPU attention | 單層的主要瓶頸在哪？ | CPU attention 佔大頭，先優化編碼器，不先改 decoder。 |
| Gufo 雙 GEMM＋CPU softmax | 沿用現有核心能否快速解決瓶頸？ | 有收益，但分數矩陣的主機往返仍在。保留為低相依對照，不當首選。 |
| AMD 融合核心，獨立跑 | 不把分數矩陣搬回主機，收益有多大？ | 收益夠大，值得接進整層。AMD 核心是實驗對照，不等於決定採為正式相依。 |
| AMD 融合核心，接進單層 | 換核心及同步後，整層還能省多少？ | 整層仍明顯加速；下一步要確認交替派送的差值是否每層重複發生。 |
| 連跑第 0–3 層 | 加速能否保住？派送差值和數值誤差會不會累積？ | 三輪都加速且逐層通過數值檢查；每一層都觀察到交替派送的額外延遲，優先查派送。 |
| 連跑第 0–7 層 | 加速和派送差值是否維持到八層？ | 三輪都加速、八層皆有派送差值，數值誤差沒有持續上升。保留八層當下一輪優化基準。 |
| 原始資產的上下文探針 | 只改 XRT 綁定能否共用上下文？ | 不能直接共用；八層仍以原路徑為對照。 |
| 重新編譯的最小共同設計 | 單一上下文能否交替跑 GEMM 與 attention，且兩邊都正確？ | 建置通過，首筆真機 GEMM 正確，但 attention 未通過。先暫停，不列為第一階段交付門檻。 |

**下一輪效能比較**不改量化、遮罩、工作執行緒或權重格式，避免混入其他變因。只有收益高於多輪波動且保住 P95 與數值品質才留下。要比較四層、八層或 32 層的擴展性，另排隔離背景負載的量測，再做同檔 Vulkan 端到端比較。

每次實驗追加：假設、程式與權重版本、硬體設定、重跑入口、對照組、P50／P95、數值誤差和保留／淘汰理由。沒有變快的方案也記；未量到的整體速度不從單層外推。

## NPU 解碼：可沿用的設計

Gufo 的 [`Qwen3Decoder::Start`／`Wait`](https://github.com/gufo-org/gufo/blob/v0.45.0/src/families/qwen/npu/qwen3_decoder.cpp#L389-L475) 是逐 token 派送的參考：權重和 KV 狀態跨 token 常駐，輸入和結果以範圍同步，等待 NPU 時可在主機生成下一個位置的指令。不能直接把它當 Whisper decoder，因為 Whisper 另有對 encoder 輸出的 cross-attention，正規化、活化及位置編碼也不同。

[Cohere extension 的 `Decoder::Run`／`Step`](https://github.com/kuo77122/cohere-transcribe-gufo-extension/blob/main/src/model.cpp#L474-L565) 示範每窗先投影 cross-K/V，再由各步重用；沿用這個資料流，不沿用它的 CPU decoder 作交付路徑。Whisper 單 token 先量常駐權重的 Gufo `Q8Gemm` 基準，再換上獨立 NPU self-attention／cross-attention；兩者用相同逐元素參考值。若獨立派送太慢，才考慮像 Gufo 的 Qwen 設計一樣合併整步。詞彙表投影另計，不把它藏在 token 取樣時間內。

### 單 token：Gufo Q8Gemm 投影基準

`prepare_encoder_fixture.py --layers 32 --reference-only` 產生 JFK 的完整 FP32 encoder 輸出；`prepare_decoder_fixture.py CHECKPOINT ENCODER_F32 OUTDIR` 用英文轉錄提示 `[50258, 50259, 50360, 50364]` 產生第 0 層參考。最後一個 token 的測試從三筆已快取的 self-K/V 開始，cross-K/V 有 1,500 筆。用 `bench/run_encoder_block.sh` 啟動 `decoder_step FIXTURE_DIR 30`；`--check FIXTURE_DIR` 可離線驗證資料。Strix Halo、Gufo v0.45.0、權重常駐，暖機後量 30 次。

| 階段 | P50 | P95 |
| --- | ---: | ---: |
| Block 0（Gufo Q8Gemm 投影；CPU attention／正規化／GELU） | 1.328 ms | 1.421 ms |
| 詞彙表投影（51,866 logits，依第 0 層輸出） | 1.638 ms | 1.662 ms |
| Block 0＋詞彙表投影 | 2.970 ms | 3.065 ms |

相對 FP32 L2 誤差：block 0 輸出 0.258%、新增 K/V 0.075%、投影 logits 0.165%。Gufo 日誌確認有 NPU 派送；投影的 wall time 包含打包、同步及等待。這組保留為對照，不是 NPU decoder 交付，也不是四層 decoder 的逐 token 延遲。詞彙表投影與一整個 block 同量級，後續效能比較必須單列。

### 單 token：NPU attention 真機

同一份 block 0 fixture、兩條 Gufo 指令流（四筆 self K/V、1,500 筆 cross K/V），cross K/V 上傳一次。Q8Gemm 和 attention 仍是不同上下文。其餘 LayerNorm、GELU、殘差和 KV 寫入在 CPU；量測不是完整模型。暖機後各量 30 次。

| Attention 路徑 | Self P50 | Cross P50 | Block 0＋詞彙表投影 P50／P95 |
| --- | ---: | ---: | ---: |
| CPU，供對照 | 0.011 ms | 0.079 ms | 2.970／3.065 ms |
| AIE 純量 FP32 | 0.976 ms | 76.069 ms | 87.817／88.765 ms |
| AIE 向量乘加 FP32 | 0.610 ms | 9.901 ms | 18.262／18.577 ms |

向量版的 self／cross-attention 相對誤差分別為 `1.29e-7`／`1.32e-6`（同一組 Q/K/V 的 Gufo CPU 參考），block 輸出相對 FP32 誤差為 0.258%，新增 K/V 為 0.075%，詞彙表投影為 0.165%。純量版有數值參考價值，不採為交付路徑。向量版將 cross-attention 降約 7.7 倍，但仍有 9.899 ms 在派送與等待，並未達端到端速度目標。下一個效能實驗才考慮原生 BF16 MAC、常駐快取與合併派送；不以 CPU attention 較快為由改交付目標。

重跑：用 Gufo 固定的 MLIR-AIE 1.4.5、Peano `81af12b7`，執行 `sh bench/build_joint_design.sh IRON_VENV XCLBINUTIL OUTPUT_DIR decoder_attention_vector`。由 `bench/run_encoder_block.sh` 啟動 `decoder_step FIXTURE_DIR 30 OUTPUT_DIR`。純量與向量冷建置分別約 1.47 秒、3.02 秒（不含工具鏈安裝）。

另試過把 softmax 的指數近似也換成向量多項式。建置通過，但首筆真機 self-attention 出現非有限值，未進入效能量測；已撤除這個變體，保留向量乘加搭配純量指數的版本。尚未定位非有限值的根因。

### 四層 decoder：同一個 token，含完整詞彙表投影

`prepare_decoder_fixture.py ... --layers 4` 產生四層 FP32 因果前綴和各層 cross-K/V。`decoder_step FIXTURE_DIR 20 OUTPUT_DIR 4 4` 跑四層 NPU 投影與向量 attention，四份 cross-K/V 跨迭代常駐；以 `-` 取代 `OUTPUT_DIR` 是 CPU attention 對照。Encoder 輸出及前綴的 K/V 由獨立 FP32 參考預算，只重複量同一 token，尚未實作連續生成。

| 路徑 | 四層＋詞彙表 P50／P95 | 對 FP32 的 logits 相對 L2 |
| --- | ---: | ---: |
| Gufo Q8Gemm＋CPU attention | 7.370／7.578 ms | 0.317% |
| Gufo Q8Gemm＋向量 NPU attention | 68.237／69.680 ms | 0.315% |

NPU 四層輸出、各層新增 K/V 和 logits 都通過檢查。四層 cross-attention 合計 P50 39.626 ms；其餘延遲包含兩種 NPU 核心的交替派送及 CPU 算子。共用 attention 設計另編出 28 條 self 指令流加一條 cross 指令流，真機驗證 1、16、17、448 個 self keys；17 keys 為四層測例。首段、跨 DMA chunk 和最大位置均通過，不能由固定 token 測例推定連續生成品質。

加上 `--sequence` 後，從空的 self-K/V 開始依序餵固定 token，四層各持有一個 NPU cache buffer，每步只同步新增的 K/V。4 和 17 token 的末步 logits 相對 FP32 誤差分別為 0.272% 和 1.656%，通過逐層與詞彙表驗證；17 token 的 34 個熱機步 P50／P95 為 67.643／68.818 ms，四層 self 快取打包與同步合計 P50 0.033 ms。這證明真機能跨 token 重用快取並跨過第 16 個位置的指令流邊界，尚未驗證逐步取樣或完整轉錄。

### 32 層 encoder 數值預檢

沿用原始 JFK 輸入和 Gufo 投影。兩條路徑都跑完數值預檢，但未達既有 6% 相對 L2 門檻，因此跳過效能計時。

| 路徑 | 第 19 層相對 L2 | 第 20 層相對 L2 | 第 31 層相對 L2 | 最終 LayerNorm 後相對 L2 |
| --- | ---: | ---: | ---: | ---: |
| CPU attention | 1.05% | 9.68% | 11.92% | 24.91% |
| 融合 attention | 1.10% | 19.78% | 20.35% | 23.80% |

只跑第 20 層、改餵第 19 層的 FP32 輸出時，CPU／融合 attention 分別為 0.817%／1.284%，皆通過。誤差會在逐層傳遞時被放大，不能把失敗歸因於第 20 層的融合 attention。Decoder 的首輪基準採獨立的 32 層 FP32 encoder 輸出，不混入這組誤差。

對照實驗只把同一套 encoder 投影從 BFP 換成 Gufo Q8，其他設定不變。CPU attention 路徑的最終正規化輸出相對誤差從 24.91% 降到 **3.01%**，通過數值門檻；融合 attention 路徑從 23.80% 降到 **9.10%**，仍未通過。這證明投影精度有影響，但只改投影不夠。用 `WHISPER_BENCH_ENCODER_PROJECTION=q8` 重跑可重現此對照。Q8 在孤立第 20 層的單次熱機延遲約 187 ms（含 CPU attention），保留為精度診斷工具，不採作全層加速方案。

### 接上原始音訊、模型權重、CLI 和 HTTP

用固定版 `openai/whisper-large-v3-turbo` 的原始 FP16 safetensors，透過 Gufo 讀取，啟動時只打包 NPU 使用的權重。正式路徑的兩層卷積、32 層 encoder 投影／FFN 和四層 decoder cross-K/V 投影用 Gufo BfpGemm；四層 decoder 的逐 token 投影／FFN 及詞彙表用 Gufo Q8Gemm。Encoder attention 用 AMD 融合設計（XRT），decoder attention 用本專案的 AIE 設計（Gufo NPU API）。CPU 仍負責音訊解碼、重採樣、log-mel、im2col、LayerNorm、偏置、殘差、GELU、快取排版和選詞；**不是投影或 attention 的 CPU fallback**。推論不啟動 FastFlowLM；目前 encoder 仍需另外提供 AMD xclbin 及對應的 ELF。

| 測例 | 重點 | 結果 |
| --- | --- | --- |
| 32 層 encoder，從 JFK 原始音訊進入 | 32 次融合 attention；輸出全部有限 | 最終相對 FP32 L2 **23.31%**；仍未過 6% 內部預檢 |
| 四層 decoder，FP32 encoder 輸入重新投影 cross K/V | 兩次新窗各從空 self cache 走四個提示 token | 兩次 logits 相同；相對 FP32 L2 **0.558%** |
| JFK，模型自行生成 | 從音訊到 EOS，26 個文字 token | 完整 JFK 句子；單次 2.595 s，不含載入，encoder＋mel 0.537 s、decoder 2.058 s（含 cross K/V 0.017 s） |
| Gufo CLI／HTTP，向量 4-worker | Gufo v0.45.0；同一個 11 秒 JFK | 正確完整句子；CLI 2.712 s（不含載入 1.945 s），HTTP 2.703 s（單次，不是 P50／P95） |

CLI JSON 和 HTTP `verbose_json` 都回報 `NPU Strix Halo`，encoder／decoder 均 `execution_verified=true` 且 `cpu_fallback=false`。一次 JFK 正確不代表 FLEURS WER／CER 過關。預設仍是 30 秒切窗的純文字；`--whisper-timestamps` 啟用模型原生段落時間戳，並在長音訊重讀未確認的窗尾，避免固定切點吃掉字。

用 `GUFO_EXTENSION_DIRS` 指定專案位置、`GUFO_EXTENSIONS=whisper_turbo` 建置 Gufo，並讓 `--whisper-npu-designs` 指向設計目錄。該目錄包含 decoder 指令流和 xclbin、AMD 的 `encoder_attn.xclbin`，以及 `fused_attention --export-elf encoder_attn.xclbin encoder_attn.elf` 匯出的 ELF。CLI 使用 `gufo transcribe --model MODEL_DIR --whisper-npu-designs DESIGNS --language en --format json jfk.wav`。HTTP 用相同兩個模型選項啟動 `gufo serve asr`，再將 WAV POST 到 `/v1/audio/transcriptions`。

### Decoder attention：增加平行欄位

同一輪對照 4-worker（每欄 5 個 head）和 5-worker（每欄 4 個 head）。兩個設計都在真機跑四層、17 token、34 個暖機後量測步，末步相對 FP32 logits L2 同為 **1.656%**。

| 欄位 | 四層 cross-attention P50／P95 | 每 token P50／P95 |
| --- | ---: | ---: |
| 4 | 40.194／45.297 ms | 72.623／78.023 ms |
| 5 | 35.065／36.830 ms | 67.252／69.489 ms |

使用 `decoder_attention_vector5` 參數建置 5-worker 變體。資料格式不變、可替換原本的指令流與 xclbin；只測得單輪固定 token 的改善，未以此宣稱端到端提速。

後續同輪 4／5／8 欄的 cross-attention P50 分別為 **39.556／32.214／25.380 ms**，每 token P50 為 **67.311／60.106／55.476 ms**，末步 L2 同為 1.656%。8 欄各處理 2 或 3 個 head，使用 `decoder_attention_vector8` 建置。

### Decoder attention：分拆 BF16，保留 FP32 softmax

`decoder_attention_bf16x2` 把每個 K/V 值先分成 BF16 高位與 BF16 殘差，再讓 AIE 以三次原生 BF16 乘加逼近 FP32 乘積；不增加 DMA 位元組數，softmax 和累加仍用 FP32。用預設 AIE stack 時首筆 self-attention 出現非有限值；只提高 tile stack 至 4 KiB 就通過數值檢查。這個結果不回溯證明先前的向量指數實驗或最小共同設計也出於同一原因。

| 8 欄，四層、17 個依序輸入的 token | 四層 cross-attention P50／P95 | 每 token P50／P95 | 末步 logits 相對 L2 |
| --- | ---: | ---: | ---: |
| FP32 乘加 | 25.783／26.637 ms | 55.012／56.300 ms | 1.656% |
| BF16 高位＋殘差 | 22.472／23.907 ms | 51.322／53.506 ms | 1.660% |

BF16 路徑通過 1、16、17 和 448 個 self keys 的真機檢查。JFK 短檔 HTTP 暖機一次後各量 5 次，FP32 8 欄 P50／P95 為 2.182／2.184 秒，BF16 分拆 8 欄為 **2.091／2.094 秒**。不同輪的同機舊基準：FastFlowLM 1.202／1.210 秒、Vulkan 0.407／0.410 秒；目前 JFK 中位數仍分別慢約 **1.74×／5.14×**，沒有通過速度門檻。四層的 cross-attention 和兩種 attention 後緊接的單列輸出投影，再次是最大的成本；後者合計約 20.3 ms／token。這是交替執行時看到的延遲，還不能全部算成切換成本。

用同一套 Q8 權重、同一個位置，僅改 attention 執行裝置，再量 12 次。四層 self／cross 的輸出投影 P50 各從 **0.583／0.610 ms**（CPU attention 對照）增到 **11.463／11.479 ms**（NPU attention）；中間的 cross-Q 投影只從 0.576 增到 0.670 ms。開啟 `GUFO_NPU_PROFILE=1`，Q8 投影等待超過 1 ms 的次數從 14/325 增到 118/325。這把延遲縮小到兩套 NPU 工作交替後的等待，不能再用「Q8 矩陣本身太大」解釋；仍未量到驅動內部各階段獨立時間。

### 拆成兩個四欄分區，仍有交替派送延遲

原先只有四個 attention worker 的 xclbin 仍宣告八欄分區。另用同版 MLIR-AIE 把 attention 改成 `AIEDevice.npu2_4col`，把 Gufo Q8Gemm 設計限制為 `from_name("npu2", n_cols=4)`；Q8 主機端改為 8 條 shim 資料流，輸出步幅及解包迴圈改為四欄。以 `xclbinutil --dump-section AIE_PARTITION:JSON:...` 確認兩個 xclbin 都宣告四欄；另把可用起始欄各限制為 0（Q8Gemm）和 4（attention）重測。相同四層／第 17 個位置，各暖機後量 12 次。

| 四欄 Q8Gemm 路徑 | 四層 self-out／cross-out P50 | 逐 token P50／P95 | logits 相對 L2 |
| --- | ---: | ---: | ---: |
| CPU attention 對照 | 0.520／0.581 ms | 7.163／7.563 ms | 1.457% |
| 兩套四欄 NPU 設計 | 5.495／5.541 ms | 58.847／60.336 ms | 1.452% |
| 起始欄各限制為 0／4 | 5.507／5.525 ms | 58.955／60.329 ms | 1.452% |

以上是修正重跑入口後的結果。原本 `bench/run_encoder_block.sh` 呼叫 Gufo 可攜版啟動腳本時，腳本會蓋掉 `GUFO_NPU_DESIGNS`，使四欄的宿主打包路徑實際載入發行版八欄 Q8 資產；先前約 72 ms／token 的數據作廢。重新驗證兩個資產和路徑後，四欄各自分區有減少等待，但仍落後既有八欄 BF16 分拆的 51.3 ms／token。額外限制起始欄沒有改善；沒有量到驅動真正配置的實體欄位。四欄變體不納入擴充，原始重跑輸出在本機 `partition-probe/right-{isolated,split,pinned}.out`。

### Decoder 專用設計共用一個 NPU 上下文

把已能各自正確運作的四欄 Gufo Q8Gemm 和四欄 decoder attention 合併為一個八欄硬體映像。Q8 編譯好的 shim／記憶體 tile 配置固定在第 0–3 欄，attention 放在第 4–7 欄，兩套派送指令可在同一個 Gufo `Program` 執行。這是 **decoder 專用**實驗，不是先前未通過數值驗證的 8×8 最小共同設計。

真機跑四層、17 個連續的指定 token，保留 FP32 gates；另驗 self 快取在 1、16 和 448 keys 的邊界。17-token 暖機後 34 個樣本：末步 logits 相對 FP32 L2 **1.657%**，cross-attention P50 38.410 ms，兩次 Q8 輸出投影合計 P50 約 1.177 ms，每 token P50／P95 **45.659／46.316 ms**。共用上下文消除了輸出投影中大部分等待，但只留四欄給 attention，該算子仍比單獨八欄 BF16 慢。此輪基準與 FLEURS 品質評估共跑，不拿來當隔離負載的端到端成績。

重跑這輪 AIE 圖：用 `decoder_attention_partition4` 建出四欄 attention；用同版 Gufo Q8Gemm 設定 `COLS=4`、`n_cols=COLS` 建出 `aie.mlir` 和 `input_with_addresses.mlir`。執行 `bench/merge_decoder_design.py Q8_AIE_MLIR Q8_PLACED_MLIR ATTENTION_MLIR`，再用 `aiecc --get-xclbin --get-npu-cpp --npu-cpp-emit-dispatch-shim` 產生共同映像和派送程式。這輪的四欄 Q8 打包與共用 `Program` 只在本機 `partition-probe/shared` 探針執行。

### 共用上下文：四欄 attention 每欄改跑兩個 worker

每欄兩個 worker 若分開接 Q 與 K/V，shim 需要至少三條 MM2S 通道，超過編譯器回報的兩條上限。改讓每個 head 把 Q 與有效 key 數放在 K/V 緩衝區的第一個 DMA 區塊；每個 worker 只用一條輸入通道，Q 每步同步，K/V 不重傳。用 `decoder_attention_header` 建置這個 4 欄 × 2 worker 圖。

同一個共用上下文探針用新圖跑四層、17 token、暖機後 34 筆：cross-attention P50 從 **38.410 降到 23.189 ms**，每 token P50／P95 從 **45.659／46.316 降到 29.827／30.346 ms**；末步相對 FP32 logits L2 仍為 **1.657%**。用存放在相同位置、可獨立執行的新圖檢查 1、16、17、448 keys，並由 Gufo CLI 確認 JFK 及兩段 NPU 執行證據。**29.827 ms 是共用上下文探針，不是 provider 的速度**；那輪 provider 驗證仍分開開啟 Q8Gemm 與 attention。

### 共用上下文接入 Gufo CLI／HTTP

套用 `bench/patches/gufo-v0.45.0-shared-q8.patch` 於 Gufo v0.45.0，讓既有 Q8Gemm 能載入四欄投影設計並借出同一個 `Program`。`sh bench/build_shared_decoder.sh GUFO_SOURCE IRON_VENV XCLBINUTIL DESIGNS` 產出合併 xclbin、Gufo Q8 派送函式庫和 29 條 attention 指令流；encoder 仍用原本的兩個 attention 資產。把這個目錄傳給 Gufo 的 `--whisper-npu-designs`。CLI／HTTP 的 decoder 執行證據會回報 `gufo-q8gemm+aie-attention-shared`。未套用 Gufo 補丁仍可跑獨立設計；指定共用資產會明確報錯，不會偷偷改走另一條路徑。

同輪 JFK HTTP 各暖機一次、測 5 次：獨立八欄 BF16 P50／P95 為 2.728／2.764 秒，共用上下文為 **1.462／1.802 秒**，P50 改善 **1.87×**。兩者逐字輸出相同。這輪 CPU 同時跑 OpenAI 參考評估，不能取代無其他負載的同輪三後端比較；共用版仍未追上先前同機 JFK 的 FastFlowLM 1.202 秒及 Vulkan 0.407 秒。

重建後，約 3、6.4、11、30、41.86 秒五檔各做一次 HTTP 冒煙測試，均有兩段 NPU 執行證據；牆鐘依序 0.970、1.317、1.471、3.236、4.910 秒。這些只是單次值，沒有拿長檔個別較快值宣稱通過速度門檻。

### 混合路徑：CPU decoder attention，NPU encoder 與投影

`--whisper-cpu-attention` 讓 Gufo 的 CPU attention 處理 decoder 的自注意力和交叉注意力。Encoder、decoder 的 Q8 矩陣投影、FFN 和詞彙表仍在 NPU；Decoder 的 K/V 由 CPU 保留，不再在 attention 與 Q8 投影之間切換 NPU 上下文。CLI 和 HTTP 都回報 `gufo-q8gemm+cpu-attention`、`device_type=npu+cpu`。省略此選項仍使用原本的 NPU decoder。

| 同機音檔 | 混合路徑 P50／P95 | 先前 FastFlowLM P50／P95 | 先前 Vulkan P50／P95 |
| --- | ---: | ---: | ---: |
| 3.0 秒 | 658／662 ms | 822／907 ms | 374／376 ms |
| 6.4 秒 | 746／751 ms | 1,358／1,388 ms | 400／404 ms |
| 11 秒 JFK | 783／806 ms | 1,202／1,210 ms | 407／410 ms |
| 30 秒 | 1,230／1,240 ms | 3,469／3,491 ms | 714／722 ms |
| 41.86 秒 | 2,074／2,082 ms | 5,219／5,246 ms | 826／831 ms |

混合路徑每檔暖機一次、量 5 次 HTTP 牆鐘；另兩組是同機不同輪的既有數據。五檔 P50 都低於先前的 FastFlowLM，快 **1.25–2.82×**，但完整品質仍要驗，且這不是同一輪三後端比較。相較先前 Vulkan，P50 還慢 **1.72–2.51×**。JFK 的文字與原本 NPU 路徑相同；CLI 的 37 秒跨窗測例保住第二句開頭和兩個原生段落。固定的三筆台灣華語有兩筆只有繁簡差異，第三筆仍誤認，整個 decoder 搬到 CPU 目前沒有實測。

重跑時在 `gufo transcribe` 或 `gufo serve asr` 加 `--whisper-cpu-attention`。`--whisper-npu-designs` 仍要提供 encoder 的 xclbin 與 ELF，可不放 decoder 專用 xclbin 或指令流；實際驗證過這個目錄配置。Gufo 本身的 BfpGemm 和 Q8Gemm 資產仍需安裝。

### 將逐 token decoder 全放在 CPU

`--whisper-cpu-decoder` 使用 AVX-512 VNNI 跑每個 token 的 Q8 投影、FFN 和詞彙表，attention／KV cache 也在 CPU；每個音訊窗的 encoder 和 cross K/V 預計算仍是 NPU BfpGemm。CLI／HTTP 回報 `gufo-bfpgemm-prefill+cpu-vnni-decode`，不需要 decoder 專用 NPU xclbin 或 Gufo 共用上下文補丁。

| 同機音檔 | CPU 逐 token decoder P50／P95 | CPU attention＋NPU 投影 P50／P95 |
| --- | ---: | ---: |
| 3.0 秒 | 599／602 ms | 658／662 ms |
| 6.4 秒 | 643／645 ms | 746／751 ms |
| 11 秒 JFK | 653／660 ms | 783／806 ms |
| 30 秒 | 851／859 ms | 1,230／1,240 ms |
| 41.86 秒 | 1,537／1,639 ms | 2,074／2,082 ms |

每檔暖機一次、量 5 次 HTTP；CPU 逐 token 路徑與 CPU attention 路徑分不同輪。五檔 P50 都降低 **9–31%**；JFK 的單次 CLI decoder 計時從 241 降到 118 ms。五檔中四檔逐字一致，6.4 秒末尾多辨識出一個不完整的音節。37 秒跨窗測例通過；新量化執行路徑仍需要完整 FLEURS，不能沿用 CPU attention 路徑的品質驗收。JFK 仍慢於先前 Vulkan 的 407 ms。

### 淘汰縮短 encoder 補零視窗的直接做法

初步把短檔的 log-mel 補到下一個 128-frame 級距再加 128 frames，縮短 encoder 和 decoder cross K/V；短視窗改用 Gufo CPU encoder attention，保留 NPU 矩陣投影。JFK 以 640 個 encoder rows 仍轉錄出原句；6.4 秒測例縮到 384 rows 後反覆輸出同一個未完成的短語，未縮窗對照沒有重複。30 秒完整窗仍走 1,500 rows；41.86 秒的共跑試驗逾時，未取得可比較的結果。

因為有可重現的文字退步，這個變體沒有併入 CLI／HTTP。重建原路徑後，6.4 秒的輸出與改動前逐字一致，並確認回到 1,500 rows。當時和完整品質評估共跑，未採這輪延遲。實驗差異和原始結果保存在本機 `compact-window/experiment.patch` 與 `compact-window/clip6.4.json`。

### 不縮窗：只跳過卷積中重複的補零結果

保留全部 1,500 個 encoder rows 和所有 attention keys，只在最後一段 log-mel 已全為零時，算出兩層卷積各自第一個恆定輸出，複製到其餘補零位置。以 `0、254、255、256、1100、2999、3000` 個有效 frames 分別與原路徑比較，32 層 encoder 最終輸出全部逐值相同。

兩層卷積的交錯微基準只省 **0.6–1.1 ms P50**，不足以為這個改動保留另一套卷積資料路徑；已撤回，重新建置後 JFK 仍正確。測試與完整品質評估共跑，未當作端到端延遲。原始數值及暫存差異保存在本機 `exact-conv/{results.log,conv.results,experiment.patch}`。

### 純文字長音檔也用 timestamp token 找接窗位置

41.86 秒測例原本用固定 30 秒切點，純文字輸出漏了第二窗開頭的「At the end of the week, the groups」。即使不要求對外輸出時間戳，超過 30 秒也改用模型的 timestamp token 推進視窗。只有 `--whisper-timestamps` 才會在結果中列出原生段落。

用 CPU 逐 token decoder 驗證：41.86 秒純文字模式找回跨窗開頭，文字與時間戳模式逐字一致，且不輸出段落；時間戳模式有跨過 30 秒的原生段落。37 秒 JFK 雙句都完整，11 秒 JFK 仍為原本的 26 個文字 token。先前 41.86 秒速度表使用固定切點，有漏字，**不當作新版的速度驗收數字**。

### 品質冒煙測試與接窗

- [FLEURS 固定版 `70bb2e8`](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd)：沿用 Cohere 的選檔方式，每個句子 ID 取 `test.tsv` 第一筆。去重後英文 350 筆、華語 349 筆。`bench/fleurs.py run` 收集 HTTP 結果（可強制檢查真機 provenance），`reference` 用 `openai-whisper==20250625` 跑 Turbo FP32，兩邊都是固定語言、greedy、純文字。`compare` 對資料集參考答案評分，只對齊相同錄音、完整分割才判定是否比參考高超過 0.5 個百分點。
- 5 欄 FP32、8 欄 BF16 分拆和 OpenAI 各跑兩筆作冒煙測試：英文 WER 同為 12.12%（包含「100%」與英文原文寫法差異）；華語 CER 同為 0%。這不是完整分割分數，不判定通過。
- 兩條混合路徑均通過完整 FLEURS 門檻。英文 350 筆：CPU attention＋NPU 投影 WER **6.691%**，CPU 逐 token decoder **6.704%**，OpenAI FP32 **6.794%**。華語 349 筆：CER 依序 **7.883%／7.923%／7.915%**；以 OpenCC `t2s` 統一繁簡後為 **7.763%／7.803%／7.795%**。華語唯一超過 30 秒的錄音（句子 ID `1795`）用新版接窗分別重跑並重算，兩條路徑的分數均不變。
- 完整 NPU 評估首輪遇到 HTTP 500，未產出可評分的完整結果。`--resume` 現可從逐筆保存的檢查點續跑；已驗證保留既有錄音且拒絕不同 backend 設定。
- [數位產業署 Taiwan-Tongues-ASR-CE 台灣華語樣本](https://huggingface.co/datasets/adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-zhtw-sample/tree/ae716234c7188e2b87431b7c1a8a18036819b334) 固定 `test-000000000` 至 `test-000000002`。兩條混合路徑和 OpenAI 都辨識出前兩筆（繁簡差異）；第三筆「納入經常性的辦理事項」都誤認，CPU 逐 token 路徑與 OpenAI 的誤認逐字相同。保留這三筆，不把參考模型也出錯等同逐字正確。
- 跨窗檔長 37 秒：在 0 和 26 秒插入兩次 11 秒 JFK，第二句橫跨 30 秒。固定切點漏掉第二句開頭；重讀未確認的窗尾後，兩句都完整、不重複，原生段落為 0–10.38、25–36.38 秒（第二段早於已知音訊起點約 1 秒，不等於字級對齊）。8 欄 FP32 及 BF16 分拆路徑均通過 CLI 端到端回歸。

## 階段目標與驗收

| 階段 | 目標 | 驗收 |
| --- | --- | --- |
| 1A：NPU decode 可行性 | 先讀 Gufo 內建模型與 extensions 的 decode 實作；用真實 Turbo 權重和輸入跑單 token | 驗一個 decoder block 的 self-attention、cross-attention、FFN 和 KV cache 更新，另量詞彙表投影；對照 FP32，拆計派送、同步與運算，記下可沿用的 Gufo 路徑和需要專用核心的算子 |
| 1B：NPU 優先，可用混合路徑 | 將 32 層 encoder 與 4 層 decoder 接進 Gufo，能用 CLI 和 HTTP 完整轉錄 | 允許 CPU 執行 attention 或整個 decoder；量測和執行證據必須說明 CPU／NPU 分工，不允許未揭露的 CPU fallback。通過下列品質門檻，端到端 P50 先優於同機 FastFlowLM NPU |
| 2：追平 whisper.cpp Vulkan | 用階段 1 的整體量測找最大成本，逐項優化 | 品質持平；固定音檔組的每個長度級距，熱機 P50／P95 均不高於同機 Vulkan 對照 |
| 3：超越 whisper.cpp Vulkan | 在不犧牲品質、可明確確認 CPU／NPU 分工下取得可重現的領先 | 固定音檔組的端到端 P50 優勢大於輪間波動，且各長度級距 P95 不退步；另報 CPU 時間、記憶體、冷啟動與 iGPU 共跑結果，不用共跑結果代替單跑勝負 |

**品質門檻。** 固定 [FLEURS](https://huggingface.co/datasets/google/fleurs) 版本、測試切分和去重規則，參考 [Cohere 的測試腳本](https://github.com/kuo77122/cohere-transcribe-gufo-extension/blob/main/tests/fleurs.py)。英文 `en_us` 以 WER 為主，華語 `cmn_hans_cn` 以 CER 為主，另報繁簡統一後的 CER；兩個語言的主指標各自不得比 OpenAI Whisper Turbo 參考版高超過 0.5 個百分點。兩個後端都以資料集標註為答案，使用相同音檔與評分規則，不把語言平均掉。另用固定台灣華語錄音和跨 30 秒音檔檢查接窗、漏字及段落時間戳。

**速度門檻。** 同一台 Strix Halo、同一批約 3、6–10、30 秒及跨 30 秒音檔，暖機後用 HTTP 從送出到完整回應量測，分開記 P50／P95。固定語言、時間戳與解碼條件；不能對齊的量化、token 數及解碼選項須揭露。跨後端速度比較以相近轉錄品質為前提。此前 JFK 的 Vulkan 407 ms 與 FastFlowLM 1,202 ms 是已測對照，不是所有音檔的通用門檻。

### 多後端發行條件

| 路徑 | 先驗證什麼 | 納入發行的條件 |
| --- | --- | --- |
| NPU＋CPU | NPU 編碼、CPU 逐 token 解碼，讓 iGPU 跑 LLM。對照 iGPU 同時跑 LLM 和 Vulkan 轉錄 | 保留單跑數據；共跑時同時報轉錄 P50／P95、LLM 首 token 延遲和生成 tokens/s，不用其中一個數字掩蓋另一個的退步 |
| NPU＋GPU | 在 encoder／decoder 交界交接一次；分開計 iGPU、NPU 與張量交接時間 | 等品質相近且有可重現的整體收益，再加為可選後端。不在每層切換裝置 |
| 純 GPU | 同機、同檔對照 whisper.cpp Vulkan | 只有超過 Vulkan，且不犧牲品質與尾端延遲，才納入；Vulkan 不成為 NPU＋CPU 的必要相依 |

**共跑假設。** NPU＋CPU 不使用 iGPU 的運算核心，但仍會和 LLM 共用記憶體頻寬與功耗。固定同一個 LLM、量化、提示詞、輸出長度與併發；比較 LLM 獨跑，再讓它分別與 Vulkan 轉錄、NPU＋CPU 轉錄共跑。每組固定暖機後量 20 次，交替組別順序，另分開記 LLM prompt prefill 與穩定逐 token 生成。單跑、共跑和品質是三項不同驗收。

**重跑共載測試。** llama.cpp `b13753` 用 `--device Vulkan0 -ngl all -c 4096 --parallel 1 --no-cache-prompt` 啟動 [Qwen3-4B Q4_K_M](https://huggingface.co/Qwen/Qwen3-4B-GGUF/tree/bc640142c66e1fdd12af0bd68f40445458f3869b)；Gufo 使用 `--whisper-cpu-decoder`；whisper.cpp v1.8.4 用 Turbo Q5_0、`-t 8 -nf -nt`。用 Vulkan 裝置列表和執行中的 DRM `fdinfo` 確認兩個 Vulkan 程序都用同一個 `amdgpu` 裝置，Gufo 使用 `amdxdna`，再執行：

```sh
python3 bench/llm_contention.py \
  --llm http://127.0.0.1:18758/completion \
  --npu http://127.0.0.1:18759/v1/audio/transcriptions \
  --vulkan http://127.0.0.1:18760/inference \
  --out contention.jsonl "$ASSETS/jfk11.wav" "$ASSETS/clip30.wav"
```

每個條件首筆暖機資料標為 `round: -1`，不計入分位數。`prefill` 在送出 LLM 請求時啟動轉錄，`decode` 收到第一筆非空生成文字才啟動。生成速度是整個 128 token 回應的平均，不是只計兩個請求重疊區間的瞬時速度；`overlap_ms` 另外記錄實際重疊時間。

**實測：保住 LLM 速度，不是讓轉錄更快。** 每組 20 次；兩後端在各音檔的轉錄文字一致。表中延遲為 P50／P95（毫秒）；生成速度為 P50。

| 音檔／啟動轉錄時機 | 轉錄 NPU＋CPU | 轉錄 Vulkan | LLM 首字：獨跑／NPU＋CPU／Vulkan | LLM 生成：獨跑／NPU＋CPU／Vulkan |
| --- | ---: | ---: | ---: | ---: |
| JFK／prefill | 875／900 | 798／807 | 485／487 · 519／522 · 877／885 | 75.4 · 73.1 · 75.4 token/s |
| JFK／decode | 1,023／1,029 | 739／813 | 484／486 · 485／487 · 485／488 | 75.5 · 69.9 · 61.6 token/s |
| 30 秒／prefill | 1,251／1,263 | 955／963 | 485／487 · 519／522 · 895／905 | 75.4 · 70.3 · 75.0 token/s |
| 30 秒／decode | 1,501／1,541 | 920／991 | 590／710 · 596／643 · 600／663 | 58.4 · 51.5 · 49.5 token/s |

轉錄與 LLM 一起起跑時，NPU＋CPU 讓 LLM 首字 P50 提早約 357–376 ms；LLM 已在生成時，兩個檔案分別多保住 8.3 和 2.0 token/s。Vulkan 在這四組的轉錄延遲仍較低。30 秒 decode 組的 LLM 獨跑速度也明顯下降，原因未拆開，不將不同時段的速度相減；各組只比較交替跑出的同組結果。

**階段 1B 速度驗收。** 接窗修正後重測 NPU＋CPU 的逐 token CPU 路徑，每檔暖機一次、測 5 次。五檔均快於同機先前的 FastFlowLM，品質另通過完整 FLEURS。FastFlowLM 與 Vulkan 數字來自同機不同輪；Vulkan 各檔仍較快，同輪及共跑比較分開驗證。

| 音檔 | 修正接窗後 P50／P95 | 先前 FastFlowLM P50／P95 |
| --- | ---: | ---: |
| 3.0 秒 | 584／584 ms | 822／907 ms |
| 6.4 秒 | 623／625 ms | 1,358／1,388 ms |
| 11.0 秒 JFK | 637／638 ms | 1,202／1,210 ms |
| 30.0 秒 | 817／818 ms | 3,469／3,491 ms |
| 41.86 秒 | 1,562／1,565 ms | 5,219／5,246 ms |

### NPU／Vulkan 交接探針：短音檔暫不納入發行

以相同 11 秒 JFK 實測。以暫存的 whisper.cpp v1.8.4 插樁，在 encoder 最後一層正規化後、decoder cross-K/V 計算前匯出或注入 `[1500,1280]` FP32 張量（7,680,000 bytes）。不改 Gufo 正式程式碼。兩個交換方向、Vulkan 原始路徑以及 Vulkan 自己匯出再匯入的對照，轉錄文字逐字相同。以下是分段探針，不是同一 HTTP 請求，也不含探針的檔案 I/O：

| 路徑 | 實測 | 判斷 |
| --- | --- | --- |
| NPU encoder → Vulkan decoder | 主機到 Vulkan **0.63 ms**；Vulkan cross-K/V 與匯入合計約 **9 ms**；逐 token 解碼約 **35 ms**。NPU encoder 在本輪暖機 P50 **732 ms**，較早一輪為 **530 ms** | 即使用較快一輪，encoder 單獨已超過全 Vulkan JFK 的歷史 HTTP P50 **407 ms**；不能靠換 decoder 追平 |
| Vulkan encoder → NPU decoder | Vulkan 到主機 **0.71 ms**；NPU decoder 暖機 P50：cross-K/V **10.5 ms**、逐 token **917 ms** | 瓶頸在 NPU 逐 token，不是 7.68 MB 的交接 |
| Vulkan encoder → CPU 逐 token | 同樣讀回到主機，仍由 NPU 做 cross-K/V；暖機 P50 分別為 **9.5 ms** 與 **184 ms** | 只證明可解碼。Vulkan CLI 的 **211 ms** encoder 指標含原本的 GPU cross-K/V，不能把數字直接相加當作整體延遲 |

JFK 只證明介面打通；不能代替完整品質或各長度級距速度比較。此輪保留 NPU＋CPU，暫不新增 NPU＋GPU 發行路徑。探針、對照及原始資料保存在本機 benchmark cache 的 `llm-contention/{handoff.sh,handoff.patch,encoder-handoff.cpp,handoff-*.log}`。先前 encoder 的 8×8 最小共同設計仍維持暫停。

### 純 GPU 縮窗探針：更快，但文字改變

先在現成 Vulkan 對照裡驗證演算法，不把它當成 Gufo 的純 GPU 後端。兩組共用 whisper.cpp v1.8.4、Turbo Q5_0、8 個 CPU 執行緒、greedy、原生時間戳和無溫度重試；只改 `/inference` 的 `audio_ctx`。同一個熱機 HTTP 服務交替送兩組請求，每檔每組量 5 次，另各暖機一次。

| 音檔 | 縮窗後 encoder rows | 完整窗 P50／P95 | 縮窗 P50／P95 | 文字差異 |
| --- | ---: | ---: | ---: | --- |
| 3.0 秒 | 512 | 390／393 ms | 132／133 ms | 追加「The first.」 |
| 6.4 秒 | 768 | 417／418 ms | 217／217 ms | 末尾省略號差異 |
| 11.0 秒 JFK | 1,024 | 425／427 ms | 261／262 ms | 無 |
| 30.0 秒 | 1,500 | 737／738 ms | 738／740 ms | 無 |
| 41.86 秒 | 1,500 | 847／852 ms | 844／848 ms | 無 |

短檔裁切的提速是真的，但 3 秒就出現實詞差異；30 秒以上保留完整窗，沒有可重現的收益。這一版不納入發行，也不把這組結果當成純 GPU 超越 Vulkan 的驗收。原始 wall time 和回應保存在本機 `gpu-context/`。

### NPU encoder：減少 CPU 執行緒與融合投影寫回

用同一套 Gufo `BfpGemm`、注意力核心及真實 JFK 權重，在單一程序中交替跑 32 層完整 encoder。兩項探針的輸出都和完整固定窗逐位元相同。

- **CPU pool：** 4、8、16、32 執行緒各量 5 次暖機後的完整 encoder。P50 依序為 **672.1、593.3、545.5、533.2 ms**。縮小 pool 不會加速單跑；共載時如果要用較少 CPU 資源，需另報延遲代價。
- **投影寫回：** 用 Gufo 的 `BfpGemm::Epilogue` 在 BF16 輸出 tile 轉回 FP32 時做 bias、residual 或 GELU，避免再走一次整個張量。暖機後交替量 6 組，P50 **531.7 → 530.9 ms**，低於輪間波動，因此不保留第二套程式路徑。

原始數值在本機 `llm-contention/{pool-sweep,epilogue-sweep}.log`，探針為同目錄 `encoder-handoff.cpp` 與 `encoder-epilogue.cpp`。這兩項都未縮短 NPU encoder 的主要成本，下一輪要能省掉裝置工作，而不是只省宿主端掃描。

另以 `GUFO_NPU_PROFILE=1` 跑同一首 JFK 的真機 CLI：134 筆 BFP 記錄包含 2 個卷積、32 層各 4 個投影、4 個 decoder cross-K/V 投影。32 層的 attention 輸出投影在 `npu` 欄累計 **124.4 ms**（每層中位數 **3.88 ms**），同一欄的 QKV、FFN up、FFN down 分別 **32.4／38.4／46.5 ms**。`npu` 欄含等待，這不是硬體純算時，也不能把 124.4 ms 全算成上下文切換。原始資料為 `llm-contention/encoder-bfp-profile.{json,log}`。

隔離同一個投影與相同 1,500 列輸入，連續在同一個 BFP 上下文執行為 **0.87–0.89 ms P50**；插入另一個**相同 BFP 設計**的上下文後為 **3.30 ms**，改插入融合 attention 上下文則為 **3.32 ms**。等待 1、3 或 6 ms 再投影都沒有消掉額外延遲，投影結果逐位元相同。這把主要差額縮小到跨上下文工作，不是 attention 的輸出內容；仍未直接量到驅動各子步驟。原始資料在 `llm-contention/projection-{bfp,attention}.tsv`。

### 同輪對照：NPU＋CPU 仍落後 Vulkan

兩個熱機服務都要求原生時間戳，固定英文；Vulkan 使用 Turbo Q5_0、greedy、8 執行緒與無溫度重試。每檔交替送請求給兩個後端，沒有同時執行；首輪不算，取 10 次 HTTP P50／P95。

| 音檔 | NPU＋CPU | whisper.cpp Vulkan |
| --- | ---: | ---: |
| 3.0 秒 | 597／599 ms | 388／389 ms |
| 6.4 秒 | 639／641 ms | 414／416 ms |
| 11.0 秒 JFK | 644／644 ms | 420／423 ms |
| 30.0 秒 | 864／866 ms | 726／727 ms |
| 41.86 秒 | 1,564／1,568 ms | 834／835 ms |

JFK 和 41.86 秒測例忽略空白後文字相同，其他三筆有差異。這是完整請求的實測，不宣稱兩種量化、段落切點與 decode token 數完全對齊。原始資料在本機 `isolated-alternating/times.tsv` 及同目錄的 HTTP 回應。

## GPU 路徑改採 ROCm/HIP

Vulkan 留作速度對照；不把 HIP 加到 NPU＋CPU 的必要相依。Gufo v0.45.0 在 HIP 建置中有 [`gufo_ext_hip`](https://github.com/gufo-org/gufo/blob/v0.45.0/include/gufo/ext/changes/0.2/public-link-targets.md) 與實驗性 [`HipGraphDecodeExecutor`](https://github.com/gufo-org/gufo/blob/v0.45.0/include/gufo/ext/experimental/hip_graph_decode_executor.hpp)。使用既有 ASR provider 接點，不改 CLI 或 HTTP 契約。Qwen 有可讀的 HIP decode 實作，但它的模型布局不同；[`gufo::qwen_family`](https://github.com/gufo-org/gufo/blob/v0.45.0/include/gufo/ext/changes/0.3/qwen-family-library.md) 也不是該版動態擴充可依賴的介面。

採用 Strix Halo Engine Lab 的三項做法：

1. [單列、量化權重常駐](https://github.com/hyukudan/strix-halo-engine-lab/blob/main/docs/architecture/05-kernel-design.md)：先用同一 Q8 block32 格式比 VALU 與 packed dot4，不先改量化或用大 GEMM 套單列。權重在載入時打包一次。
2. [固定緩衝區與明確的填充／生成分工](https://github.com/hyukudan/strix-halo-engine-lab/blob/main/docs/architecture/04-execution-and-graphs.md)：模型權重、KV 與 scratch 留在 GPU，cross-K/V 每窗只建一次。以整個 token step 為交接單位，不往返傳每個算子的中間結果。先保留目前時間戳與 suppression 規則。
3. [先量完整路徑，再決定 graph](https://github.com/hyukudan/strix-halo-engine-lab/blob/main/docs/architecture/15-optimization-strategy.md)：只有 launch／sync 在整步形成瓶頸才做 graph replay。若採用，位置與有效 key 數從裝置輸入讀取，緩衝區重配就作廢重抓。Whisper 的四層 dense decoder 不先導入 MoE、speculative decode 或 USB4。

### 真機 HIP 單列投影

用 TheRock 10.1.0 編譯 `gfx1151` wave32，不安裝系統 ROCm。先用 Gufo 可攜版的 runtime 枚舉到一個 GPU，再用 TheRock 實跑真實 Whisper Turbo 的兩個 decoder 投影。CPU 參考是既有 VNNI，同一份 Q8 block32 權重與 activation 量化。GPU 時間包括 activation 量化和投影；同步牆鐘含 launch 與等待，不含一次性上傳或 logits 下載。

| 投影（輸出 × 輸入） | CPU VNNI P50／P95 | HIP VALU 同步 P50／P95 | HIP dot4 同步 P50／P95 |
| --- | ---: | ---: | ---: |
| FFN up（5,120 × 1,280） | 30.9／73.1 µs | 40.0／49.1 µs | 21.4／22.0 µs |
| 詞彙表（51,866 × 1,280） | 466.6／495.6 µs | 558.0／569.1 µs | 337.9／340.6 µs |

各 60 次熱機樣本。兩種 GPU 核心均與 CPU 相同 top-1，相對 L2 不超過 `9.7e-7`。目前獲益最大的是 packed dot4 的 vocabulary 投影，單算子約少 **0.13 ms/token**；這不足以推定整個 decoder 或 NPU＋GPU 能超過 Vulkan。下一個驗收單位是四層 HIP decoder 加 cross-K/V、logit 規則和取樣的完整步，而不是更多孤立 GEMV。

重跑時使用 Gufo v0.45.0 來源、其 portable runtime 和已解壓的 TheRock 10.1.0。`FIXTURE` 是 `bench/prepare_decoder_fixture.py` 產生並含 `token_w.f32` 的完整 decoder fixture：

```sh
cmake -S bench -B build-hip -DCMAKE_BUILD_TYPE=Release \
  -DGUFO_SOURCE_DIR="$GUFO_SOURCE" -DGUFO_PORTABLE_DIR="$GUFO_PORTABLE" \
  -DWHISPER_BENCH_HIP=ON -DCMAKE_PREFIX_PATH="$ROCM" \
  -DCMAKE_HIP_COMPILER="$ROCM/lib/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM"
cmake --build build-hip --target hip_projection
LD_LIBRARY_PATH="$ROCM/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  build-hip/hip_projection "$FIXTURE"
```

### 四層 HIP decoder：先保留 FP32 activation

探針讀入真實四層權重，self-KV 從空繼續寫入，每層的 cross-KV、權重和 scratch 一次上傳後留在 GPU。以 fixture 提供已加位置編碼的 token 輸入與預先計算的 cross-KV；每步只回傳 logits。這不是 ASR provider 的完整推論：不計權重上傳、編碼、cross-K/V 建置、token 選擇或 HTTP。

使用 packed W8A8 dot4 跑 17 個 token，末步 logits 對 FP32 的相對 L2 為 **4.109%**，高於既有 **3%** 門檻。改用同一份 Q8 權重、FP32 activation（W8A32），用同一套 fixture 重跑：

| 連續 token | 末步 logits 相對 L2 | cosine | 末步 top-1 | 每步 P50／P95（含同步及 logits 下載） |
| --- | ---: | ---: | --- | ---: |
| 1 | 0.621% | 0.999993 | 與 FP32 一致 | 2.206／2.317 ms |
| 4 | 0.272% | 0.999997 | 與 FP32 一致 | 2.325／2.339 ms |
| 17 | 1.671% | 0.999940 | 與 FP32 一致 | 2.315／2.335 ms |
| 448 | 2.155% | 0.999772 | 與 FP32 一致 | 2.459／2.584 ms |

和獨立的 CPU W8A8 四層對照相比，4 和 17 步的 top-1 也逐步相同。保留 W8A32 作為整合起點，先不要為了單投影數字把所有 activation 都改成 INT8。

```sh
cmake --build build-hip --target hip_decoder_fixture
LD_LIBRARY_PATH="$ROCM/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  build-hip/hip_decoder_fixture "$FOUR_LAYER_FIXTURE" 17
```

`FOUR_LAYER_FIXTURE` 由 `bench/prepare_decoder_fixture.py --layers 4 --prompt-tokens …` 產生。第二個參數要等於產生 fixture 時的 token 數。

### Gufo 可選 HIP 路徑

以 HIP-enabled Gufo 啟動 `transcribe` 或 `serve asr`，加 `--whisper-hip-decoder`。它只把逐 token 解碼移到 HIP；encoder 與 cross-K/V 建置仍走 Gufo NPU。不用 decoder xclbin，也不會回退到 CPU。未編入 HIP、或同時指定 `--whisper-cpu-decoder`／`--whisper-cpu-attention` 時，會直接拒絕載入。HTTP 的 `text_decoder` 會回報 `gufo-bfpgemm-prefill+hip-w8a32-decode`、`device_type: npu+gpu` 與兩個裝置的名稱。

用同一個 HIP-enabled Gufo 分別重啟兩條路徑，固定英文和原生時間戳；每檔各 1 次暖機、5 次 HTTP 量測。五檔轉錄文字一致，CLI 的 37 秒 JFK 跨窗也保留兩句和跨過 30 秒的原生段落。這是兩個先後測量的熱機服務，不是同時派送兩條路徑。

| 音檔 | NPU＋CPU P50／P95 | NPU＋HIP P50／P95 |
| --- | ---: | ---: |
| 3.0 秒 | 594／595 ms | 583／585 ms |
| 6.4 秒 | 634／638 ms | 611／612 ms |
| 11.0 秒 JFK | 638／639 ms | 615／616 ms |
| 30.0 秒 | 857／859 ms | 772／775 ms |
| 41.86 秒 | 1,556／1,561 ms | 1,432／1,433 ms |

NPU＋HIP 在這組比 NPU＋CPU 快約 **2–10%**，仍落後上表的 Vulkan。此組主要量到短音檔的 encoder 上限，以及長音檔的 decode 節省；不能代替雙語 FLEURS 或 iGPU 共跑驗收。原始 HTTP 資料在本機 `rocm-hip/ab/` 的 CPU 第一輪和 `hip-final.tsv`。

HIP 的完整 FLEURS 結果：英文 350 筆 WER **6.691%**（OpenAI FP32 **6.794%**）；華語 349 筆 CER **7.883%**（參考 **7.915%**），繁簡統一後 **7.763%**（參考 **7.795%**）。雙語均通過 0.5 個百分點門檻；每筆均核對 NPU encoder 和 HIP decoder 的執行證據。三筆台灣華語前兩筆正確，第三筆與 OpenAI FP32 誤認相同。本機資料為 `fleurs/{en_us,cmn_hans_cn}/hip-decoder-full.json`。

Qwen3-4B Vulkan 共跑短測，每種轉錄路徑各跑 4 輪 JFK（不含暖機），在相同 LLM 設定下先 CPU、後 HIP。LLM prefill 同時啟動轉錄時，CPU／HIP 轉錄 P50 為 **878／904 ms**，LLM 首字 **518／518 ms**；LLM 已在生成時，轉錄 **1,024／1,051 ms**，LLM 生成 **70.2／71.0 token/s**。這組未重現 HIP 的單跑轉錄收益，也沒測出兩條路徑的 LLM 指標有明顯差距；樣本少，不能據此推論 HIP 不會搶 GPU。需要讓出 iGPU 時，仍選 NPU＋CPU。原始資料在本機 `rocm-hip/{cpu,hip}-contention-check.jsonl`。

### 純 HIP encoder：先量 1,500 列 BF16 投影

用 Gufo v0.45.0 的 Qwen HIP GEMM 規劃器作實驗對照；未把內部 Qwen 實作加為擴充相依。輸入／權重使用 BF16、輸出 FP32，固定 1,500 列，以第 0 層真實 Whisper 權重量 30 次熱機 GPU 事件。每個形狀取首、中、末列及輸出欄抽樣，與 CPU 用同一批 BF16 數值做 FP64 點積，相對 L2 均小於 `1e-4`。

| 投影 | hipBLASLt 候選序 0 | 候選序 4（Gufo 同形狀選擇） |
| --- | ---: | ---: |
| QKV | 2.67 ms | 0.49 ms |
| Attention 輸出 | 0.90 ms | 0.16 ms |
| FFN up | 3.59 ms | 0.77 ms |
| FFN down | 3.55 ms | 0.67 ms |

選錯候選序，四次投影就會從約 **2.1 ms** 增到 **10.7 ms**。這還沒計算 attention、正規化、GELU 或裝置往返，不能視為整個 encoder 的速度。候選序依 hipBLASLt 版本及形狀而異，不跨平台硬套。原始數值與程式放在本機 `rocm-hip/encoder-gemm.{log,hip}`。

HIP 專用 64 維 head 的融合 attention 用 BF16 WMMA 連接 QK、線上 softmax 和 PV，不把整張分數矩陣寫回 GPU 全域記憶體。同一份 1,500 列、20 head 的 QKV，attention P50 **1.68 ms**、對 Gufo CPU 參考相對 L2 **0.061%**。接回正規化、四次投影、GELU 和 residual 後，第 0 層熱機 P50／P95 約 **4.62／4.67 ms**，通過該層 FP32 門檻（相對 L2 ≤2%、cosine ≥0.999）。這只驗證一層，不把 `4.62 × 32` 當成全 encoder 的實測。原始資料在 `rocm-hip/encoder-layer.log`。

### 純 HIP：32 層 encoder 與完整轉錄探針

同一個 HIP 程序計算兩層卷積、32 層 encoder、cross-K/V 和四層 W8A32 decoder。資料在 GPU 端跨階段傳遞；CPU 沿用 Gufo 擴充的濾波器、tokenizer、時間戳規則和 greedy 選 token。以預先讀入的 16 kHz PCM 為輸入，計時含 log-mel、所有模型運算、每步 logits 回傳和接窗，不含音檔 I/O、模型載入、HTTP。兩次獨立啟動，每次每檔暖機一次、量六次；兩次所有檔案的文字逐字相同。

| 音檔 | 純 HIP 探針第一輪 P50／P95 | 純 HIP 探針第二輪 P50／P95 | 先前 Vulkan HTTP P50／P95 |
| --- | ---: | ---: | ---: |
| 3.0 秒 | 193／194 ms | 192／193 ms | 388／389 ms |
| 6.4 秒 | 224／224 ms | 223／224 ms | 414／416 ms |
| 11.0 秒 JFK | 226／227 ms | 226／226 ms | 420／423 ms |
| 30.0 秒 | 392／393 ms | 394／395 ms | 726／727 ms |
| 41.86 秒 | 664／665 ms | 669／674 ms | 834／835 ms |

在 JFK 的穩定兩輪中，完整 HIP encoder 約 **152 ms**、cross-K/V 約 **1.7 ms**、含原生時間戳的 token 迴圈約 **72 ms**。另一次獨立 encoder 探針受負載波動，P50／P95 為 **191／305 ms**；最慢值不能忽略。該探針 encoder 輸出對固定 FP32 參考相對 L2 約 5.15%。JFK 的轉錄與其他路徑相同，跨 30 秒測例保住窗界附近的句子；部分短檔仍有窗尾文字差異。

上述是完整**推論**，不是同輪 HTTP 勝負。探針與結果保存在本機 `rocm-hip/{full-encoder.hip,full-encoder-kernels.hpp,full-whisper-set*.log}`。

### Gufo 純 HIP 同輪驗收

HIP-enabled Gufo 可用實驗選項 `--whisper-hip`；它不需要 `--whisper-npu-designs`，不接受同時指定 NPU／CPU 路徑選項。`audio_encoder` 與 `text_decoder` 的 HTTP 執行證據均為 `gpu`，沒有 CPU fallback。音訊前端、tokenizer 和時間戳規則仍由既有 Gufo 擴充處理。

在同場 A/B 的兩個熱機服務交替量測，固定英文、greedy 及原生時間戳，每個區塊各檔 10 次、不計暖機。下表是同輪 P50／P95（ms），不是前面的程序內探針。第二輪兩後端普遍變慢；沒有排除該輪，也未單獨證明是哪種外部負載造成。

| 音檔 | 第一輪 HIP | 第一輪 Vulkan | 第二輪 HIP | 第二輪 Vulkan |
| --- | ---: | ---: | ---: | ---: |
| 3.0 秒 | 194／195 | 392／394 | 288／419 | 510／785 |
| 6.4 秒 | 225／226 | 417／421 | 361／504 | 547／796 |
| 11.0 秒 JFK | 228／229 | 425／426 | 361／377 | 552／563 |
| 30.0 秒 | 397／398 | 737／739 | 723／755 | 976／1,015 |
| 41.86 秒 | 671／673 | 847／853 | 1,214／1,748 | 1,116／1,599 |

純 HIP 在兩組完整 FLEURS 門檻均通過：英文 350 筆 WER **6.781%**（FP32 參考 **6.794%**），華語 349 筆 CER **7.899%**（參考 **7.915%**），繁簡統一後兩者均 **7.795%**。每筆比對均驗證兩階段 GPU provenance；台灣華語三筆與前版相同，且 CLI 的兩句 JFK 跨窗測例都保留。

第一輪五檔均領先，第二輪跨窗檔的 P50、P95 反而落後；不能把第一輪當成所有級距可重現的領先。維持實驗選項，不改預設。原始 HTTP 資料為本機 `rocm-hip/pure-hip-http/`，FLEURS 為 `fleurs/{en_us,cmn_hans_cn}/pure-hip-full.json`。

### 將 HIP decoder 的 cross-attention 分成六段

原本每個 head 只有一個 workgroup，逐步讀完整的 1,500 個 key/value。改成每個 head 六個 workgroup，各自用 FP32 算局部最大值、指數和及 value 加權和，再依共同最大值合併。self attention 保留原本的完整 causal 視窗，不裁切 key、不變更 KV 精度。

同一組 17-token、四層 fixture 以舊／新／新／舊交替跑：舊版每步 P50 **2.307–2.317 ms**，分段後為 **1.726–1.744 ms**。末步相對 FP32 L2 仍為 **1.671%**、top-1 相同；另跑 1、448 個 token 通過。純 HIP 的全量 350 筆英文及 349 筆華語，優化前後的轉錄逐字相同。

**同場 HTTP 重測。** `bench/compare_whisper_backends.py` 在兩個已暖機的服務間交替送相同請求，兩組各 10 次，驗證每筆 HIP 回應的兩個模型階段都確實跑在 GPU。Vulkan v1.8.4 使用 Turbo Q5_0、`-t 8 -nf -bs 1 -bo 1`；Gufo 使用 `--whisper-hip --whisper-timestamps`。兩邊固定英文、原生時間戳和 greedy。兩組延遲 P50／P95（ms）如下：

| 音檔 | HIP 第一組 | Vulkan 第一組 | HIP 第二組 | Vulkan 第二組 |
| --- | ---: | ---: | ---: | ---: |
| 3.0 秒 | 186／187 | 394／398 | 185／186 | 394／397 |
| 6.4 秒 | 209／211 | 420／422 | 208／210 | 420／422 |
| 11.0 秒 JFK | 211／213 | 427／430 | 211／213 | 427／430 |
| 30.0 秒 | 338／340 | 740／743 | 339／341 | 740／746 |
| 41.86 秒 | 583／584 | 849／855 | 584／586 | 849／856 |

```sh
python3 bench/compare_whisper_backends.py \
  --hip http://127.0.0.1:18780/v1/audio/transcriptions \
  --vulkan http://127.0.0.1:18781/inference \
  --out split-http.jsonl "$ASSETS"/{clip3,clip6.4,jfk11,clip30,clip45}.wav
```

完整逐筆資料放在本機 `rocm-hip/split-http/paired.jsonl`；分段後的 FLEURS 儲存在 `fleurs/{en_us,cmn_hans_cn}/pure-hip-split-full.json`。

**重啟驗證。** 兩個服務重啟後，另做每檔 8 次。HIP P50／P95 依序為 186／186、208／210、211／212、339／340、583／586 ms；同輪 Vulkan 為 396／398、421／424、430／432、741／749、852／856 ms。三組共 140 對請求全數由 HIP 領先，最小差距 206 ms；這不代表任意外部負載下都能維持相同幅度。熱機階段 2、3 達標；`--whisper-hip` 仍由使用者明確選用，不改預設。

**冷啟動與記憶體。** 不清系統頁面快取，另起一次程序跑 JFK。HIP／Vulkan 的 CLI wall time 為 **2.32／0.42 秒**，程式回報模型載入 **1,968／143 ms**，程序累計 CPU time（user＋system）**2.30／0.24 秒**，peak RSS **513／121 MiB**。HTTP 暖機後，process RSS 為 **267／308 MiB**，`amdgpu` `fdinfo` GTT＋VRAM 約 **2,094／868 MiB**；這是各驅動的 GPU 記憶體計數，不可和 RSS 相加當作 UMA 實體用量。Gufo 宿主仍開有 `amdxdna` FD；純 GPU 選項不載入 Whisper NPU 程式，兩個 Whisper 模型階段均回報 GPU 執行。重啟及資源原始數字在本機 `rocm-hip/restart-split/`。

**與 iGPU LLM 共跑。** 同一張 GPU 跑 Qwen3-4B Q4_K_M Vulkan，JFK 各模式暖機後 5 次、關閉 ASR 時間戳，與 LLM prefill 和 decode 各自實際重疊。下表的 TTFT 與 tokens/s 為 LLM 中位數；沒有使用本表判定單跑門檻。

| 重疊時段 | 轉錄後端 | ASR P50／P95（ms） | LLM TTFT（ms） | LLM tokens/s |
| --- | --- | ---: | ---: | ---: |
| Prefill | 無 | — | 498 | 75.3 |
| Prefill | 純 HIP | 343／345 | 641 | 75.1 |
| Prefill | Vulkan | 823／830 | 896 | 75.5 |
| Decode | 無 | — | 493 | 75.2 |
| Decode | 純 HIP | 543／550 | 494 | 68.9 |
| Decode | Vulkan | 756／821 | 494 | 61.1 |

純 HIP 在這次共跑快於 Vulkan ASR，但仍拖慢同一張 iGPU 上的 LLM；優先保留 LLM 容量時，另有前述 NPU＋CPU。逐筆資料在 `rocm-hip/restart-split/coload.jsonl`（基準腳本的 `npu` 欄值在這一輪代表純 HIP，比對的是 HIP provenance）。

#### 純 HIP 算子剖析：encoder 主要是 attention 與 FFN，長檔逐步解碼占比上升

在 gfx1151 上以同一份最新 Gufo CLI、Turbo 權重、英文與原生時間戳測量。使用 HIP SDK 內附的 `rocprofv3` 1.4.1，擷取 GPU kernel、記憶體複製及 HIP runtime trace；每次載入一次、暖機兩次、量八次，文字與時間戳和未插樁輸出逐值比對。表中時間為單次熱機請求，不含載入，也不是 HTTP 延遲。

| 音檔 | 解碼步數／encoder 窗數 | 未插樁 encoder／decoder P50 | 未插樁總 P50／P95 | 插樁總 P50／P95 |
| --- | ---: | ---: | ---: | ---: |
| JFK 11 秒，兩輪 | 31／1 | 148.0–148.2／55.7 ms | 204.8–205.2／205.5、364.9 ms | 212.2–212.5／213.4–213.8 ms |
| 30 秒 | 101／1 | 150.3／178.3 ms | 331.2／332.4 ms | 350.9／386.9 ms |
| 41.86 秒 | 152／2 | 296.4／270.0 ms | 569.6／571.5 ms | 601.6／663.7 ms |

JFK 第一輪未插樁有一筆 encoder 約 308 ms，沒有剔除；第二輪未重現。插樁會改變 host 排程與等待，不能用它的尾端延遲當作正式路徑效能。

**JFK 固定窗，GPU 算子時間：** 下列為各輪每請求總 GPU 時間的 P50；不是用單次派送 P50 乘上次數。分組數字不加總當成實測牆鐘。

| 算子 | 派送次數／請求 | JFK（ms） |
| --- | ---: | ---: |
| Encoder `flash64` | 32 | 54.54–54.67 |
| Encoder FFN down／up GEMM | 各 32 | 24.80–25.49／23.66–23.67 |
| Encoder QKV GEMM／QKV 打包 | 各 32 | 15.72–15.99／約 5.65 |
| Encoder GELU／`O` GEMM | 各 32 | 7.92–8.00／約 5.61 |
| Encoder attention 輸出轉 BF16（`as_bf16`） | 32 | 約 0.78（第一輪） |
| Decoder cross-K/V prefill（含轉型與 bias） | 9 | 約 1.68（第一輪） |
| Decoder cross-attention／跨段合併 | 各 124 | 約 10.71／0.14（第一輪） |
| Decoder 詞彙表投影 | 31 | 約 10.06 |
| Decoder FFN down／up GEMV | 各 124 | 約 6.79／4.30（第一輪） |
| Decoder layer norm（不含 final norm） | 372 | 6.78–6.90 |
| Logits GPU→主機 | 31 | 0.19（約 6.25 µs／次，第一輪） |

JFK 第一輪從 mel 上傳到最後一筆 logits 回傳，GPU 時間軸約 **210.7 ms**，kernel／複製時間區間聯集約 **199.6 ms**，未見這條 stream 有工作之區間約 **11.3 ms**。這段空隙含提交、等待、主機政策及插樁等影響，不能直接分給單一原因。30 秒的 cross-attention 與詞彙表投影分別約 **34.72／32.75 ms**，且 decoder 已比 encoder 慢；減少 logits 傳輸量本身不是大宗，若試 GPU greedy，要驗證它是否也減少每步主機等待。

重跑時先用同一執行檔拿掉 profiler 量基準，再比對 JSON 的文字、時間戳和裝置執行證據。

```sh
"$ROCM_SDK/bin/rocprofv3" --kernel-trace --memory-copy-trace --hip-runtime-trace \
  --output-format csv --output-directory "$TRACE_DIR" --output-file jfk -- \
  "$GUFO" transcribe "$JFK_WAV" --model "$MODEL" --whisper-hip --whisper-timestamps \
  --language en --format json --warmup 2 --repeat 8 > "$JFK_PROFILE_JSON"

python3 bench/summarize_hip_operator_trace.py "$TRACE_DIR/jfk_kernel_trace.csv" \
  "$TRACE_DIR/jfk_memory_copy_trace.csv" "$JFK_PROFILE_JSON"
```

摘要器依純 HIP encoder、prefill、decoder 的已知 kernel 提交順序分辨 GEMM/GEMV 呼叫，不以共用的底層 kernel 名稱猜投影類型；不符合預期序列就停止。原始 CSV、CLI JSON 與摘要位於本機 `rocm-hip/operator-profile/`。

#### 純 HIP 待做

| 待做 | 對照與驗收 |
| --- | --- |
| Attention 直接寫 BF16 | 保留 FP32 累積與原有轉型規則；省去中間 FP32 輸出和 `as_bf16` 派送。先比 BF16 張量，再比完整 encoder 與 HTTP P50／P95。 |
| 固定語言、無時間戳的 GPU greedy | 保留 token 抑制、有限值檢查和同分處理，主機只收選中的 token；比對逐 token 序列及長檔端到端時間。不改有時間戳路徑。 |
| 短檔 encoder 長度分桶 | 以固定 1,500 列為對照。減少尾端 padding 會改變 attention；除了快，還要過雙語 FLEURS、尾端文字和跨窗時間戳。 |
| CLI 冷啟動 | 既有 JFK 測到 HIP 模型載入約 1.97 秒。先拆開讀取、權重轉換、上傳和初始化，找出最大項；冷啟動與常駐服務延遲分開驗收。 |

## 不依賴外部資產的 NPU encoder attention

在 Strix Halo 的八欄 XDNA2 上，用自己的 AIE 原始碼編譯融合 attention。每欄把 32 個 query 分給四個 worker，廣播每段 K/V；每個 worker 在 tile 上做 BF16 分塊矩陣乘法和線上 softmax，以 FP32 累積，不將 score 送回主機。保留 1,500 個 key，最後一段只遮罩額外的四個 padding key。未使用 FastFlowLM 的設計檔或派送程式。首輪裝置逾時：將宿主 DMA 的兩個 BF16 輸入改用 32-bit 傳輸字宣告，並將 K/V 複讀改成完整一個 head 的線性搬運後，才成功跑完。兩項同時修改，未單獨歸因。

JFK 第 0 層真實 Q/K/V，暖機後 20 次。自製核心相對 Gufo CPU 參考 L2 誤差 **0.246%**。P50／P95 為 **138.14／138.56 ms**，同組 CPU 為 **21.46／22.54 ms**；緊接著以相同 fixture 單獨跑的 AMD 對照為 **4.70／4.93 ms**。自製版裝置派送 P50 **137.06 ms**；用相同 DMA 排程和 K/V 值固定的對照核心、保留讀寫但不算 attention，派送 P50 **7.12 ms**。這把第一個優化目標縮到 tile 算術，不將差額全算成任何單一指令。第一版只保留為可重跑的正確性基準，不接進轉錄後端。

```sh
sh bench/build_encoder_attention.sh "$IRON_VENV" "$XCLBINUTIL" "$DESIGNS"
cmake --build "$BENCH_BUILD" --target npu_encoder_attention
sh bench/run_encoder_block.sh "$GUFO_PORTABLE_DIR" \
  "$BENCH_BUILD/npu_encoder_attention" "$FIXTURE/qkv.f32" "$DESIGNS" 20
```

原始數字在本機 `own-encoder-attn/`。發行門檻是相同 NPU 投影、CPU decoder 與音檔下，完整轉錄的 P50／P95 均可重現地領先 Gufo CPU attention，並通過雙語 FLEURS 與跨窗驗證。AMD 資產只用作額外效能對照。

### 自製核心接入 NPU＋CPU，比較完整轉錄

先用 AIE 的 `exp2` 取代多項式近似，將相同 JFK attention 探針從約 138 ms 降到 29.9 ms；64-key 區塊再降到 26.3 ms。最終保留 128-key 區塊、最後一批把四個 head 分給八欄、以及 value 投影的 BFP 殘差補償。再次用真機量 15 次，JFK 單算子的 P50／P95 為 **21.71／22.16 ms**，同組 Gufo CPU 為 **21.43／22.49 ms**，相對 L2 **0.544%**。直接把兩個矩陣乘法改成未補償的 BFP，試驗誤差達 1.767%；在 score 路徑也做補償反而慢，不保留這兩條變體。128-key 版產出的 `encoder_attention_v2.xclbin` 與 `encoder_attention_v2.insts` 不與初版混用。

三個 HTTP 服務固定 `--whisper-cpu-decoder --whisper-timestamps`，只在 `--whisper-encoder-attention` 切換 `cpu`、`native`、`amd`。`cpu` 可指向空的設計目錄；`native` 只需要本專案編譯的 encoder 資產，兩者均不載入 AMD 融合 attention。暖機後每組交替量 10 次：

| 音檔 | Gufo CPU P50／P95 | 自製 NPU P50／P95 | AMD NPU P50／P95 |
| --- | ---: | ---: | ---: |
| JFK 11 秒 | 1,052／1,070 ms | 1,203／1,210 ms | 636／639 ms |
| 30 秒 | 1,268／1,272 ms | 1,439／1,442 ms | 852／855 ms |
| 41.86 秒 | 2,374／2,392 ms | 2,710／2,717 ms | 1,548／1,552 ms |

每筆均核對 encoder 與 decoder 的執行證據；三個音檔在三條路徑的轉錄文字均相同，41.86 秒檔均有跨過 30 秒的原生時間戳。在同一檔另開 `GUFO_NPU_PROFILE=1` 單跑 JFK，32 次 attention 後的輸出投影，`npu` 欄的中位數是 CPU attention **0.653 ms**、自製版 **2.964 ms**，累計差約 **78 ms**；該欄含等待，不等於純硬體算時。單算子接近 CPU，整體卻仍慢約 13–14%。下一輪應先比較自製 attention 與 Gufo GEMM 共用派送上下文的成本，不以單算子成績判定可發行。此輪未執行全量 FLEURS，不改預設。

重跑時將 `bench/compare_npu_attention.py` 的 `--cpu`、`--native`、`--amd` 分別指向三個 Gufo `/v1/audio/transcriptions`；`--amd` 可省略。逐筆 HTTP 資料與 projection profile 放在本機 `own-encoder-attn/{final-http.jsonl,profile-*.log}`。

### BFP 投影與自製 attention 共用上下文

用 JFK 第 0 層真實資料，只測 `QKV＋bias → attention → O 投影`，不含兩個 LayerNorm、殘差、FFN 或 decoder。把 BFP 和 attention 分別放在同一映像的四欄與四欄：BFP 將八組邏輯輸出分兩次在四欄執行，保留 Gufo 原本的宿主 packing。比較一個與兩個硬體上下文時，兩組用同一份編譯映像、同一組 BFP 權重和指令；另外測全八欄各用一個上下文的現行做法。每筆先在該路徑的 BFP 上跑一次不計時投影，不讓上一組的上下文影響本筆第一個測量。

重啟探針做兩輪，每輪各模式 20 次交替量測。以下為兩輪的 P50／P95，單位 ms：

| 配置 | 第一輪 | 第二輪 |
| --- | ---: | ---: |
| 四欄＋四欄，分離上下文 | 50.22／50.70 | 50.13／50.65 |
| 四欄＋四欄，共用上下文 | 45.01／45.56 | 45.00／45.73 |
| 四欄＋四欄，共用上下文、直接打包 | 44.34／44.82 | 44.32／44.53 |
| 全八欄，分離上下文 | 29.12／30.01 | 29.26／30.22 |

共享上下文省約 **5.1 ms／層**，其中 O 投影約 **3.92 → 1.30 ms**。直接打包讓 BFP 的 host epilogue 將輸出寫成 attention 需要的 BF16 排列，不先建立 FP32 QKV 矩陣；仍需把緩衝區同步給 NPU，不能視為裝置端直通。這只再省約 **0.67 ms／層**。Gufo 原版投影與四欄投影結果逐值相同，兩輪所有可比的 QKV、attention 輸出與 O 投影也都逐值相同。

靜態分欄使 attention 從約 **24.0 增到 41.0 ms**，反而比現有全八欄慢；這個配置只供探針，不改後端。若要在全八欄下消掉切換成本，需另驗同一上下文中切換配置，而不是保留這個四欄分割。

```sh
sh bench/build_encoder_context.sh "$GUFO_SOURCE_DIR" "$IRON_VENV" \
  "$XCLBINUTIL" "$SHARED_DESIGNS"
cmake -S bench -B "$BENCH_BUILD" -DGUFO_SOURCE_DIR="$GUFO_SOURCE_DIR" \
  -DGUFO_PORTABLE_DIR="$GUFO_PORTABLE_DIR" -DWHISPER_BENCH_ENCODER_CONTEXT=ON
cmake --build "$BENCH_BUILD" --target encoder_context
sh bench/run_encoder_block.sh "$GUFO_PORTABLE_DIR" "$BENCH_BUILD/encoder_context" \
  "$FIXTURE" "$SHARED_DESIGNS" "$DESIGNS" 20
```

`$DESIGNS` 是上一節全八欄的 attention 產物。探針只在建置目錄內修補 Gufo BFP 以借用 `Program`；不更動 Gufo 原始碼或 production extension 的派送。逐階段結果在本機 `shared-encoder/controlled-{1,2}.log`。

### 全八欄共用上下文：warm switch

保留同一個 XRT 硬體上下文，先用滿八欄做 Gufo BFP，再單獨派送切換交易，在同一上下文用滿八欄跑自製 attention，切回後執行 O 投影。用 [FastFlowLM v1.0.16 的 launchlib](https://github.com/ROCm/FastFlowLM/tree/v1.0.16/flm-dev-kit/aie2p-launchlib/whisper_encoder) **在建置時產生**兩個配置交易；不載入其 Whisper 核心、權重或推論引擎。探針將配置交易與算子分開派送，沒有測控制封包或合併交易的效能。重建任何一個映像都要重產切換交易。

同一組 JFK 第 0 層、相同 QKV 和 O 權重、同一版全八欄 NPU 核心，重啟程序做兩輪，每輪每組 20 次。下表量 `QKV＋bias → attention → O 投影` 的 P50／P95（ms），不是整段轉錄：

| 配置 | 第一輪 | 第二輪 |
| --- | ---: | ---: |
| 兩個硬體上下文 | 29.57／29.92 | 29.67／30.08 |
| 同一上下文，warm switch | 25.62／26.01 | 25.63／26.15 |
| Warm switch＋直接打包 | 24.64／25.05 | 24.69／25.04 |
| Gufo CPU attention | 22.94／23.67 | 22.91／23.83 |

去程與回程切換的 P50 分別約 **0.86／0.39–0.42 ms**。O 投影從約 **3.41 降到 0.92 ms**；warm switch＋直接打包較分離上下文快約 **17%**，但仍比 CPU attention 慢 **7–8%**。JFK 第 0 層的三種 NPU 路徑中間張量逐值相同，對 CPU attention 的相對 L2 為 **0.562%**。再跑隔離的第 20 層：同一與分離上下文的輸出仍相同，但兩者對 CPU 的相對 L2 為 **2.296%**，未通過此探針的 1% 門檻。這是自製核心的數值差異，不是 warm switch 引入的差異。

先保留為效能探針，不更動預設，也不當成端到端或全量 FLEURS 驗收。下一輪應先量準自製 attention 第 20 層誤差來自哪個階段，再比較更大的 key 區塊是否能提速。

```sh
sh bench/build_encoder_warm.sh "$GUFO_SOURCE_DIR" "$FLM_SOURCE_DIR" \
  "$IRON_VENV" "$XCLBINUTIL" "$WARM_DESIGNS"
(cd "$WARM_DESIGNS" && sha256sum --check warm.sha256)
sh bench/run_encoder_block.sh "$GUFO_PORTABLE_DIR" "$BENCH_BUILD/encoder_context" \
  "$FIXTURE" "$WARM_DESIGNS/mm" "$WARM_DESIGNS/attn" 20 "$WARM_DESIGNS/switch"
```

逐階段資料在本機 `warm-encoder/repro-{jfk-1,jfk-2,layer20,partition}.log`。沿用前節的 `WHISPER_BENCH_ENCODER_CONTEXT=ON` 建置；靜態分欄對照仍可用。

### 第 20 層誤差拆解：softmax 重縮放與 V 的殘差

固定第 20 層 Gufo BFP 投影後的 QKV，比較真機 attention 輸出對 Gufo CPU 參考的相對 L2。每次只換一個算子，QK 保持 BF16 乘法與 FP32 累加：

| NPU 變體 | 相對 L2 |
| --- | ---: |
| 原融合核心 | 2.296% |
| 只補 V 的 BFP 殘差 | 1.831% |
| 只把兩處硬體 exp2 換成純量多項式 | 1.426% |
| 純量多項式＋V 殘差 | 0.219% |
| 向量多項式只算區塊間重縮放＋V 殘差 | 0.742% |

前兩個單項對照定位到 `PV` 的 V 共享指數量化，以及線上 softmax 的 exp2 近似；不改 QK 就能將原本的第 20 層誤差降到 1% 以下。只把**區塊內**權重換成向量多項式（同樣補 V 殘差），第 20 層仍為 **1.544%**。因此探針改用向量多項式計算**區塊間**重縮放，區塊內仍用硬體 exp2；`PV` 同時補權重和 V 的一階殘差，不算兩個殘差的乘積。

重新建置後，warm switch＋直接打包在 JFK 第 0／20 層的 P50／P95 分別為 **25.84／26.18 ms**、**26.35／26.95 ms**；同輪 CPU attention 為 **22.75／23.76 ms**、**22.92／24.32 ms**（每組 20 次）。逐層餵入前一層的 FP32 參考輸出，32 個探針有 **29 個通過**；第 27／29／30 層仍為 **1.177%／1.121%／1.136%**。這三層把區塊內權重也換成向量多項式後降到 **0.301–0.338%**，但單算 attention 就要 **39.66–40.03 ms P50**，不採用。這是獨立逐層對照，沒量跨層誤差累積或 FLEURS；不調降 1% 門檻、不更動轉錄後端。

重跑：用前節命令重建映像與切換交易。`encoder_context` 可在 `WARM_SWITCH_DIR` 後加一個輸出路徑，保存 Gufo 投影後的 FP32 QKV（`[1500,3840]`）；接著用 `npu_encoder_attention QKV_DUMP DESIGN_DIR 20` 單量 attention。測第 n 層時，將 `prepare_encoder_fixture.py --layers 32` 產生的第 n−1 層 `y.f32` 作為第 n 層的 `x.f32`。本機記錄在 `warm-encoder/corrected-*.log` 和 `warm-encoder/polynomial-all-layer_*.log`。

### MLIR-AIR：用 cascade 平行化 key 維度

以 [MLIR-AIR `4dbd31a` 的 `attn_npu2_seqfirst.py`](https://github.com/Xilinx/mlir-air/blob/4dbd31a/programming_examples/flash_attention/kernel_fusion_based/attn_npu2_seqfirst.py) 重建八欄映像，C++ 探針用 Gufo `Program` 派送。不載入 FastFlowLM 或 Triton。每欄由四個 cascade stage 分攤 key 區塊，再在 NPU 內合併局部 softmax 狀態。先用第 0 層的 1,500 列 QKV 加上前 36 列的副本，實測 1,536 個有效位置：P50／P95 **3.80／4.19 ms**，相對 L2 **0.824%**。

同機依序量兩輪，每輪每組 20 次、JFK 第 0 層同一份 Gufo BFP 投影結果。以下為 1,500 個有效位置；三組總時間都包含打包、同步、派送與轉回 FP32，不含投影、模型載入或 HTTP：

| NPU attention | 第一輪 P50／P95（ms） | 第二輪 P50／P95（ms） | 相對 L2 |
| --- | ---: | ---: | ---: |
| MLIR-AIR cascade，BFP16 矩陣乘法 | 3.71／4.17 | 3.66／4.20 | 0.858% |
| FastFlowLM 隨附 AMD 核心 | 4.60／4.88 | 4.46／5.01 | 0.363% |
| 自製融合核心（修正重縮放與 V 殘差） | 22.80／23.14 | 22.64／23.01 | 0.221% |

Cascade 比 AMD 核心少 **18–19% P50 延遲**，比自製版快 **6.1–6.2×**。遮罩以零 Q/K、零有效 V、補齊 V 設為 32 驗證：有遮罩的輸出為零；用同一測例派送無遮罩映像會失敗，確認不是靠補零掩蓋錯誤。

**速度過關，精度未過。** 換用第 20／27／29／30 層的固定 QKV，cascade BFP16 對 CPU 的相對 L2 是 **2.098／3.132／2.701／2.707%**；只關閉 BFP16 矩陣乘法，仍有 **2.022–3.058%**，且 P50 升至 **15.05–15.13 ms**。AMD 核心在同四層是 **1.462–1.959%**，也超過我們的 1% 門檻。現有證據不足以把 cascade 的誤差只歸咎於矩陣量化；下一個對照應固定 BFP16 矩陣路徑，逐項提高軟最大值、局部輸出累加及跨核心合併的精度。先不接進轉錄後端。

重跑使用匹配 `4dbd31a` 的 MLIR-AIR wheel、MLIR-AIE `1.5.1.dev94+g8433b9a` 和 Peano `23.0.0.2026122801+124df958`。設定 `PEANO_INSTALL_DIR`、`MLIR_AIE_INSTALL_DIR`，並將工具環境和 `xclbinutil` 加到 `PATH`：

```sh
python bench/build_encoder_cascade.py "$MLIR_AIR_SOURCE" "$CASCADE_DESIGNS" --valid-keys 1500
cmake --build "$BENCH_BUILD" --target encoder_cascade
sh bench/run_encoder_block.sh "$GUFO_PORTABLE_DIR" "$BENCH_BUILD/encoder_cascade" \
  "$QKV_DUMP" "$CASCADE_DESIGNS" 1500 20
```

無遮罩版將建置及執行參數都改為 `1536`；BF16 對照建置時加 `--bf16`，另存到不同目錄。原始量測在本機 `air-cascade/final-*.log`。

### Cascade 精度拆解：先修正重縮放，不更換矩陣路徑

固定八欄、BFP16 矩陣乘法、1,500 個有效 key，以及第 20／27／29／30 層的 QKV。表內為四個問題層的相對 L2 與 attention P50；原版及指數對照每層量 20 次，單獨開啟上游融合合併的探針量 10 次。

| 改動 | 四層相對 L2 | 四層 P50 |
| --- | ---: | ---: |
| 原 cascade | 2.098–3.132% | 3.66–3.75 ms |
| 上游融合合併：兩項乘積共用 FP32 累加，再寫回 BF16 | 2.089–3.126% | 3.24–3.35 ms |
| 只把區塊內權重的指數換成多項式 | 1.854–2.635% | 21.75–22.37 ms |
| 只把局部區塊間及跨核心合併的重縮放換成多項式 | 1.032–1.313% | 4.08–4.39 ms |
| 兩處都用多項式＋上游融合合併 | 0.841–1.040% | 21.94–22.29 ms |
| 重縮放用多項式，權重改成硬體 `exp2(x/2)` 再平方 | 1.559–2.109% | 6.13–6.50 ms |

**重縮放是目前已驗證的主要誤差來源。** `exp_up_minus_u` 同時用於單核心內和跨核心合併；這輪未把兩處拆開，也未把局部 `PV` 累加緩衝改成 FP32。融合合併本身減少寫回 BF16 的次數，但誤差幾乎沒變。把多項式放進最內層的每個權重，雖讓第 20、27 層通過，第 29、30 層仍為 **1.026%／1.040%**，且速度優勢消失。權重多項式版本在 2 KiB tile stack 下未通過非零 padding 測試；只增到 4 KiB 後通過。保留 1% 門檻與現有正式後端。

用上一節的工具環境重跑「只改重縮放」的變體，重用 `encoder_cascade` 和相同的 `QKV_DUMP`：

```sh
python bench/cascade_exp2_ablation.py \
  "$MLIR_AIR_SOURCE/programming_examples/flash_attention/kernel_fusion_based/attn_npu2.cc" \
  "$REBASE_KERNEL" rebase
python bench/build_encoder_cascade.py "$MLIR_AIR_SOURCE" "$CASCADE_DESIGNS" \
  --valid-keys 1500 --kernel-source "$REBASE_KERNEL"
sh bench/run_encoder_block.sh "$GUFO_PORTABLE_DIR" "$BENCH_BUILD/encoder_cascade" \
  "$QKV_DUMP" "$CASCADE_DESIGNS" 1500 20
```

要測其他變體，改用 `weights` 或 `both`，並在建置時加 `--stack-size 4096`；`--square-weights` 和 `--fused-merge` 分別開啟平方與上游融合合併。原始結果在本機 `air-cascade/{verified,stack,large,ablation}-*.log`。

### 拆開局部與跨核心重縮放，隔離 FP32 PV

固定前節的 BFP16 矩陣乘法和 1,500-key 遮罩。下表量第 20／27／29／30 層，每組暖機後 20 次；各變體另跑 JFK 第 0 層，並以非零 padding 驗證遮罩。所有變體的第 0 層與遮罩通過，四個後段探針仍高於 1%。

| 改動 | 四層相對 L2 | 四層 P50 | 四層 P95 |
| --- | ---: | ---: | ---: |
| 只提高同一核心內的重縮放精度 | 1.682–2.327% | 3.90–4.27 ms | 4.40–4.79 ms |
| 只提高跨核心合併的重縮放精度 | 1.539–2.185% | 3.84–4.14 ms | 4.39–4.61 ms |
| 只保留 FP32 局部 PV | 2.085–3.123% | 10.98–11.36 ms | 11.49–11.77 ms |
| 兩處重縮放改多項式＋FP32 局部 PV | 1.008–1.291% | 11.56–11.78 ms | 12.04–12.23 ms |

兩處重縮放各自有影響，但只修一處都不及一起修。加上 FP32 局部 PV 後，相較前節的兩處重縮放版，四層誤差只再降 **0.022–0.024 個百分點**，P50 卻從約 **4.1–4.4 ms** 升到約 **11.6–11.8 ms**。這條路不採用；結果只排除「局部 PV 寫回 BF16」是主要剩餘誤差，尚未排除分數相減、權重量化、分母累加或最後正規化。

`cascade_exp2_ablation.py` 的 `local`／`cascade` 分別改單核心內／跨核心重縮放。下例重用前一節產生的 `REBASE_KERNEL` 再加入 FP32 PV；直接使用上游 `attn_npu2.cc` 則只改 PV。此對照仍在跨核心傳輸前轉回 BF16。每個工作核心重用已完成 QK 的 Q 緩衝來放 BF16 部分輸出，避免另占 8 KiB tile SRAM。

```sh
python bench/cascade_pv_ablation.py \
  "$MLIR_AIR_SOURCE/programming_examples/flash_attention/kernel_fusion_based/attn_npu2_seqfirst.py" \
  "$REBASE_KERNEL" "$PV_SOURCE_DIR"
python bench/build_encoder_cascade.py "$MLIR_AIR_SOURCE" "$CASCADE_DESIGNS" \
  --valid-keys 1500 --kernel-source "$PV_SOURCE_DIR/pv_f32.cc" \
  --graph-source "$PV_SOURCE_DIR/pv_f32.py"
```

執行命令與前節相同。原始資料在 `air-cascade/scope-final-*/*.log`；轉錄後端和 1% 門檻不變。

### FP32 分母與最後正規化不是主要剩餘誤差

以兩處重縮放皆使用多項式的 cascade 為對照，固定 BFP16 矩陣乘法、BF16 `PV` 累加與 1,500-key 遮罩。第 20／27／29／30 層各量 20 次；另跑第 0 層。三個變體的第 0 層和非零 padding 遮罩皆通過，後四層仍未通過 1% 門檻。

| 保持其他階段不變的改動 | 四層相對 L2 | 四層 P50 | 四層 P95 |
| --- | ---: | ---: | ---: |
| 兩處重縮放的對照 | 1.032–1.313% | 4.08–4.17 ms | 4.60–4.67 ms |
| FP32 分母累加及跨核心傳輸，算倒數前轉回 BF16 | 1.048–1.345% | 4.13–4.20 ms | 4.65–4.69 ms |
| 保留 BF16 分母，倒數用一次 FP32 Newton 修正 | 1.017–1.302% | 5.30–5.43 ms | 5.62–6.18 ms |
| FP32 分母與倒數修正合用 | 1.020–1.324% | 5.24–5.49 ms | 5.67–6.14 ms |

提高倒數精度在四層只改善 **0.011–0.015 個百分點**，P50 多付約 **1.2 ms**；分母累加改 FP32 並未改善這四層。不採用這兩項。下一個較有訊號的對照是保留約 4 ms 路徑，把**區塊內分數相減與縮放**改成 FP32，但仍用硬體 `exp2`，再與只換指數的結果比較。不要以單層相對 L2 取代端到端轉錄品質。

以先前的 `REBASE_KERNEL` 重跑；最後一個參數選 `sum`、`reciprocal` 或 `both`：

```sh
python bench/cascade_norm_ablation.py \
  "$MLIR_AIR_SOURCE/programming_examples/flash_attention/kernel_fusion_based/attn_npu2_seqfirst.py" \
  "$REBASE_KERNEL" "$NORM_SOURCE_DIR" both
python bench/build_encoder_cascade.py "$MLIR_AIR_SOURCE" "$CASCADE_DESIGNS" \
  --valid-keys 1500 --kernel-source "$NORM_SOURCE_DIR/norm.cc" \
  --graph-source "$NORM_SOURCE_DIR/norm.py"
```

原始量測在 `air-cascade/{verified-rebase,norm-*}/norm-*.log`。

### Cascade 接回完整轉錄：同機 CPU attention 對照

用 `--whisper-cpu-decoder --whisper-encoder-attention cascade` 選用實驗後端。`--whisper-npu-designs` 指向用 `rebase` 變體編譯、遮罩 36 個 padding key 的映像和指令檔。模型載入時用非零 padding V 驗證遮罩；無遮罩映像不會被接受。對照只把 `cascade` 改成 `cpu`，保留同一版 Gufo、權重、CPU decoder、語言和時間戳選項。未改預設後端。

用 `bench/compare_npu_attention.py --cpu CPU_URL --cascade CASCADE_URL --rounds 10 --out paired.jsonl` 加上音檔路徑量兩個本機 HTTP 端點。同一音檔各暖機一次，交替送出 10 次請求，不含模型載入。時間包括特徵、完整 encoder、decoder 與 HTTP：

| 音檔 | CPU attention P50／P95（ms） | Cascade P50／P95（ms） | P50 加速 |
| --- | ---: | ---: | ---: |
| 3 秒 | 969.5／1,006.1 | 559.1／559.9 | 1.73× |
| 6.4 秒 | 1,014.4／1,029.0 | 599.9／602.9 | 1.69× |
| JFK（11 秒） | 1,017.8／1,053.1 | 603.0／610.9 | 1.69× |
| 30 秒 | 1,236.6／1,262.0 | 823.3／828.8 | 1.50× |
| 跨窗（41.86 秒） | 2,317.6／2,327.6 | 1,488.0／1,491.2 | 1.56× |

五段轉錄文字與段落數相同；30 秒及跨窗檔的對應時間戳最多相差 **20 ms**。逐筆結果位於本機 `air-cascade/provider-eval/paired.jsonl`。單層相對 L2 保留為診斷數據，轉錄品質以相同錄音的 WER／CER 判讀，不用 1% 單層誤差作驗收閘門。

#### 完整 FLEURS 轉錄品質

兩組各跑同一份固定版測試分割：英文 350 筆、華語 349 筆。每筆核對 encoder 與 decoder 的執行證據；兩組都使用相同的 Gufo CPU decoder。以 FLEURS 參考文字計算 WER／CER：

| 指標 | CPU attention | Cascade | Cascade − CPU |
| --- | ---: | ---: | ---: |
| 英文 WER | 6.729% | 6.742% | +0.013 個百分點 |
| 華語 CER | 7.867% | 7.899% | +0.032 個百分點 |
| 華語 CER（OpenCC `t2s`） | 7.811% | 7.843% | +0.032 個百分點 |

英文正規化文字有 14 筆改變，4 筆錯誤減少、4 筆增加；華語有 27 筆改變，11 筆減少、10 筆增加。華語最大單筆退步是 ID `1891`，47 個參考字中的編輯距離由 13 增到 18。兩語整體增幅皆小於既有 **0.5 個百分點**的品質容忍值；cascade 另對既有的 OpenAI FP32 完整結果跑 `fleurs.py compare`，兩語皆通過。這支持保留 cascade 為可選後端，不代表其他語言、收音條件或每一句都等效。

重跑時以 `fleurs.py run --encoder-backend gufo-bfpgemm+cascade-attention --decoder-backend gufo-bfpgemm-prefill+cpu-vnni-decode` 收集結果，CPU 組的 encoder 改為 `gufo-bfpgemm+cpu-attention`。將兩份完整結果交給 `compare_fleurs_attention.py --locale LOCALE --tsv TEST_TSV --cpu CPU_JSON --cascade CASCADE_JSON`；華語加 `--converter` 指向讀寫標準輸入輸出的 `t2s` 轉換命令。逐筆資料在本機 `air-cascade/provider-eval/`。

[MLIR-AIR FlashAttention 論文 §6.6 與 §7](https://arxiv.org/html/2609.21264v1#S6.SS6) 提供 XDNA2 資料搬運和輸入變異壓力測試的參考；其合成 QKV 的相關係數不是轉錄品質門檻。若要找出單筆退步的原因，優先用真實 Whisper QKV 找出對分數尺度特別敏感的層與 head。

#### 四層連跑：先量派送等待，再決定要不要融合

使用前四層真實權重與同一 JFK 輸入，上一層的輸出接到下一層。保留同一版 Gufo BFP 投影，只有 attention 換成 cascade 或 CPU。32 個 CPU 執行緒、兩輪各組暖機後交替 20 次。下表是四層合計的 P50 跨輪範圍（ms），各階段各自取分位數，不相加當成實測總延遲。

| 階段 | Gufo CPU attention | Cascade（分離上下文） |
| --- | ---: | ---: |
| 四層總 P50／P95 | 115.99–117.30／119.15–122.44 | 61.15–61.52／61.77–62.16 |
| QKV＋bias | 8.02–8.10 | 6.43–6.69 |
| Attention（含打包、同步及解包） | 84.77–85.70 | 23.16 |
| Attention 派送到完成 | — | 20.80–20.81 |
| 輸出投影（含主機工作） | 4.53–4.58 | 13.32–13.34 |
| └ 投影的 Gufo NPU 送出到完成 | 2.58 | 11.57–11.59 |
| FFN 上投影 | 7.50–7.52 | 7.08–7.10 |
| GELU＋bias | 1.20–1.23 | 1.14–1.17 |
| FFN 下投影＋殘差 | 7.76–7.80 | 7.80–7.85 |

Cascade 的四層 attention 主機打包約 **0.88–0.90 ms**、輸入同步 **0.80 ms**、回讀 **0.16 ms**、解包 **0.49 ms**。停掉 BFP 投影後，用最後一層相同 QKV 連續派送，cascade 的派送到完成約 **3.43 ms／層**，而交替跑時四層合計約 **20.8 ms**。另一側的輸出投影 NPU 區間則比 CPU attention 組多約 **9 ms／四層**。這些量測包含提交、排程及等待，不能當成純硬體時間或直接算出上下文切換成本。

**先測全八欄的 cascade／BFP warm switch。** 目前在兩套 NPU 工作交替時看到的額外等待，比 QKV 打包本身大；先保留相同核心、投影和八欄寬度做共用上下文對照。這一輪不改正式推論路徑；第 3 層（四層連跑輸出）對 FP32 參考的相對 L2 是 CPU **1.845%**、cascade **1.873%**，只供診斷。

```sh
cmake --build "$BENCH_BUILD" --target encoder_block
sh bench/run_encoder_block.sh "$GUFO_PORTABLE_DIR" "$BENCH_BUILD/encoder_block" \
  "$FOUR_LAYER_FIXTURE" 20 1 "$CASCADE_DESIGNS" 4
```

`FOUR_LAYER_FIXTURE` 由 `prepare_encoder_fixture.py --layers 4` 產生。逐階段資料與 Gufo BFP 記錄在本機 `air-cascade/cascade-stack4-{1,2}{,.bfp}.log`。

#### 歷史計畫：八欄共用上下文與 STEEL 對照

1. **優先：Gufo BFP ↔ MLIR-AIR cascade 全八欄 warm switch。** 先用同一份四層 JFK fixture 比較分離與共用上下文。保持相同權重、兩套八欄核心、1,500-key 遮罩與排版；只改上下文及切換交易。量四層總 P50／P95、雙向切換、attention 派送到完成，以及回到 BFP 後第一個 O 投影。先核對 QKV、attention 與最終輸出相同。分離上下文基準為 **61.15–61.52 ms P50／61.77–62.16 ms P95**；這不是共用版已達成的數字。若四層時間確實下降，再做同機 HTTP P50／P95 與 FLEURS WER／CER 對照。單層 L2 不作轉錄驗收門檻。
2. **候選：[STEEL（arXiv:2607.09385）§IV–V](https://arxiv.org/html/2607.09385v1#S4)。** 現有 cascade 讓每個 tile 針對一段 K/V 完成整條 attention，再合併局部結果。STEEL 把 QK、線上 softmax、PV 分給不同 AIE 核心，重疊執行；可借其 K/V 廣播、MemTile DMA 排版及各段等待量測。代價是中間權重需跨核心搬運，且多個消費者共用廣播時，最慢的一段可能阻塞其他段。論文的 causal mask 排程收益不能套用到 Whisper encoder；省電與對較舊基準的倍率也不是對我們現有 cascade 的延遲預測。先不移植整套 STEEL；若共用上下文後 attention 本身仍是瓶頸，再以同一份 1,500-key 非因果 QKV，比較三段流水線和現有 cascade 的 P50／P95、各段等待及 MemTile 流量。

#### 八欄 cascade warm switch：切換完成，輸出比對未過

使用相同的 Gufo BFP 投影、cascade 核心與 1,500-key 遮罩。從同一次 AIR 建置保留的 `npu.air.mlir` 重新產生映像、配置交易及指令；重編出的 cascade 指令與獨立建置逐位元相同。FastFlowLM v1.0.16 的 launchlib 只用於建置交易；在建置用副本中辨識 AIE2P `Accumulator_Control`（`0x36060`，cascade 收發選擇）的編譯器寫入。沒有改用 FastFlowLM runtime。

分離上下文控制組，四層各暖機後量兩輪各 20 次，P50 為 **61.33／61.40 ms**，P95 為 **62.22／61.99 ms**。共用上下文完成雙向切換、通過帶非零 padding 的遮罩檢查，且第一層 QKV 逐值相同；**attention 卻在第 0 層出現差異**，兩次重啟的首次差異位置也不同。另試 cold、清除 core data memory 及 launchlib DMA flush；都沒通過輸出比對。舊自製 attention 的 warm switch 對照仍逐值相同。共用 cascade 尚無有效效能數字，不接進正式轉錄。

重跑時先以原本的 rebase 核心建 `build_encoder_cascade.py ... --valid-keys 1500 --work-dir "$AIR_WORK"`；`AIR_WORK` 須是新目錄。再執行：

```sh
sh bench/build_encoder_warm.sh "$GUFO_SOURCE_DIR" "$FLM_SOURCE_DIR" \
  "$IRON_VENV" "$XCLBINUTIL" "$WARM_BUNDLE" "$AIR_WORK" "$AIR_VENV"
cmake --build "$BENCH_BUILD" --target encoder_block_warm
sh bench/run_encoder_block.sh "$GUFO_PORTABLE_DIR" "$BENCH_BUILD/encoder_block_warm" \
  "$FOUR_LAYER_FIXTURE" 20 1 "$WARM_BUNDLE" 4 split
```

去掉 `split` 執行共用路徑；探針先逐層比對 QKV、attention 與層輸出，不相同就拒絕報速度。原始紀錄位於本機 `cascade-warm/{clean-build,final-split-*,final-warm-*,final-legacy}.log`。

#### Shim DMA 完成等待：消除編譯警告，未修復 warm switch

`bench/cascade_dma_drain.py` 讓這版 AIR 排程的 96 個 shim DMA 任務全部產生完成訊號，依實體通道的啟動順序等待，再釋放描述符。原先只有 40 次明確等待。重新編譯後，關於未證明完成就重用描述符的警告從 32 條降為 0；attention 執行指令改變，雙向切換交易逐位元不變。重跑時把改寫後的 MLIR 存成新工作目錄的 `air_project/npu.air.mlir`，複製原本的 `attn_npu2.o` 到該目錄，再以該目錄作為上例的 `AIR_WORK`。

四層 JFK、每輪 20 次，順序為分離 → 共用 → 共用 → 分離。分離版為 **61.58／61.68 ms P50、62.56／62.26 ms P95**，四層相對 L2 與原版相同至列印精度。共用版仍在第 0 層 attention 不一致，同一元素在兩輪分別是 `0.014526`、`0.005554`，分離版是 `0.007019`；差異仍在 QKV 產生之後。這組對照顯示缺少 shim 完成等待不是唯一原因；不能從消除這項警告推論其他硬體狀態已正確重設。

不採用完成等待版或共用版作正式路徑。紀錄：本機 `cascade-warm/drain-{build,split-*,warm-*}.log`。

#### 固定 QKV：第一次切入就出錯，不必先執行 BFP

從 JFK fixture 的 encoder 輸入取三種列位移，作為非均勻且固定的 Q/K/V，不使用 BFP 投影輸出。每個程序先確認獨立 cascade 連跑兩次逐值相同，再用共用上下文跑三次。原始與補完 DMA 等待兩套資產，各做兩輪、每輪涵蓋三種切換：

| `encoder_block_warm` 模式 | 共用上下文的前置操作 | 相對 L2 範圍（兩套資產） |
| --- | --- | ---: |
| `first` | 載入 BFP 映像後第一次切入 cascade，不執行 BFP | 11.19%–25.18% |
| `roundtrip` | 切入 cascade 並跑遮罩檢查，切回 BFP，未執行 BFP 就再次切入 cascade | 10.93%–20.17% |
| `after-bfp` | 先確認真實 BFP QKV 投影完成，再第一次切入 cascade；不使用該次投影輸出 | 12.31%–24.04% |

12 個程序、36 次共用派送全部與分離版不一致。這是固定輸入的 attention 張量差異，不是轉錄錯誤率。**可排除 BFP 運算或多次往返才觸發；問題第一次用 BFP 映像的上下文載入 cascade 就會發生。** 目前仍未分離「手動套用的 cascade 配置交易」和「BFP 映像或上下文本身」；下一個鑑別對照是在 cascade 自己的上下文重播它的配置交易，而不執行 BFP。正式路徑不變。

重跑：沿用前節命令，最後三個參數改成 `"$WARM_BUNDLE" 1 first`（或 `roundtrip`、`after-bfp`），並把迭代數改為 `3`。輸出 `fixed_qkv` 比對結果，不報效能；有差異時返回 `1`。紀錄：本機 `cascade-warm/fixed-{clean,drain}-*.log`。

#### 原生 cascade 上下文重播：相同切換交易可保持逐值一致

`native-replay` 不載入 BFP；先在 cascade 自己的映像和緩衝區上比對兩次固定 QKV，再在同一上下文提交與 `first` 相同的 `to_attn.txn`。原始與補完 DMA 等待的資產各重開兩次，每次檢查三次：**12 次全部逐值一致**。交錯跑的 `first` 控制組則 **6 次都有差異**，相對 L2 為 17.78%–20.54%。

兩個 xclbin 的 kernel XML 完全相同，分割區宣告皆為從欄 0 起的八欄；啟動時載入的 PDI 內容不同（BFP 114,192 bytes；cascade 433,312 bytes）。因此同一份交易能在已由 cascade 初始化的上下文重播，卻不足以讓 BFP 初始狀態得到等效結果；這還不能定位遺漏了哪一步初始化。

不把 warm switch 接進正式路徑。修到逐值一致後，四層 P50 和 P95 都至少下降 10% 才排端到端驗收。使用前節命令，模式改成 `native-replay`。紀錄：本機 `cascade-warm/replay-{clean,drain}-*.log`。

#### 啟動配置對照：補齊 24 個鎖初值仍無法修復，封存 warm switch

`bench/cascade_boot_compare.py` 依 PDI 建置順序讀取編譯器輸出的 `elfs`、`init`、`enable` CDO，套用 `to_attn.txn` 的寫入，再與 cascade 原生 CDO 的最終值比對。對 BFP 初始配置重播時，cascade 明確寫入的 102,648 個位址中，有 24 個不同：八欄各自第 3–5 列的核心 lock #4 是 `2`，而 cascade CDO 寫入 `0`。Cascade 在這 24 個 tile 沒有宣告 lock #4，交易產生器略過了這些未使用鎖的零值。

探針的 `--lock-replay-output` 只接受這組已確認的差異，將相同的 24 筆清零寫入插在核心解除重設之前。靜態比對變為 **0／102,648**，但同一份固定 QKV 真機結果仍是：原生上下文重播 **6／6 逐值一致**；BFP 上下文首次切入或先執行 BFP 後切入 **9／9 不一致**（相對 L2 **9.80%–21.87%**）。這個靜態比對只涵蓋 cascade CDO 寫過的位址，不等於硬體狀態快照；未比較僅由 BFP 寫入的位址，也無法證明重設及 DMA 啟動順序等效。

重跑時以 BFP 與 cascade 的編譯器 CDO 目錄和原始 `switch/to_attn.txn` 為輸入，使用 `--lock-replay-output` 把新交易寫到另一個 bundle；其他映像、指令及 `to_mm.txn` 不變。用 `native-replay`、`first` 和 `after-bfp` 比對。原始紀錄：本機 `cascade-warm/boot-diff.log` 與 `cascade-warm/lock-replay-vHkL/`。**階段結論：封存全八欄 warm switch，保留分離上下文；目前沒有可報的效能收益。**

#### NPU 加速對照：保留分離上下文，不占用 iGPU

1. **優先隔離 attention 後的輸出投影等待。** 用同一份已算好的 attention 張量與同一個 Gufo BFP `O` 投影，比較連跑 BFP 與 cascade 完成後立刻派送；各自拆開打包、提交、等待和解包，也分開看第一次及後續 BFP 派送。現有四層 `O` 投影送出到完成約 11.6 ms，CPU attention 對照約 2.6 ms；差額不是已確認的切換成本。先找出可改善的區段，不重開共用上下文。
2. **短檔的 NPU encoder 長度分桶。** 先做一個 15 秒／750 列的全八欄探針，讓 BFP 投影和 cascade 都少算列；不是只在仍執行 1,500 列的核心多加遮罩。保留 30 秒原路徑作對照。縮窗不是等價轉換，只有固定音檔端到端 P50／P95 下降、雙語 FLEURS 與窗尾／時間戳不退才採用。
3. **STEEL 只借排程，不整套移植。** 若獨立 cascade 的瓶頸是搬運或等待，先試 K/V 廣播、雙緩衝及搬運與運算重疊，維持 1,500-key 非因果 attention 與現有精度；用固定真實 QKV 對照原核心，再接四層。若瓶頸仍在 BFP 和 cascade 交替派送，這項延後。

以現有 `cascade + CPU decoder` 為基準，不把整個 decoder 搬回 NPU 當近期目標。最終量單跑與 iGPU LLM 共跑的 ASR P50／P95，並同時記錄 LLM 首字時間與生成速率。

#### Gufo BFP 輸出投影：差額只出現在 cascade 後第一次等待

第 0 層 JFK 的 attention 與 `O` 投影輸出逐值相同。使用同一份已保存的 attention 張量和權重，兩輪各 24 次。P50／P95（ms）：

| O 投影前置狀態 | 提交，第 1／2 輪 | 等待，第 1／2 輪 |
| --- | --- | --- |
| 連續 BFP | 0.009／0.016、0.006／0.018 | 0.473／0.485、0.472／0.482 |
| Cascade 後首次 | 0.010／0.017、0.008／0.033 | 2.889／2.949、2.892／2.932 |
| Cascade 後第二次 | 0.006／0.027、0.007／0.018 | 0.475／0.501、0.475／0.487 |

多出的約 **2.42 ms** 已定位到主機 `Wait()` 區間，不在 `Start()` 提交、打包或解包。這不能區分韌體排程與硬體重新啟用，不把這段全算成切換成本。用 `encoder_block_warm FIXTURE 24 1 WARM_BUNDLE 1 projection` 重跑；此模式不提交任何切換交易。紀錄：本機 `cascade-warm/o-projection-{1,2}.{out,err}`。

#### 15 秒 cascade 探針：750 有效列、768 實體列

用 `build_encoder_cascade.py --valid-keys 750` 建全八欄映像，沿用和全窗相同的 `rebase` 核心。短版使用 750 列 BFP 投影及 750 列 decoder cross-K/V；音訊前端仍補到固定的 1,500 個 mel frames。`cascade.rows` 讓短窗載入前先檢查緩衝區 ABI；真機確認多放一個 padding key、漏掉最後一個有效 key 都會被拒。

用 `prepare_short_encoder_fixture.py` 產生等長 FP32 參考，JFK 四層各兩輪、20 次。全窗 P50／P95 為 **69.63–70.20／70.94–71.98 ms**，短窗為 **42.84–42.89／44.42–45.78 ms**，P50 約 **1.63×**。短窗第 4 層相對同窗 FP32 的 L2 為 **1.650%**；兩種 FP32 視窗本身的共同前綴差 **4.159%**，不能把縮窗當成等價改寫。

正式預設不變。實驗選項 `--whisper-cascade-short-designs` 要和 `--whisper-encoder-attention cascade --whisper-cpu-decoder` 一起使用；只在整段錄音的 log-mel 不超過 1,500 frames 時用短窗，較長錄音從頭到尾沿用原窗與原時間戳策略。用 15.00／15.01 秒真機 HTTP 驗證兩邊選到預期映像。固定版與短窗版同時開兩個服務一度超過 NPU context 容量，因此分別啟動，不能把下表稱為逐請求配對。

| JFK 11 秒，每組去掉暖機後各 5 次 | 全窗 ASR P50／P95 | 短窗 ASR P50／P95 | 全窗 → 短窗的 LLM TTFT／生成速率（中位數） |
| --- | ---: | ---: | --- |
| 單跑 | 604.19／608.08 ms | 433.35／436.64 ms | — |
| Vulkan Qwen3-4B prefill 共跑 | 805.30／809.46 ms | 497.42／502.08 ms | 522.10 → 524.59 ms；70.50 → 72.80 token/s |
| Vulkan Qwen3-4B decode 共跑 | 944.01／948.81 ms | 665.97／671.25 ms | 486.54 → 486.41 ms；67.02 → 69.40 token/s |

JFK、30 秒與 41.86 秒測例的文字及時間戳皆與全窗相同，後兩檔使用原窗。基準使用 `compare_cascade_windows.py`，依服務提供 `--fixed` 或 `--short`；加 `--llm` 會另跑有重疊證據的 prefill／decode 與 LLM 獨跑對照。原始記錄：本機 `short-window/{stack-*,http-*,coload-*}`。

**雙語 FLEURS：短窗不通過品質門檻。** 不開時間戳，對照既有全窗預測的同一份固定測試集。英文 350 筆（319 筆用短窗），WER **6.742% → 6.704%**；華語 349 筆（275 筆用短窗），CER **7.899% → 10.876%（+2.977 個百分點）**，統一繁簡後 **7.843% → 10.772%（+2.929 個百分點）**。兩筆華語錄音（ID `1794`、`1813`）合計多出 350 次字元編輯，約占華語淨增錯誤的 94%。另外重跑這兩筆 HTTP：短窗都標記 `incomplete`，全窗都正常完成，沒有重現長輸出。短窗保留為實驗選項，不作預設或品質合格路徑。下次可先驗證「短窗未完成才以全窗重跑」，再重跑全量品質及尾端延遲；本輪未啟用重試。原始記錄：本機 `short-window/{quality*,outlier-*}`。

#### STEEL 式 MemTile 雙緩衝：單算子略快，四層未改善

`cascade_steel_overlap.py` 只讓 1,500-key cascade 的 Q/K、V 搬運在 L2 記憶體 tile 使用雙緩衝，保持 L1、算術核心、遮罩及 shim 指令不變。編譯結果確認 DMA 會在兩組緩衝區交替，MemTile DMA 描述符從 48 增至 80；不是整套 STEEL 移植。

| 固定 JFK，兩輪各 20 次 | 單緩衝 | L2 雙緩衝 |
| --- | ---: | ---: |
| 獨立 attention 派送 P50（ms） | 3.503／3.488 | 3.436／3.460 |
| 四層總 P50（ms） | 61.248／61.022 | 61.335／61.231 |
| 四層總 P95（ms） | 62.066／61.599 | 61.615／61.916 |

兩組獨立探針均通過遮罩檢查、相對 L2 都是 **0.68295%**。四層依 ABBA 順序量測；末層對參考的 L2／cosine 相同至列印精度，不代表逐值相同。雙緩衝沒有降低四層 P50，P95 也沒有一致改善，不採用。重跑時用相同 `--kernel-source` 和原本 `build_encoder_cascade.py` 的 1,500-key 映像作對照。原始記錄：本機 `steel-overlap/`。
