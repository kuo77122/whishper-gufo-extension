# Whisper Turbo：Strix Halo XDNA2 診斷（Phase 0–3）

這輪只改診斷工具。正式模型、權重、1,500 列視窗、遮罩、decoder 政策與預設均未修改。FastFlowLM 只作技術與效能對照，不載入到 Gufo。文中區分**觀測**（直接記錄）、**推導**（從記錄或程式算得）、**假說**（未分離驗證）、**實驗驗證**（有對照）。

## Phase 0：凍結基準與執行路徑

**實驗驗證：目前 HIP 端到端基準是約 205 ms CLI／208 ms HTTP，不是 159 ms。** 對同一份 11 秒 JFK、英文、原生時間戳、warm greedy、完整 1,500 列做兩個 CLI 區塊（NPU→HIP、HIP→NPU）。每區塊每路徑載入一次、暖機 3 次、量 20 次；載入不計入。CLI 兩路的文字、段落時間戳和 28 個輸出 token 一致。HTTP 在同一 port 逐一重起服務，暖機 2 次、量 16 次；不是同輪交替。兩輪 CLI 的完整命令、權重和映像 SHA-256、逐筆數據都由 `xdna2_baseline.py` 保存。

| 路徑 | JFK CLI P50／P95（ms），兩輪 | Encoder／含 cross-K/V 的 decoder P50（ms） | JFK HTTP P50／P95（ms） |
| --- | --- | --- | --- |
| Gufo NPU cascade＋CPU decoder | 602.58／604.86、602.79／604.93 | 494.70–495.26／105.94–106.66 | 605.59／610.67 |
| Gufo 純 HIP | 204.80／220.04、205.85／206.43 | 148.48–148.89／55.24–55.70 | 207.68／208.61 |

第一區塊 HIP 有一筆 691.05 ms（encoder 634.28 ms），未排除；第二區塊沒有同樣尖峰。159 ms 沒有找到可比的原始記錄；目前 encoder 148–149 ms 加上 decoder 55–56 ms 就超過 159 ms。不能推定 159 ms 是少了哪個階段。M4 改用同口徑約 **208 ms HTTP P50** 作參考，M3 仍約 **149 ms encoder P50**。新跑的 FastFlowLM v1.0.16 已找到本機 Q4NX 權重，但服務啟動時嘗試鎖定 1,465 MB；本工作階段 memlock 的 soft/hard limit 都是 8,192 KiB，NPU 映射以 `EAGAIN` 失敗。既有同機 FastFlowLM JFK 約 **1,202 ms HTTP P50** 可作歷史對照，不是這次的同場比較。未改系統限制或猜測 1.0.17 的成績。

**觀測：** Ryzen AI MAX+ 395、32 個邏輯 CPU、Linux `7.3.11-300.fc45.x86_64`、驅動 `amdxdna`、韌體 `1.1.2.65`、PCI `1022:17f0` rev `11`。Gufo v0.45.0 可攜版載入 XRT 2.26 套件（其中 core SONAME 為 2.27.0），驅動 plugin 2.26.0。AIR wheel `0.0.1.2026122804+4dbd31a.no.rtti`、MLIR-AIE `1.5.1.dev94+g8433b9a`、Peano `23.0.0+124df958`。HIP `gfx1151` SDK `.info/version` 為 `10.1.0`，其 HIP 標頭為 `7.16.26385`，AMD clang `24.0.0git`（`d6f6cb691863e9258034ab48c1dfce21689d5606`）。此次韌體沒有更動。

`xdna2_telemetry.c` 透過核心 UAPI 讀取設備，不設定時脈或功耗模式。回報 `configured_power_mode=0`（default/DPM）、MP-NPU/H 時脈 metadata 約 **1,267／1,810 MHz**；這不是單次 dispatch 的時脈。陣列有 **8 欄 × 6 列**，包括 4 列 compute、1 列 MemTile、1 列 shim。這個核心沒有公開逐 kernel NPU 能量計；`Total Power` 是瞬時裝置回報且有其他全域 context，不能拿它算本請求的能量或有效頻寬。

**觀測（程式與映像）：** `Program::Load` 註冊每份 xclbin 並各自建立 `xrt::hw_context(device, uuid)`。Cascade 與 BFP 不共用同一個 context；`BfpGemm::Open` 還會載入獨立的 `bfpgemm_s.xclbin`（128 列 band，主版 512 列 band）。兩個 BFP 版本與 cascade 各宣告從第 0 欄起的 8 欄；主 BFP 與 cascade 的圖各有 32 個 compute core，但 PDI 不同。量測用 full cascade 從 MLIR-AIR 的 `rebase` 圖產生自己的 PDI 與獨立 `cascade.insts`，不是 FastFlowLM 的 xclbin／ELF。Gufo BFP 用同版 Gufo 映像、派送 shim 與每種 shape 的指令 BO。全裝置 context 數在 NPU HTTP 服務啟動前後由 9 增到 14，HIP 服務為 9；這個全域快照不是單筆 context 切換的證明。

**觀測（資料所有權）：** BFP 權重 arena、輸入 A、輸出 C 和指令 BO 跨層重用。Gufo 透過 XRT 映射 BO；同步用明確範圍，實體 DMA 流量不能由 API 的 byte 數直接推出。BFP 把 QKV 解包成主機 FP32，主機加 bias，cascade 再拆成 Q/K/V 並轉 BF16（每個 BO 為 `[1536,1280]`，遮罩 1,500–1,535，20 heads × 64），同步至裝置。Cascade 的 BF16 輸出同步回主機、展開 FP32，再進 BFP `O` 打包。BFP 投影使用 BFP16；HIP 同樣保留 1,500 個有效位置，encoder BF16 GEMM／FP32 累積，decoder W8A32；Gufo NPU 路徑是 BFP cross-K/V 預算與 CPU VNNI 解碼。時序和權重來源可比，GEMM 數值格式與算子邊界不是完全相同。

**推導：** 主線性投影與 QK/PV 合約 2.256 TFLOP／32 層（邏輯 dense FLOP，MAC 算 2），以舊的 499.3 ms encoder wall 除得 **4.52 TFLOP/s**；包含等待的端到端有效值，不是 AIE 算力計數器，也不包括所有 softmax、卷積與轉換 FLOP。

### 重跑 L3

下列用相同的 Gufo build 與模型目錄；除程式本身跑硬體以外，先 `flock` 隔開其他診斷。歷史與本次測試皆不改 NPU power mode。若要比較 FastFlowLM，另起它自己的服務，使用相同 WAV、英文與 `verbose_json`，不能把 Q4NX 和本案的權重格式說成相同。

```sh
cc -O2 -std=c11 -Wall -Wextra -Werror bench/xdna2_telemetry.c -o xdna2_telemetry
./xdna2_telemetry /dev/accel/accel0
flock /tmp/gufo-whisper-npu-probes.lock python3 bench/xdna2_baseline.py \
  --npu-gufo "$NPU_GUFO" --hip-gufo "$HIP_GUFO" --portable "$GUFO_PORTABLE_DIR" \
  --hip-sdk "$ROCM_SDK" --model "$MODEL" --cascade "$CASCADE" \
  --out "$NEW_BASELINE_DIR" "$JFK_WAV"
python3 bench/xdna2_http.py npu "$TRANSCRIPTIONS_URL" "$JFK_WAV" "$NEW_HTTP_JSONL"
```

現有雙語 FLEURS 全窗結果見 [可行性紀錄](whisper-npu-feasibility.md)。這輪另外用已保存參考原文的 TTS 合成中文→英文→中文及日文→英文→日文，兩路各 6 次輸出可重複。中文混語兩路同樣錯轉為拉丁拼音；日文混語兩路都有錯轉、且文字不完全相同。**這不是 code-switch 準確率合格證據**，說明採用任何優化前需要人聲混語集與固定參考。未刪除品質較差的測例。

同一音檔各暖機一次、再跑三次的 `/usr/bin/time` 峰值 process RSS：NPU 約 **1,920 MiB**、HIP 約 **690 MiB**，含載入峰值、不等於裝置記憶體或 UMA 實體用量。沒有可歸因的每請求能量數字。

## Phase 1：隔離 Gufo BFP GEMM

**實驗驗證：** 同一常駐 BFP context、同一份真實第 0 層權重與各算子邊界輸入，FP32 SGEMM 作數值對照。每 shape、每種 caller buffer 條件、有／無插樁各 42 筆，共 840 筆。重用與輪替 caller 地址皆與同 shape 的 BFP 基準逐位元相同。兩條件都沿用 Gufo 的常駐 BO／權重；沒有把輪替 caller 的地址誤當成「新 BO」。另用無插樁數據作 wall time 速度基準。

| GEMM（M×K×N） | 重用 wall：P50／P95／σ，µs | 輪替 caller：P50／P95／σ，µs | FP32 相對 L2 | 邏輯／實行補齊 wall，TOPS | 實行補齊 `Start+Wait`，TOPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q 1500×1280×1280 | 996／1085／55 | 1041／1101／39 | 0.426% | 4.89／7.21 | 14.37 |
| QKV 1500×1280×3840 | 1958／2089／95 | 2003／2083／77 | 0.476% | 7.52／9.85 | 22.35 |
| O 1500×1280×1280 | 966／1061／50 | 1022／1064／27 | 0.612% | 5.00／7.37 | 14.77 |
| FFN up 1500×1280×5120 | 2431／2628／119 | 2598／2663／53 | 0.323% | 7.77／9.55 | 23.71 |
| FFN down 1500×5120×1280 | 2523／2650／72 | 2625／2728／72 | 1.651% | 7.79／9.57 | 20.44 |

**推導：** 每次皆三組 512 列 band（M=1536）。Q/O/FFN down 的分配欄寬是 N=2048，但依派送 `tiles,t1,t2,t3`，含 dummy 運算的等效實行寬度為 1536，其餘 tile 只搬資料；QKV/FFN up 則是 4096／5120。除 FFN down 的 K=5120 外，補齊 K=1536。每形狀邏輯／實行 Gop 分別為 **4.915／7.248、14.746／19.327、4.915／7.248、19.661／24.159、19.661／24.159**（MAC 算 2）。依派送計出的實行量不是硬體計數器；`Start+Wait` 還包含主機提交與等待，不等於裝置 kernel cycles。

**觀測：** 常駐組插樁 P50（µs）如下。輸入 BO 同步和指令組裝已包含在 pack，不要重複相加；輸出 BO 同步另記工作執行緒時間總和，不是階段牆鐘。原始記錄含觸及 byte 數，不能用作實體 DMA 頻寬。

| GEMM | pack | 其中輸入 BO sync | 其中指令組裝＋sync | submit | wait | unpack |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q | 328 | 47 | 4 | 15 | 489 | 190 |
| QKV | 384 | 60 | 7 | 23 | 840 | 688 |
| O | 308 | 48 | 4 | 14 | 476 | 179 |
| FFN up | 397 | 61 | 6 | 20 | 999 | 1177 |
| FFN down | 1222 | 122 | 5 | 19 | 1162 | 218 |

**結論：** 目前這些形狀的**完整常駐呼叫**是 4.9–7.8 邏輯 TOPS，補齊後 7.2–9.9；但僅看提交到完成，補齊有效量已達 14.4–23.7 TOPS。不能把約 10 TOPS 當成 BFP 算術核心的硬體上限，也不能把社群 30 TOPS 當作本形狀的保證。FFN up 的 unpack、FFN down 的 pack，都比分別的 wait 長。沒有逐次裝置 cycles、實體 DMA 頻寬或 tile 利用率。BO 是 Gufo 所有，公開介面沒有這個 shape 的每次新建 BO 對照；測試未將 host-buffer 比對冒充成那項實驗。

重跑用 `WHISPER_BENCH_ENCODER_CONTEXT=ON` 建 `xdna2_gemm_roofline`，呼叫 `FIXTURE CASCADE_DESIGN LP64_BLAS 42 1 profile` 與 `FIXTURE CASCADE_DESIGN LP64_BLAS 42 1 wall`；以前述 `bench/run_encoder_block.sh` 載入 Gufo runtime。保存合併的 stdout/stderr，再用 `python3 bench/xdna2_gemm_stats.py PROFILE_LOG WALL_LOG`。診斷 patch 只套用到 CMake 建置用副本。

## Phase 2：雙向派送與 32 層歸因

兩個種子，每種序列每輪 24 次，A 與 B 固定權重／形狀並逐值檢查；所有 **2,112 次派送**與各自同輸入基準逐位元相同。下表的 A 是主機 `Start()+Wait()`；B 使用儀表拆開後的 `Wait()`，兩者都不是硬體執行時間。

| ID | 對照 | 結果 |
| --- | --- | --- |
| S01 | B→B→B→B | B 穩態等待約 0.47–0.48 ms；P95 約 0.48–0.50 ms。 |
| S02 | A→A→A→A | A 穩態約 3.42–3.43 ms；P95 約 3.44–3.48 ms。 |
| S03 | A→B→A→B，並反向開頭 | 首筆 B 約 2.87–2.90 ms；首筆 A 約 5.19–5.21 ms。兩向都受影響。 |
| S04 | A→B→B→B | B 從 2.89–2.90 ms 回到下一筆約 0.48 ms。 |
| S05 | B→A→A→A | A 從 5.19–5.20 ms 回到下一筆約 3.42–3.43 ms。 |
| S06 | A→延遲→B | 延遲 0、0.25、1、3、10、50 ms，B 的 P50 仍為 2.89–2.92 ms。 |
| S07 | 保留配置的空 A→空 B | 未取得兩個等價的最小可執行程式；沒有用空 no-op 假冒配置成本。 |
| S08 | 固定／輪替 BO | 同一 A context 內換成另一組 BO，差額未穩定消失。Gufo BFP 未公開跨算子 BO 共用，沒有執行真正的跨 A/B 共用 BO。 |
| S09 | 同／異 context | 同 context 的原生 A 重播 **9/9** 正確；BFP context 切入 A **27/27** 不一致（相對 L2 12.95%–22.95%），拒絕報速度。 |

**實驗驗證：** 50 ms 無派送等待仍不能消除差額，且替換 A 端 BO 也不能重現改善。這削弱「只是等待自然結束的一小段工作」與「只是單一 A BO 位址」兩種解釋；不排除需後續交易才推進的 DMA／鎖狀態、context 重新啟用或韌體排程，不能把 wait 差直接命名為硬體 context switch 時間。沒有量到 context 事件或執行周期的因果分界。

**32 層實驗驗證：** 在專用探針上重播每層同一份 attention 輸出的 `O` 投影；三輪所有重播都與該層原始結果逐位元一致，最終輸出也與未插入重播的同後端控制一致。三輪均 32/32 層有差隔，首次減第二次的中位數 **2.409–2.417 ms**，逐層加總 **76.90–77.19 ms**。該 FP32 fixture 在目前版本的相對 L2 約 24.7%–24.9%，不能用這個探針宣稱絕對精度達標；診斷二進位沒有降低一般 `encoder_block` 的原門檻。

**生產路徑旁證：** 另用未修改的 CLI，Cascade→CPU→CPU→Cascade，兩組 JFK 文字與時間戳相同。各有 134 次 BFP 呼叫（2 次卷積、32×4 個投影、4 次 decoder cross-K/V）。逐層比較兩組 O `Start+Wait`，32/32 層都增加，中位數 **2.244 ms**、範圍 **2.173–2.287 ms**，逐層加總 **71.69 ms**。兩組 attention 輸出不保證相同；此處不當作等量的可回收時間。Cascade CLI 的 cross-K/V 四次 BFP 合計約 **6.98 ms**（0.63 打包＋5.13 提交等待＋1.23 解包，不含後續主機 bias／CPU decoder）；卷積兩次 BFP 合計約 **5.09 ms**（不含 im2col、bias、GELU、位置編碼）。

重跑用 `xdna2_switch_matrix FIXTURE CASCADE_DIR 24 SEED`、`xdna2_switch_stack FIXTURE 3 1 CASCADE_DIR 32`，及 `xdna2_switch_summary.py` 聚合。生產側 `GUFO_NPU_PROFILE=1` 的每筆 `request.json`／`profile.log` 致命錯誤與精度標誌另存；`xdna2_profile_layers.py --csv NEW_CSV RUN_DIRECTORIES...` 會拒絕非 1,500 列、缺少呼叫或轉錄變動的請求。

## Phase 3：attention 搬運與硬體事件

**推導（實際編譯 IR，非硬體計數器）：** `xdna2_static_dma.py` 解析 1,500-key rebase 映像的 `npu.air.mlir`。Shim runtime sequence 內兩層迴圈 `10×2`，每次迴圈 96 筆 descriptor。以下是發出的有效載荷，不等於實際 LPDDR 交易：重用、競爭、burst、等待與讀取合併都可能改變實際流量。主機 XRT sync 的 BO 大小共 **15 MiB／層**，是另一個邊界，不與 shim 表相加。

| 張量 | 每層 shim 編譯排程 | 整個補齊張量的倍數 |
| --- | ---: | ---: |
| Q | 15.00 MiB | 4× |
| K | 22.50 MiB | 6× |
| V | 22.50 MiB | 6× |
| O | 3.75 MiB | 1× |
| 合計 | **63.75 MiB／層，約 1.99 GiB／32 層** | |

補齊 36 個位置，在 dense QK/PV 中是約 **4.86%** 的理論矩形運算額外量，不是量到的 tail 延遲。現在 host attention pack 約 0.22–0.24 ms／層、輸入 BO sync 約 0.19–0.20 ms／層、unpack 約 0.12 ms／層；與 1.76–1.78 ms 的雙向對照中的 A 端差額不是同一段。

**實驗驗證（真機 trace）：** 使用 MLIR-AIE `8433b9a` 的程式直接在已對齊全八欄的 AIR IR 加 trace overlay；AIR 自動 trace 路徑會產生越界欄索引 8，未用其失敗結果推論硬體。由 shim `(3,0)` 的 S2MM1 收到專用 8 MiB BO。core、memory、DMA 三種 profile 各取一次原生派送和一次在 BFP QKV 後派送；attention 固定同一份 Q/K/V，不使用前置 BFP 的輸出。各 overlay 保持 32 份 core ELF hash 與原有 96 條邏輯資料流一致，六次皆與各自未插樁對照的 **1,920,000 個有效 BF16 元素逐位元相同**；Q/K/V 讀回未變、實體 1,536 列。兩組保留於各自檔案中，插樁的是診斷而非效能基準。

| 模組 | 原生／BFP 後觀測到的事件 |
| --- | --- |
| Core `(3,5)` | vector 起始轉換 **436,030／442,316**、memory stall 起始 **82,533／84,533**；cascade stall **116／118**；有 lock stall、acquire、release。已設 core `STREAM_STALL`，兩份都未解碼出該事件；不能據此聲稱其週期數為零。 |
| Core `(3,5)` 資料記憶體 | SRAM bank 0／1 衝突起始 **46,800／47,520**，兩種前置條件均相同；S2MM0／1 BD 完成 **600／360**，兩邊相同。 |
| MemTile `(3,1)` | DMA MM2S0 stream 有 running 和 stalled，stalled 起始 **402／406**；也看到 bank 0 衝突、DMA lock stall、MM2S／S2MM 完成。此樣本不夠定位是哪個 consumer 限制速度。 |
| Shim `(3,0)` | Q/K MM2S0、V MM2S1、O S2MM0 BD 完成 **120／60／60**，兩邊相同，吻合此欄的靜態排程。 |

**限制：** 數字是已解碼的事件轉換，不是指令總數或 stall cycles。取樣了指定模組，沒有全陣列功耗／利用率、實際 LPDDR 頻寬、DMA 引擎完整 busy 時間或全部 producer/consumer 因果關係。封包表頭、來源和各 stream 單調時間驗證通過；緩衝未填滿不證明無漏事件。工具沒有校準跨模組或 host/device 起始時刻，也沒有 kernel 入口／出口或逐次硬體頻率。這些 trace 證明裝置內有 SRAM／鎖／stream 停等，但**仍不能把 Phase 2 的 2.42 ms 全歸因到 context switch，或把 host `Start+Wait` 減掉某段 trace 當純裝置運算**。下一次若要定量，先對兩個 context 各加已知的開始／結束事件，再以同一時基驗證。

原始封包、解碼組態、Perfetto 波形、編譯等價檢查和 `hardware-trace/reproduce.sh` 同封存；從原本環境重跑用 `bash hardware-trace/reproduce.sh BENCH_ASSETS_ROOT REPO_ROOT FRESH_OUTPUT_DIR BUILT_TRACE_RUNNER`。離線解碼可直接用固定版 MLIR-AIE Python 執行 `bench/xdna2_attention_trace_decode.py CAPTURE_BIN LOWERED_TRACE_MLIR --waveform-gzip OUT_JSON_GZ`。八份外部參考的可定位版本、bench 口徑與授權另見[上游參考稽核](xdna2-reference-audit.md)。

## 端到端機會排序與下一個驗證

| 順位 | 機會 | 32 層的時間規模 | 信心／複雜度／正確性風險 |
| --- | --- | --- | --- |
| 1 | 同一份獨立編譯的 QKV→attention→O 小圖；量兩向首發、保留多 context 路徑 | O 端已觀測約 **72–77 ms**；A 端隔離約 **56–57 ms**。兩端都消失的反事實上限約 **128–134 ms**，不保證相加或回收。 | 高（有差額）／高／高；既有 warm reconfiguration 27/27 不一致。 |
| 2 | 同一 BFP 格式下，減少 FFN up 解包與 down 重打包的中間暫存；先驗證逐位元再做 overlap | 兩個區段合計約 **77 ms** 毛額；若省 25%–50%，約 **19–38 ms**（假說）。 | 中（主機區段已量）／中／中，需保持 GELU、bias 及 BFP 指數捨入順序。 |
| 3 | 降低 attention K/V 重讀、比較 MemTile 分塊與 Q head→column 映射 | 假說：若穩態每層 3.42 ms 能去除 10%–25%，約 **11–27 ms**；此估計不是來自頻寬反推。 | 中低／高／中高；不能縮窗、近似 softmax 或改遮罩。 |
| 4 | CPU decoder 分項，先量 LM head 與 self/cross attention；以目前 cross-K/V 路徑作控制 | 已拆到 cross-K/V 約 **7 ms** BFP 區間；其餘約百毫秒包含 CPU、同步等，尚不能分配可信機會。 | 低（未拆完）／低至中／中，CPU decoder 保留。 |

**首選 Phase 4 實驗：** 不重用現在會產生錯值的 warm 交易；做一個**獨立編譯**的全窗單層 QKV→attention→O 小圖，先驗證 floorplan、local SRAM／MemTile BDs、輸入輸出排版與指令是否能共存，評估 8 欄共用排程與較窄 resident floorplan 的可行性。無法在不變更精度下正確、穩定及改善 P95 就停止，不擴到 32 層；接著試順位 2。先跑同實值 Q/K/V、attention 輸出、O 輸出與層輸出比對，再做兩向控制，以及長閒置後重入、其他 XDNA context 共跑、重複至少 1,000 次的輸出與 timeout 檢查。任何 L2 改進再升到 L3，與凍結 NPU 和 HIP 做 P50/P95、記憶體、轉錄與時間戳對照。下一輪品質採用前須重跑同一份英文／華語 FLEURS，另加入有人工原文的人聲華英、日英混語及近窗邊界錄音；不能用本次合成兩筆、JFK 同文或逐層重播取代。

**里程碑：** 從約 495 ms 移除量到的 O 差額，理想也僅約 **418–423 ms**；即使兩向都回收約 128–134 ms，仍約 **361–367 ms**。M1 的 **350 ms** 需要額外資料流改善；M2 的 200 ms 與 M3 的約 149 ms 尚無硬體上限證據可背書，也不能據現有常駐 GEMM wall 否決。M4 以 **208 ms HTTP** 為可比對照。對約 208 ms 的 HIP 做到端到端同速，也不只取決於 encoder：若維持約 107 ms decoder，留給 encoder 的預算只有約百毫秒。

## 重跑 L1／L2 與讀取原始資料

`CASCADE` 指向凍結的 1,500-key rebase 通用映像目錄。`CHECKPOINT` 是與 CLI 模型同源的官方模型 safetensors；`LP64_BLAS` 是用於 FP32 對照的原生 LP64 CBLAS 動態庫。`GUFO_SOURCE_DIR` 和 `GUFO_PORTABLE_DIR` 必須是配對的 v0.45.0，CMake 只把兩個診斷 patch 套在 build 內的副本。

```sh
python3 bench/prepare_encoder_fixture.py "$CHECKPOINT" "$JFK_WAV" "$FIXTURE32" --layers 32
cmake -S bench -B "$BUILD" -DGUFO_SOURCE_DIR="$GUFO_SOURCE_DIR" \
  -DGUFO_PORTABLE_DIR="$GUFO_PORTABLE_DIR" -DWHISPER_BENCH_ENCODER_CONTEXT=ON
cmake --build "$BUILD" --target xdna2_gemm_roofline xdna2_switch_matrix \
  xdna2_switch_stack xdna2_attention_trace encoder_block_warm

run_probe() {
  target=$1
  shift
  flock /tmp/gufo-whisper-npu-probes.lock sh bench/run_encoder_block.sh \
    "$GUFO_PORTABLE_DIR" "$BUILD/$target" "$@"
}

run_probe xdna2_gemm_roofline "$FIXTURE32" "$CASCADE" "$LP64_BLAS" 42 1 profile >profile.log 2>&1
run_probe xdna2_gemm_roofline "$FIXTURE32" "$CASCADE" "$LP64_BLAS" 42 1 wall >wall.log 2>&1
python3 bench/xdna2_gemm_stats.py profile.log wall.log

for seed in 101 202; do
  run_probe xdna2_switch_matrix "$FIXTURE32" "$CASCADE" 24 "$seed" \
    >"matrix-$seed.csv" 2>"matrix-$seed.err"
done
run_probe xdna2_switch_stack "$FIXTURE32" 3 1 "$CASCADE" 32 >stack.out 2>stack.err
python3 bench/xdna2_switch_summary.py matrix-101.csv matrix-202.csv --stack stack.err
python3 bench/xdna2_static_dma.py "$CASCADE_AIR_IR"
```

資料封存依目錄分開：`baseline-jfk/`（L3 CLI 原始 JSON／完整命令）、`http-*.jsonl`、`roofline/`（逐筆 L1）、`switch/`（逐筆 L1／L2、拒絕的 S09 輸出）、`production-profile-*/`（未修改 CLI 的 32 層證據）、`hardware-trace/`（原始 trace／解碼與編譯記錄）、`xclbin/`（映像的 partition/kernel metadata）及 `code-switch*/`（合成音檔、參考文字與原始轉錄）。保留判定失敗的記錄，不打包權重或 build tree。`SHA256SUMS` 可確認封存內容與本次記錄一致。
