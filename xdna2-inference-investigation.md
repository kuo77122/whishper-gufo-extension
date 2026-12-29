# Whisper Turbo：Strix Halo XDNA2 診斷（Phase 0–3）

這輪只改診斷工具。正式模型、權重、1,500 列視窗、遮罩、decoder 政策與預設均未修改。FastFlowLM 只作技術與效能對照，不載入到 Gufo。文中區分**觀測**（直接記錄）、**推導**（從記錄或程式算得）、**假說**（未分離驗證）、**實驗驗證**（有對照）。

## Phase 0：凍結基準與執行路徑

**實驗驗證：目前 HIP 端到端基準是約 205 ms CLI／208 ms HTTP，不是 159 ms。** 對同一份 11 秒 JFK、英文、原生時間戳、warm greedy、完整 1,500 列做兩個 CLI 區塊（NPU→HIP、HIP→NPU）。每區塊每路徑載入一次、暖機 3 次、量 20 次；載入不計入。CLI 兩路的文字、段落時間戳和 28 個輸出 token 一致。HTTP 在同一 port 逐一重起服務，暖機 2 次、量 16 次；不是同輪交替。兩輪 CLI 的完整命令、權重和映像 SHA-256、逐筆數據都由 `xdna2_baseline.py` 保存。

| 路徑 | JFK CLI P50／P95（ms），兩輪 | Encoder／含 cross-K/V 的 decoder P50（ms） | JFK HTTP P50／P95（ms） |
| --- | --- | --- | --- |
| Gufo NPU cascade＋CPU decoder | 602.58／604.86、602.79／604.93 | 494.70–495.26／105.94–106.66 | 605.59／610.67 |
| Gufo 純 HIP | 204.80／220.04、205.85／206.43 | 148.48–148.89／55.24–55.70 | 207.68／208.61 |

第一區塊 HIP 有一筆 691.05 ms（encoder 634.28 ms），未排除；第二區塊沒有同樣尖峰。159 ms 沒有找到可比的原始記錄；目前 encoder 148–149 ms 加上 decoder 55–56 ms 就超過 159 ms。不能推定 159 ms 是少了哪個階段。M4 改用同口徑約 **208 ms HTTP P50** 作參考，M3 仍約 **149 ms encoder P50**。新跑的 FastFlowLM v1.0.16 已找到本機 Q4NX 權重，但服務啟動時嘗試鎖定 1,465 MB；本工作階段 memlock 的 soft/hard limit 都是 8,192 KiB，NPU 映射以 `EAGAIN` 失敗。既有同機 FastFlowLM JFK 約 **1,202 ms HTTP P50** 可作歷史對照，不是這次的同場比較。未改系統限制或猜測 1.0.17 的成績。

**觀測：** Ryzen AI MAX+ 395、32 個邏輯 CPU、Linux `7.3.11-300.fc45.x86_64`、驅動 `amdxdna`、韌體 `1.1.2.65`、PCI `1022:17f0` rev `11`。Gufo v0.45.0 可攜版載入 XRT 2.26 套件（其中 core SONAME 為 2.27.0），驅動 plugin 2.26.0。AIR wheel `0.0.1.2026122804+4dbd31a.no.rtti`、MLIR-AIE `1.5.1.dev94+g8433b9a`、Peano `23.0.0+124df958`。ROCm/HIP 使用與前次 GFX1151 profiling 相同的本機 SDK；此次 NPU 韌體沒有更動。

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
