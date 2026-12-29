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
