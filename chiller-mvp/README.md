# Chiller MVP — 冰水主機資料前處理

把 `raw/` 內的 BMS CSV 轉成可稽核的 1 分鐘資料集。**原始檔永遠不覆寫。**
對應規格:`資料前處理開發規格_可重複套用版.md`

## 資料處理三原則(全流程一致)

| 原則 | 內容 |
|---|---|
| **A 分層不可逆性遞增** | `raw` 只做時間對齊、不動值;`clean` 可動值但每一處修改都有旗標可回推;下游各自決定要不要用 |
| **B 標記優先於刪除** | 只有「該讀值本身不可能成立」才清成 NaN。跨欄位的一致性違反(ΔT、壓力、揚程)**只標記、不動值** —— 不知道是哪一支感測器錯 |
| **C 補值不得以無效值為錨點** | 內插兩端必須通過所有有效性檢查 |

門檻一律**由資料推導**,`config/preprocess.yaml` 只提供上下界與覆寫入口;
程式中不得出現任何機台名稱、日期、筆數的字面值。

## 執行順序

```powershell
cd C:\Users\2603099\Desktop\AIOps\chiller-mvp
uv sync                                                # 首次或換機器時

.\.venv\Scripts\python.exe -m scripts.p1_discover_load # 1 發現點位、載入、完整性檢查
.\.venv\Scripts\python.exe -m scripts.p2_align_params  # 2 推導取樣間隔與門檻、網格對齊
.\.venv\Scripts\python.exe -m scripts.p3_state_clean   # 3 狀態標記、清洗、§7 不變量
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

每個階段的完整輸出自動存到 `outputs/logs/<script>.log`(固定檔名,每次覆寫)。

## 輸出

| 檔案 | 內容 |
|---|---|
| `data/raw_1min.parquet` | 305,277 × 21。**只做時間對齊**,值原封不動 |
| `data/p3/clean_1min.parquet` | 值層。無效值已清成 NaN、短缺值已內插 |
| `data/flags_1min.parquet` | 旗標層,73 欄。以 `timestamp` 索引 join |
| `artifacts/derived_params.json` | 推導出的取樣間隔、容差、運轉門檻、穩態門檻 |
| `artifacts/quality_report.json` | 清洗統計 + §7 不變量逐項結果 |
| `outputs/PREPROCESS_LOG.md` | **決策日誌**:為什麼這樣做、哪些是規格沒寫由我判斷的 |

檔名中的 `1min` 是推導出來的取樣間隔,不是寫死的。

### 旗標層四類

| 前綴 | 用途 |
|---|---|
| `gap.*` | 真實通訊中斷(在清洗**之前**記錄,補值不會抹掉) |
| `imputed.<欄>` / `cell_invalid.<欄>` | 逐欄追溯值層的每一次修改 |
| `<機台>.is_run / is_gap / is_transient / is_steady` | 運轉狀態 |
| `<機台>.invalid_*` / `flow_low` | §6.1 逐條清洗規則 |

## 建模前的重要提醒

**用 `<機台>.analysis_ready` 篩選,不要用 `is_steady`。** 前者額外排除了補值列與
一致性違反列。理由(規格 §6.2):補過的點是「用鄰居猜」出來的,必然看起來正常,
而異常偵測要找的正是「跟鄰居不一樣的地方」——不排除等於先把要找的東西抹掉。

其餘:

1. 依時間切分 train / validation / test,禁止隨機打散。
2. 預測 `elec_kw` 或 `thermal_kw` 時排除 `cop`(與 `thermal_kw / elec_kw` 有代數關係)。
3. scaler、補值器、特徵選擇只能在 training split 上 fit。
4. 依機台各自篩選,不要把另一台停機誤當成缺值異常。
5. `CH4.flow` 停機時有 −2.74 的零點漂移,做熱平衡驗證前需先扣除。
