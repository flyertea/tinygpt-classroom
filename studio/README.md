# 本機訓練室原始碼

學生只需開啟上層的 Train.html、Embedding.html、Attention.html、Transformer.html、Backward.html 或 Generate.html。以下檔案供希望修改網頁或模型的教師使用。

- embedding.html、embedding.css 及 embedding.js 負責詞元查表、位置相加、平面圖、向量運算及近鄰比較。權重首段是詞表大小 × 64 個 float32，其後是 48 × 64 個位置參數。六個頁面共用相同原始碼。
- page.html 和 app.js 負責編輯、繪圖、比較、抽樣及檔案操作。
- shared.js 驗證語料並連接 WebAssembly。每個 Unicode 碼位當作一個詞元，另加四個特殊詞元。
- worker.js 在背景執行緒初始化模型，分出驗證句，抽取每批 8 句，定期送出權重與損失供主頁回看。課堂慢速會在快照之間停頓，頁面用時含這段等待。
- engine.c 實作兩層因果 Transformer、反向傳播、梯度裁剪和 AdamW 更新。engine.wasm 是預先編譯的運算核心。前向傳播的權重順序與上層 model.py 一致。
- build.py 將上層 example/TinyGPT.html 的示例模型、上層 train.txt、網頁程式和運算核心嵌入同一個 HTML。

## 重建

在本目錄執行以下指令即可重建上層的 Train.html、Embedding.html、Attention.html、Transformer.html、Backward.html 及 Generate.html。這一步只需 Python 3 標準庫，請使用 UTF-8 環境。

```sh
python3 build.py
```

修改 engine.c 後，先用 Zig 0.13.0 編譯，再執行 build.py。下列檢查需要 Node.js 和上層 requirements.txt 中的 Python 套件，使用隨附的 154 詞元模型，比對起點與終點對一個句子的分數、交叉熵及梯度。

```sh
zig cc -target wasm32-freestanding -O3 -ffast-math -msimd128 -mbulk-memory -nostdlib -Wl,--no-entry -Wl,--export-dynamic -o engine.wasm engine.c
python3 check.py
python3 build.py
```


## 注意力數據

attention.js 的 captureHead 以當前模型做一次前向計算，透過 engine.c 的 inspect 讀取指定層的線性記憶體。原始點積在執行因果注意力時保留。上三角不參與模型運算，亦不會從記憶體讀取。圖表將上三角權重顯示為 0，另可在點積步驟以 Q、K 做假設計算。

在 studio 目錄執行下列指令，使用上層的 PyTorch 模型核對示例起點和終點，涵蓋兩層各四個頭的輸入、正規化、投影、分數、權重與加權輸出。最後一個參數另行檢查由頁面匯出的示例數據，只適用於原裝示例權重。

```sh
python3 check_attention.py ../example/attention-L1-H3.json
```


## 兩層 Transformer

transformer.js 的 traceForward 先對選中位置及之前的詞元執行前向計算，從 WebAssembly 複製中間向量，避免被下一次計算覆蓋。engine.c 在推論模式保存殘差相加之前的線性層輸出。拼接投影、LayerNorm 和前饋層的逐項展開使用同一組參數。Softmax 以 JavaScript 雙精度從原始分數計算。

在本目錄執行以下檢查，對比隨附示例 JSON 及 PyTorch 的 42 組數據。可另傳入用相同示例起點或終點匯出的其他前文 JSON。自訂模型需另備對應的 PyTorch 權重。

```sh
python3 check_transformer.py
```


## 反向傳播

backward.js 的 reverseStep 使用獨立 WebAssembly 實例，複製主模型權重並清空 AdamW 狀態。第 1 步之後的連續更新沿用副本的動量。engine.c 的模式 3 記錄反向傳播中間值，模式 4 以更新後的權重重新前向計算。一般訓練仍用模式 2 累加批次梯度。反向核心累加總和，介面把梯度除以實際參與損失的位置數 N，以平均損失為單位顯示。

匯出的 layers 按前向順序儲存，第 2 層位於索引 1。每層的 out、mid 和 input 是層輸出、中間殘差和輸入的損失梯度。parameters 儲存選中詞元、位置及輸出權重各一行的更新前數值、未裁剪的平均梯度 g、AdamW 動量及更新後數值。

在 studio 資料夾執行以下指令，可用 PyTorch 自動微分和獨立 AdamW 核對示例。另可傳入由原始示例的起點或第 600 步複製後匯出的紀錄。自訂語料訓練的主模型需要對應權重。跨實作的小數精度差異會在連續更新後累積。

```sh
python3 check_backward.py
```


## 文本生成

generate.js 中的 sampleTrace 接受模型分數、溫度、K、P 和一個抽樣數。它依次執行溫度調整、Top-K、Top-P 和逆累積分布抽樣。兩次篩選後都重新正規化。比較功能沿用相同的抽樣數序列，重複試驗使用獨立的亂數產生器，不消耗接寫序列。新頁面不改動模型參數或 WebAssembly 運算核心。

在 studio 目錄執行以下指令，逐步以 PyTorch 示範模型重新計算並核對匯出的機率及抽樣結果。可附上使用原始示例起點或第 600 步匯出的 JSON 路徑。自訂訓練結果需要另外提供對應權重。

```sh
python3 check_generation.py
```
