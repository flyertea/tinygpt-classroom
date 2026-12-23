# TinyGPT 中三語言模型實驗室

[**進入互動課堂**](https://flyertea.github.io/tinygpt-classroom/)　·　[粵語影片](https://flyertea.github.io/tinygpt-classroom/video/TinyGPT-HK.mp4)　·　[普通話影片](https://flyertea.github.io/tinygpt-classroom/video/TinyGPT-CN.mp4)　·　[雙語講稿和字幕](video/)　·　[35 分鐘教案](LESSON.md)

下雨天，小明出門前會帶……先讓學生猜一個字，再把「下雨天」換成「大晴天」。接下來用影片裏的四句實驗，讓學生親手改變模型的預測。

影片用實際運行的模型數值和操作畫面，配合合成旁白、繁體中文字幕及九個章節。可直接在線播放，或[下載完整教學包](https://github.com/flyertea/tinygpt-classroom/archive/refs/heads/main.zip)，解壓後打開 **index.html**。影片和六個實驗均可離線使用。離線閱讀練習時，請直接開啟資料夾中的 Markdown 檔案。

| 瀏覽器實驗 | 配套材料 |
|---|---|
| [改語料和訓練模型](https://flyertea.github.io/tinygpt-classroom/Train.html) | [課堂活動與參考](LESSON.md) |
| [詞嵌入和向量距離](https://flyertea.github.io/tinygpt-classroom/Embedding.html) | [課堂活動與參考](EMBEDDING.md) |
| [注意力與 Q、K、V](https://flyertea.github.io/tinygpt-classroom/Attention.html) | [課堂活動與參考](ATTENTION.md) |
| [完整 Transformer](https://flyertea.github.io/tinygpt-classroom/Transformer.html) | [課堂活動與參考](TRANSFORMER.md) |
| [損失和反向傳播](https://flyertea.github.io/tinygpt-classroom/Backward.html) | [課堂活動與參考](BACKWARD.md) |
| [溫度和抽樣](https://flyertea.github.io/tinygpt-classroom/Generate.html) | [課堂活動與參考](GENERATION.md) |

**直接開啟 [本機訓練室 Train.html](Train.html)**。只需把這個檔案發給學生，用新版 Chrome 打開即可離線訓練。原有的 [推論示例](example/TinyGPT.html) 也可以單獨使用。

這是一個以 GPT 架構示範大型語言模型原理的微型語言模型。它由隨機權重開始，以自編繁體中文短句訓練，適合研究下一個詞元、因果注意力、損失及抽樣。模型只熟悉少數校園和天氣句式，沒有對話、搜尋或查證能力。實驗不需要 API 金鑰或下載預訓練模型。

## 文本生成

開啟 [Generate.html](Generate.html)，逐步查看下一個詞元如何從模型分數、溫度、Top-K、Top-P 和抽樣區間中選出。可用同一組抽樣數比較六種接寫方式，或固定前文重複抽樣。

- [五步演示、練習及教師參考](GENERATION.md)
- [示例生成紀錄](example/generation-600.json)

## 反向傳播

開啟 [Backward.html](Backward.html)，用 11 個步驟查看交叉熵、梯度熱圖、兩層 Transformer 的反向計算、重複字的梯度累加及 AdamW 更新。頁面會複製目前的權重供單句試驗，不會改寫主模型。

- [課堂實驗、練習與教師參考](BACKWARD.md)
- [整句損失及反向計算數據](example/backward-600.json)

## 完整 Transformer

開啟 [Transformer.html](Transformer.html)，沿 18 步追蹤目前模型的兩層計算。按「語意距離從哪裏來？」比較兩段前文在同一位置的表示。六個入口都是完整離線頁面，使用頁首按鈕可在同一分頁沿用剛訓練的權重。

- [實驗講義及教師參考](TRANSFORMER.md)
- [第 600 步的前向計算數據](example/transformer-600.json)

## 詞嵌入、距離與下一字

打開 [Embedding.html](Embedding.html) 可直接進入詞嵌入實驗室。它和 Train.html 功能相同，開啟時顯示的頁面不同。使用頁首按鈕來回切換，便可在同一分頁查看剛訓練的權重。另開分頁會重新載入示例。

- [學生實驗及教師參考](EMBEDDING.md) 分四步探索詞元、位置、向量距離和下一字預測。
- [示例第 600 步的向量表](example/embeddings-600.csv) 共有 150 個字或符號，每列包含 64 個未經畫面取整的數值。已逐項與示例的 PyTorch 權重核對。

## 注意力機制

打開 [Attention.html](Attention.html) 查看目前模型的自注意力熱圖。點選任一格，逐步計算 Q、K、V、點積、縮放、遮罩、Softmax 和加權輸出。頁首按鈕可在同一分頁切換六個實驗室，保留訓練進度。

- [五步計算、課堂練習和教師參考](ATTENTION.md)
- [示例的真實計算數據](example/attention-L1-H3.json)

## 五分鐘實驗　改兩個字，模型會改口嗎？

1. 左方選「四句實驗」，三句寫「小明帶雨傘。」，一句寫「小明帶雨衣。」。先猜「小明帶雨」後最可能出現哪一個字。
2. 按「開始訓練」。保留 360 步、學習率 0.003、隨機種子 42。按「暫停」可拖動「回看步數」，比較第 0 步和其他步數，再按「繼續」。
3. 訓練完成後，手動把頭兩行的「傘」改成「衣」，保留第三行的「傘」。再按「開始訓練」，右方選「對照上一輪」，提示維持「小明帶雨」。
4. 記下兩輪「傘」和「衣」的機率。哪個字的排名改變了？為甚麼兩次訓練都沒有驗證損失？

**教師參考**　本機 Chrome 測試中，「傘」由 78.2% 降至 28.2%，「衣」由 21.7% 升至 71.6%。兩輪詞表相同，改變的是字的相對頻率。每步會抽樣，模型的估計不必等於原始比例。只有四句且有重複，網頁不會另分驗證集。這個實驗只能說明模型學到文字規律。

## 自訂語料與保存

- 可直接輸入、批次替換或匯入 UTF-8 TXT。每行一句，最多 5,000 句，每句最多 47 個字元，合共最多 1,020 種字元。空行與行首、行尾空白會略去。
- 開頁時顯示 PyTorch 示例的曲線、起點和終點。網頁每次重訓都從隨機權重開始，使用自己的資料分組。在瀏覽器先跑一輪原文，再跑一輪修改版，兩輪才適合比較。曲線是固定抽樣估計，詳見「實驗指南」。
- 「儲存實驗」下載 JSON，包含本輪訓練用的原文、提示、設定、曲線、起點和所選步數的權重。載入後可重看預測，沒有儲存最佳化器或每個中間步驟。尚未訓練的改稿請「匯出 TXT」。關閉前記得儲存，分享實驗檔前請檢查原文是否含有私隱資料。
- 網頁訓練不會改寫 train.txt 或 Python 的權重檔。網頁版的運算方式和重建方法見 [studio/README.md](studio/README.md)。

## 其他使用方式

| 想做的事 | 操作 |
|---|---|
| 用已有權重試寫 | 用近期版 Chrome 或 Safari 打開 example/TinyGPT.html。權重已嵌入檔案，離線也能生成、比較模型和重播曲線。 |
| 使用 PyTorch 在這台 Mac 訓練 | 雙擊 Start.command。程式優先使用現有環境，預設在 CPU 上跑 600 步，完成後自動打開新實驗頁。 |
| 在另一台 Mac 使用 | 解壓縮後打開專案資料夾。首次安裝需要網絡，建議用 Python 3.12 或 uv。若無法雙擊，從該資料夾的終端機執行下方指令。 |
| 看課堂流程與 GitHub 評估 | 打開 [教學指南](LESSON.md)。 |

### 手動安裝

以下指令在已解壓的 TinyGPT 目錄內執行。已安裝 uv 的電腦可使用以下方式。

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python experiment.py
```

已有 Python 3.12 的 macOS 或 Linux 也可用標準 venv。

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python experiment.py
```

Windows PowerShell 可使用下列指令。此專案只在 Apple Silicon Mac 實測過。

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe experiment.py
```

### 進階實驗

以下的 python 指已安裝 requirements.txt 的環境。Mac 可用 .venv/bin/python 代替。

```sh
python predict.py "下雨天，小明出門前會帶" --initial
python predict.py "下雨天，小明出門前會帶" --temperature 1 --seed 42
python experiment.py --steps 60
python experiment.py --steps 600
python -m unittest -v
```

每次執行 experiment.py 都會建立帶時間的 runs 子目錄，內有 initial.pt、best.pt、metrics.json 和新的 TinyGPT.html。預設的 predict.py 及 evaluate.py 使用 example 目錄。要測試自己指定的資料夾，可以使用以下方式，每次換一個輸出名稱。

```sh
python train.py --steps 600 --output runs/class1
python predict.py "放學後，" --folder runs/class1 --seed 27
python evaluate.py --folder runs/class1
python experiment.py --export runs/class1 --no-open
```

train.py 直接寫到指定目錄，會替換同名紀錄和權重。請保留 example 作為對照。要嘗試 Apple GPU，可在 train.py 加上 --device mps。本次教學基準使用 CPU，沒有測量 GPU 速度。

## 修改 Python 版語料

1. 先複製整個專案。打開 train.txt，在末尾加入十句不同的校園活動短句，例如「放學後，阿欣在電腦室設計遊戲。」。每行一句，最多 47 個字元，使用 UTF-8。避免放入個人資料。
2. 保持 valid.txt 和 test.txt 不變，不把其中的句子加入訓練。重新執行 experiment.py。新詞彙只出現一次未必足夠，試改用幾個不同人名練習同一動作。
3. 在新舊實驗頁使用相同提示和溫度，記下候選詞元及機率。如果加入新字，詞表也會改變，兩次損失不能完全歸因於某一句的效果。

想重新設計整組材料，可修改 make_data.py 的人物、地點與活動，再執行 python make_data.py。它會重寫三個文字檔。evaluate.py 專為原來的天氣模板設計，改變模板後需要同步修改測試。保留檔案格式和現有模型結構，才可直接使用附帶的網頁推論器。

## 本機實測

Apple M3 Max，Python 3.12.12，PyTorch 2.10.0，4 個 CPU 執行緒，隨機種子 42。模型有 123,034 個參數、2 層、每層 4 個注意力頭、64 維向量、48 個上下文位置。詞表含 150 個文字或標點及 4 個特殊詞元。

| 指標 | 訓練前 | 第 600 步 |
|---|---:|---:|
| 驗證集平均交叉熵，每詞元，越低越好 | 5.03288 | 0.47824 |
| 測試集平均交叉熵，每詞元，越低越好 | 4.99082 | 0.56248 |
| 四個測試提示中，最高機率首字正確的個數 | 0 / 4 | 4 / 4 |

600 步用時約 3.56 秒，僅計訓練迴圈、期間的評估與存檔，不含安裝、Python 啟動及網頁匯出。不同機器的耗時和結果可能有差異。完整紀錄見 [metrics.json](example/metrics.json) 和 [test.json](example/test.json)。

**測試範圍很窄。** 1,782 句訓練、174 句驗證、24 句測試，句子完全分開。驗證集用來挑選權重。測試集是四種天氣各配六個目的地，物品前的提示只有四種。所有天氣與物品配對都在其他人物或情境出現過。這項測試只衡量模型能否重組已學配對，不能外推為中文理解、常識或一般問答準確率。
