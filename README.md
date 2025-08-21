## Unsloth 推論 Streamlit 簡易UI

### 1. 事前準備
- Python 環境を有効化し、依存をインストール

```bash
pip install -r requirements.txt
```

- Hugging Face Token の設定（いずれか）
  - 環境変数: `export HF_TOKEN=xxxxxxxx`
  - Streamlit Secrets: `.streamlit/secrets.toml` に以下を作成

```toml
# .streamlit/secrets.toml
HF_TOKEN = "hf_xxxxxxxxxxxxxxxxx"
```

### 2. 起動

```bash
streamlit run app.py
```

### 3. 使い方
- サイドバーで `ベースモデルID` と `LoRA アダプタID` を指定（Notebook の既定値を踏襲）
- 入力欄にテキストを入れて「生成」を押すと、Notebook と同じ `### 指示/### 回答` 形式で推論します


