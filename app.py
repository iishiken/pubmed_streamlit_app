import os
import sys
import time
from typing import Tuple, Optional

import streamlit as st


# ==================================================
# 依存ライブラリインポート
# ==================================================
#   起動直後ではなくモデル読み込み時に行うことで、UIの初期表示を高速化


def lazy_import_unsloth():
    # ---- Unsloth/PEFT/Transformers を遅延インポート ----
    from unsloth import FastLanguageModel  # type: ignore
    from peft import PeftModel  # type: ignore
    return FastLanguageModel, PeftModel


# ==================================================
# モデル読み込み
# ==================================================
# - 重い処理のためキャッシュする
# - HF Token は st.secrets / 環境変数 / UI入力の順で取得

@st.cache_resource(show_spinner=False)
def load_model_and_tokenizer(
    base_model_id: str,
    adapter_id: str,
    hf_token: Optional[str],
    *,
    dtype: Optional[str] = None,
    load_in_4bit: bool = True,
    use_lora: bool = True,
) -> Tuple[object, object]:
    # ---- Unsloth の遅延インポート ----
    FastLanguageModel, PeftModel = lazy_import_unsloth()

    # ---- ベースモデルの読み込み ----
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model_id,
        dtype=dtype,  # None で自動設定
        load_in_4bit=load_in_4bit,
        trust_remote_code=True,
        token=hf_token,
    )

    # ---- LoRA アダプタの適用（任意） ----
    if use_lora and adapter_id.strip():
        model = PeftModel.from_pretrained(model, adapter_id, token=hf_token)

    # ---- 推論モードへ切替 ----
    FastLanguageModel.for_inference(model)

    # ---- pad_token の安全設定 ----
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    return model, tokenizer


# ==================================================
# 推論ヘルパ
# ==================================================
def build_prompt(user_input: str) -> str:
    # ---- Notebook と同じプロンプト形式に整形 ----
    return f"""{user_input}"""


def generate_text(
    model: object,
    tokenizer: object,
    user_input: str,
    *,
    max_new_tokens: int = 512,
    min_new_tokens: int = 0,
    do_sample: bool = False,
    temperature: float = 0.7,
    repetition_penalty: float = 1.2,
    use_chat_template: bool = True,
    top_p: float = 0.9,
    skip_special_tokens: bool = True,
) -> str:
    # ---- プロンプト構築（Gemma等のchatテンプレート優先） ----
    if use_chat_template and hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": user_input}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        prompt = build_prompt(user_input)

    inputs = tokenizer([prompt], return_tensors="pt").to(model.device)

    # ---- 生成 ----
    generate_kwargs = dict(
        max_new_tokens=max_new_tokens,
        use_cache=True,
        do_sample=do_sample,
        repetition_penalty=repetition_penalty,
    )
    if isinstance(min_new_tokens, int) and min_new_tokens > 0:
        generate_kwargs["min_new_tokens"] = min_new_tokens
    if do_sample:
        generate_kwargs["temperature"] = temperature
        generate_kwargs["top_p"] = top_p

    outputs = model.generate(**inputs, **generate_kwargs)
    decoded = tokenizer.decode(outputs[0], skip_special_tokens=skip_special_tokens)
    try:
        # デバッグ用に生テキストを保持
        import streamlit as st  # ローカルインポート（遅延）
        st.session_state["last_decoded_text"] = decoded
    except Exception:
        pass

    # ---- 回答抽出（堅牢化） ----
    text = decoded
    # プロンプト部分を除去してレスポンス部分のみを返す
    if prompt in text:
        response = text.replace(prompt, "", 1).strip()
        if response:
            return response
    return text.strip()


# ==================================================
# UI 構築（Streamlit）
# ==================================================
def main() -> None:
    st.set_page_config(page_title="Unsloth 推論UI", page_icon="🦥", layout="centered")

    # ---- タイトル ----
    st.title("🦥 Gemma 2b fine-tuned by Unsloth for PubMed Search")
    st.caption("Gemma 2bをUnslothでFine-tunedしたモデルを用いて、PubMed検索式を生成します。")

    # ---- サイドバー: 設定 ----
    with st.sidebar:
        st.header("設定")

        # HF Token 取得優先度: st.secrets → 環境変数 → UI入力
        default_token = st.secrets.get("HF_TOKEN", None) if hasattr(st, "secrets") else None
        if default_token is None:
            default_token = os.environ.get("HF_TOKEN")

        hf_token = st.text_input(
            "Hugging Face Token",
            type="password",
            value=default_token if default_token else "",
            help="`st.secrets['HF_TOKEN']` または環境変数 `HF_TOKEN` を推奨。",
        )

        base_model_id = st.text_input(
            "ベースモデルID",
            value="google/gemma-2b",
            help="例: google/gemma-2-2b",
        )
        adapter_id = st.text_input(
            "LoRA アダプタID",
            value="iishiken/gemma-2b-pubmed-questions_lora",
            help="Hugging Face 上の学習済みアダプタID",
        )

        use_lora = st.checkbox("LoRA アダプタを適用", value=True,
                               help="切るとベースモデル単体で動作。動作確認の切り分けに有効")

        st.divider()
        st.subheader("生成パラメータ")
        max_new_tokens = st.slider("max_new_tokens", 32, 2048, 512, step=32)
        do_sample = st.checkbox("サンプリングを有効化 (temperature)", value=False)
        temperature = st.slider("temperature", 0.1, 1.5, 0.7, 0.1, disabled=not do_sample)
        repetition_penalty = st.slider("repetition_penalty", 1.0, 2.0, 1.2, 0.05)

        # ---- デバッグ用設定 ----
        with st.expander("デバッグ用設定", expanded=False):
            load_in_4bit = st.checkbox("4bit 量子化で読み込み", value=False)
            min_new_tokens = st.slider("min_new_tokens", 0, 256, 64, step=8,
                                       help="少なくともこのトークン数だけ生成。即時EOS回避用。0で無効")
            use_chat_template = st.checkbox("chatテンプレートを使用 (推奨)", value=True,
                                            help="Gemma等のchat形式モデルに有効。無効時は単純なプロンプトを使用")
            top_p = st.slider("top_p (サンプリング時)", 0.1, 1.0, 0.9, 0.05, disabled=not do_sample)
            skip_special_tokens = st.checkbox("skip_special_tokens (デコード)", value=True,
                                              help="Falseにすると特殊トークンも含めて確認できます")

        # モデルロード
        load_button = st.button("モデルを読み込む/更新", type="primary")

    # ---- 本文: 入力/出力 ----
    st.subheader("入力")
    user_input = st.text_area(
        "テキストを入力",
        placeholder="ここに入力してください",
        value="次の臨床疑問をpubmed検索式に変換して",
        height=200,
    )

    col1, col2 = st.columns([1, 2])
    with col1:
        run_button = st.button("生成", use_container_width=True)

    # ---- 出力エリアを事前に作成 ----
    st.subheader("出力")
    output_container = st.container()

    # ---- モデルロードの発火制御 ----
    # 初回表示での自動ロードを避け、ユーザ操作時のみロード
    need_to_load = load_button or run_button or st.session_state.get("model_loaded", False)

    model: Optional[object] = None
    tokenizer: Optional[object] = None
    if need_to_load:
        load_error: Optional[str] = None
        with st.spinner("モデルを読み込み中..."):
            try:
                model, tokenizer = load_model_and_tokenizer(
                    base_model_id, adapter_id, hf_token, dtype=None, load_in_4bit=load_in_4bit, use_lora=use_lora
                )
                st.session_state["model_loaded"] = True
            except Exception as e:  # noqa: BLE001
                load_error = str(e)

        if load_error:
            st.error("モデルの読み込みに失敗しました。設定とトークンをご確認ください。")
            with st.expander("エラーメッセージ"):
                st.code(load_error)
            st.stop()
    else:
        st.info("サイドバーで設定後、『モデルを読み込む/更新』または『生成』を押してください。")

    # ---- 生成実行 ----
    if run_button and model is not None and tokenizer is not None:
        if not user_input.strip():
            st.warning("入力テキストを入力してください。")
        else:
            with st.spinner("生成中..."):
                try:
                    output_text = generate_text(
                        model,
                        tokenizer,
                        user_input,
                        max_new_tokens=max_new_tokens,
                        min_new_tokens=min_new_tokens,
                        do_sample=do_sample,
                        temperature=temperature,
                        repetition_penalty=repetition_penalty,
                        use_chat_template=use_chat_template,
                        top_p=top_p,
                        skip_special_tokens=skip_special_tokens,
                    )
                    
                    # ---- 生成結果の表示 ----
                    with output_container:
                        if output_text.strip():
                            st.write(output_text)
                        else:
                            st.warning("生成されたテキストが空です。パラメータを調整してみてください。")
                            
                except Exception as e:  # noqa: BLE001
                    st.error("生成中にエラーが発生しました。")
                    with st.expander("エラーメッセージ"):
                        st.code(str(e))

    # ---- デバッグ: 生の生成テキスト確認 ----
    with st.expander("デバッグ表示（生成テキスト・生）", expanded=False):
        st.markdown("- 生成が空になる場合、プロンプト整形の不一致や即時停止の可能性があります。\n- ベースモデル/LoRAの不一致も疑ってください（例: `google/gemma-2-2b` と `gemma2-2b`系アダプタ）。")
        st.code("use_lora: {} | Chatテンプレート: {} | do_sample: {} | temperature: {} | top_p: {} | rep: {} | min_new: {} | skip_special: {}".format(
            use_lora, use_chat_template, do_sample, temperature, top_p, repetition_penalty, min_new_tokens, skip_special_tokens
        ))
        if "last_decoded_text" in st.session_state:
            st.text_area("decoded (raw)", st.session_state["last_decoded_text"], height=200)
        # プロンプトの確認
        try:
            if use_chat_template and hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
                messages = [{"role": "user", "content": user_input}]
                prompt_preview = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            else:
                prompt_preview = build_prompt(user_input)
            st.text_area("prompt (preview)", prompt_preview, height=150)
        except Exception:
            pass


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
