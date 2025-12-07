"""
Streamlit Frontend for Hindi-Kinnauri Translation
"""

import streamlit as st
import torch
import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Fix for PyTorch 2.6
torch.serialization.add_safe_globals([argparse.Namespace])

# Patch fairseq for PyTorch 2.x
import fairseq.modules.transformer_layer as tl
_orig_init = tl.TransformerEncoderLayer.__init__
def _patched_init(self, *args, **kwargs):
    _orig_init(self, *args, **kwargs)
    self.can_use_fastpath = False
tl.TransformerEncoderLayer.__init__ = _patched_init

from fairseq import checkpoint_utils


@st.cache_resource
def load_model(data_dir: str, checkpoint_path: str, direction: str):
    """Load model (cached)."""
    models, cfg, task = checkpoint_utils.load_model_ensemble_and_task(
        [checkpoint_path],
        arg_overrides={"data": data_dir}
    )
    model = models[0]
    model.eval()
    
    if torch.cuda.is_available():
        model.cuda()
    
    generator = task.build_generator(models, cfg.generation)
    
    return {
        "model": model,
        "task": task,
        "generator": generator,
        "src_dict": task.source_dictionary,
        "tgt_dict": task.target_dictionary,
    }


def translate(text: str, model_data: dict) -> str:
    """Translate text using the model."""
    model = model_data["model"]
    generator = model_data["generator"]
    src_dict = model_data["src_dict"]
    tgt_dict = model_data["tgt_dict"]
    
    # Tokenize (word-level)
    tokens = text.strip()
    
    # Encode
    src_tokens = src_dict.encode_line(tokens, add_if_not_exist=False).long()
    src_lengths = torch.tensor([src_tokens.numel()])
    
    # Create sample
    sample = {
        "net_input": {
            "src_tokens": src_tokens.unsqueeze(0),
            "src_lengths": src_lengths,
        }
    }
    
    if torch.cuda.is_available():
        sample["net_input"]["src_tokens"] = sample["net_input"]["src_tokens"].cuda()
        sample["net_input"]["src_lengths"] = sample["net_input"]["src_lengths"].cuda()
    
    # Generate
    with torch.no_grad():
        translations = generator.generate([model], sample)
    
    # Decode
    hypo = translations[0][0]
    hyp_tokens = hypo["tokens"].cpu()
    result = tgt_dict.string(hyp_tokens)
    
    return result.strip()


def main():
    # Page config
    st.set_page_config(
        page_title="Hindi-Kinnauri Translator",
        page_icon="🏔️",
        layout="centered"
    )
    
    # Custom CSS with Devanagari font
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Noto+Sans+Devanagari:wght@400;600&display=swap');
    
    .main-header {
        text-align: center;
        padding: 1rem 0;
    }
    .translation-box {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
        font-family: 'Noto Sans Devanagari', sans-serif;
    }
    .stTextArea textarea {
        font-size: 18px !important;
        font-family: 'Noto Sans Devanagari', sans-serif !important;
    }
    p, div {
        font-family: 'Noto Sans Devanagari', sans-serif;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Header
    st.markdown("<h1 class='main-header'>🏔️ Hindi-Kinnauri Translator</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: gray;'>Neural Machine Translation for Kinnauri Language</p>", unsafe_allow_html=True)
    
    # Direction selector
    direction = st.radio(
        "Translation Direction",
        ["Hindi → Kinnauri", "Kinnauri → Hindi"],
        horizontal=True
    )
    
    # Model paths based on direction
    if direction == "Hindi → Kinnauri":
        data_dir = "data/bin/final_hikp"
        checkpoint = "checkpoints/final_hikp/checkpoint_best.pt"
        source_label = "Hindi"
        target_label = "Kinnauri"
        placeholder = "यहाँ हिंदी में लिखें..."
    else:
        data_dir = "data/bin/kphi_char"
        checkpoint = "checkpoints/kp-hi/checkpoint_best.pt"
        source_label = "Kinnauri"
        target_label = "Hindi"
        placeholder = "त्येतेह क्येनोराए मांज़ लिखोह..."
    
    # Check if checkpoint exists
    if not Path(checkpoint).exists():
        st.error(f"Model checkpoint not found: {checkpoint}")
        st.stop()
    
    # Load model
    with st.spinner(f"Loading {direction} model..."):
        try:
            model_data = load_model(data_dir, checkpoint, direction)
            st.success("✓ Model loaded!" if torch.cuda.is_available() else "✓ Model loaded (CPU)")
        except Exception as e:
            st.error(f"Failed to load model: {e}")
            st.stop()
    
    # Input
    st.markdown(f"### {source_label} Input")
    input_text = st.text_area(
        label="Input text",
        placeholder=placeholder,
        height=150,
        label_visibility="collapsed"
    )
    
    # Translate button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        translate_btn = st.button("🔄 Translate", use_container_width=True, type="primary")
    
    # Output
    if translate_btn and input_text.strip():
        with st.spinner("Translating..."):
            try:
                result = translate(input_text, model_data)
                
                st.markdown(f"### {target_label} Translation")
                st.markdown(f"""
                <div class="translation-box" style="background: #1e1e1e; color: white; font-size: 22px; padding: 20px;">
                    {result}
                </div>
                """, unsafe_allow_html=True)
                
                # Copy to clipboard button
                st.button("📋 Copy", on_click=lambda: st.write("Copied!"), key="copy_btn")
                
            except Exception as e:
                st.error(f"Translation failed: {e}")
    
    elif translate_btn:
        st.warning("Please enter some text to translate.")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <p style='text-align: center; color: gray; font-size: 12px;'>
    Built with Fairseq Transformer | BLEU: Hi→Kp 25.3, Kp→Hi 21.6
    </p>
    """, unsafe_allow_html=True)
    
    # Example sentences
    with st.expander("📝 Example Sentences"):
        if direction == "Hindi → Kinnauri":
            examples = [
                "नमस्ते",
                "आप कैसे हैं",
                "मैं ठीक हूं",
                "यह बहुत सुंदर है",
                "धन्यवाद",
            ]
        else:
            examples = [
                "नमस्‍ते",
                "तुँबै कैनै सौ",
                "हांऊ बोलोह सुहं",
            ]
        
        for ex in examples:
            if st.button(ex, key=f"ex_{ex}"):
                st.session_state["input"] = ex
                st.rerun()


if __name__ == "__main__":
    main()
