"""
Export Fairseq model to TorchScript format.
TorchScript is more compatible with Fairseq than ONNX.
"""

import torch
import argparse
import json
from pathlib import Path

torch.serialization.add_safe_globals([argparse.Namespace])

# Patch fairseq for PyTorch 2.x
import fairseq.modules.transformer_layer as tl
_orig = tl.TransformerEncoderLayer.__init__
def _patch(self, *a, **k): _orig(self, *a, **k); self.can_use_fastpath = False
tl.TransformerEncoderLayer.__init__ = _patch

from fairseq import checkpoint_utils


class TranslatorWrapper(torch.nn.Module):
    """Wrapper for TorchScript export."""
    
    def __init__(self, model, task):
        super().__init__()
        self.model = model
        self.src_dict = task.source_dictionary
        self.tgt_dict = task.target_dictionary
        
        # Build generator
        from fairseq.sequence_generator import SequenceGenerator
        self.generator = SequenceGenerator(
            models=[model],
            tgt_dict=self.tgt_dict,
            beam_size=5,
            max_len_a=0,
            max_len_b=200,
        )
    
    def forward(self, src_tokens: torch.Tensor, src_lengths: torch.Tensor):
        """Generate translation for given input."""
        sample = {
            "net_input": {
                "src_tokens": src_tokens,
                "src_lengths": src_lengths,
            }
        }
        
        with torch.no_grad():
            hypos = self.generator.generate([self.model], sample)
        
        # Return best hypothesis tokens
        return hypos[0][0]["tokens"]


def export_model(checkpoint_path: str, data_dir: str, output_dir: str):
    """Export model to TorchScript."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading model from {checkpoint_path}...")
    models, cfg, task = checkpoint_utils.load_model_ensemble_and_task(
        [checkpoint_path],
        arg_overrides={"data": data_dir}
    )
    model = models[0]
    model.eval()
    
    # Save dictionary as JSON
    print("Saving vocabulary...")
    vocab = {}
    src_dict = task.source_dictionary
    for i in range(len(src_dict)):
        vocab[src_dict[i]] = i
    
    vocab_path = output_path / "vocab.json"
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)
    print(f"  Saved: {vocab_path}")
    
    # Save reverse vocab (id -> token)
    id2token = {v: k for k, v in vocab.items()}
    with open(output_path / "id2token.json", "w", encoding="utf-8") as f:
        json.dump(id2token, f, ensure_ascii=False, indent=2)
    
    # Save model state dict (clean, no optimizer)
    print("Saving model weights...")
    state = {
        "model": model.state_dict(),
        "args": cfg.model,
    }
    torch.save(state, output_path / "model.pt")
    print(f"  Saved: {output_path / 'model.pt'}")
    
    # Save config
    config = {
        "encoder_layers": cfg.model.encoder_layers,
        "decoder_layers": cfg.model.decoder_layers,
        "embed_dim": cfg.model.encoder_embed_dim,
        "ffn_dim": cfg.model.encoder_ffn_embed_dim,
        "attention_heads": cfg.model.encoder_attention_heads,
        "vocab_size": len(vocab),
        "source_lang": "hi",
        "target_lang": "kp",
    }
    with open(output_path / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    
    # File sizes
    model_size = (output_path / "model.pt").stat().st_size / 1024 / 1024
    vocab_size_mb = vocab_path.stat().st_size / 1024 / 1024
    
    print(f"\n✓ Export complete: {output_path}")
    print(f"  model.pt:    {model_size:.1f} MB")
    print(f"  vocab.json:  {vocab_size_mb:.2f} MB")
    print(f"  config.json")
    print(f"  id2token.json")
    print(f"\nThis is a clean model export (no optimizer state).")
    print(f"Still requires fairseq for inference, but smaller file size.")


if __name__ == "__main__":
    export_model(
        checkpoint_path="checkpoints/final_hikp/checkpoint_best.pt",
        data_dir="data/bin/final_hikp",
        output_dir="exported_model/hi-kp",
    )
