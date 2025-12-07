import torch
import argparse
from pathlib import Path

torch.serialization.add_safe_globals([argparse.Namespace])

# Patch fairseq for PyTorch 2.x
import fairseq.modules.transformer_layer as tl
_orig_init = tl.TransformerEncoderLayer.__init__
def _patched_init(self, *args, **kwargs):
    _orig_init(self, *args, **kwargs)
    self.can_use_fastpath = False
tl.TransformerEncoderLayer.__init__ = _patched_init

from fairseq import hub_utils, checkpoint_utils
from fairseq.data import encoders


class Translator:
    def __init__(self, data_dir: str, checkpoint_path: str):
        # Load model
        self.models, self.cfg, self.task = checkpoint_utils.load_model_ensemble_and_task(
            [checkpoint_path],
            arg_overrides={"data": data_dir}
        )
        self.model = self.models[0]
        self.model.eval()
        
        # Move to GPU if available
        if torch.cuda.is_available():
            self.model.cuda()
            print("Using GPU")
        
        # Get dictionaries
        self.src_dict = self.task.source_dictionary
        self.tgt_dict = self.task.target_dictionary
        
        # Build generator
        self.generator = self.task.build_generator(self.models, self.cfg.generation)
    
    def translate(self, text: str, beam: int = 5) -> str:
        """Translate a single sentence."""
        # Word-level tokenization (space-separated)
        # The model was trained on space-separated words
        tokens = text.strip()
        
        # Encode
        src_tokens = self.src_dict.encode_line(tokens, add_if_not_exist=False).long()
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
            translations = self.generator.generate([self.model], sample)
        
        # Decode
        hypo = translations[0][0]  # Best hypothesis
        hyp_tokens = hypo["tokens"].cpu()
        result = self.tgt_dict.string(hyp_tokens)
        
        return result.strip()


def main():
    translator = Translator(
        data_dir="data/bin/final_hikp",
        checkpoint_path="checkpoints/final_hikp/checkpoint_best.pt"
    )
    
    test_sentences = [
        "नमस्ते",
        "आप कैसे हैं",
        "मैं ठीक हूं",
    ]
    
    print("\n" + "="*60)
    print("Hindi → Kinnauri Translation")
    print("="*60)
    
    for sentence in test_sentences:
        translation = translator.translate(sentence)
        print(f"\nHindi:    {sentence}")
        print(f"Kinnauri: {translation}")


if __name__ == "__main__":
    main()
