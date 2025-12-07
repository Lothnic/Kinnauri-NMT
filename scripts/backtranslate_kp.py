import subprocess
import sys
import re
from pathlib import Path

import torch
import argparse
torch.serialization.add_safe_globals([argparse.Namespace])

from fairseq.modules.transformer_layer import TransformerEncoderLayer
original_init = TransformerEncoderLayer.__init__

def new_init(self, *args, **kwargs):
    original_init(self, *args, **kwargs)
    self.can_use_fastpath = False

TransformerEncoderLayer.__init__ = new_init

from fairseq import options
from fairseq_cli.generate import main as fairseq_generate_main

def normalize_spacing(text):
    """Normalize spacing like in preprocessing."""
    text = text.replace('\r', '')
    text = text.replace('।', ' । ')
    text = text.replace(',', ' , ')
    text = text.replace('?', ' ? ')
    text = text.replace('!', ' ! ')
    text = text.replace('"', ' " ')
    text = text.replace("'", " ' ")
    text = text.replace('(', ' ( ')
    text = text.replace(')', ' ) ')
    text = text.replace('-', ' - ')
    
    text = re.sub(r' +', ' ', text)
    text = text.strip()
    return text

def preprocess_monolingual():

    mono_kp = Path("data/Monolingual_KP")
    output_dir = Path("data/backtranslation")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(mono_kp, 'r', encoding='utf-8') as f:
        lines = [normalize_spacing(line) for line in f]
    
    lines = [line for line in lines if line]
    
    kp_file = output_dir / "mono.kp"
    with open(kp_file, 'w', encoding='utf-8') as f:
        for line in lines:
            f.write(line + '\n')
    
    hi_file = output_dir / "mono.hi"
    with open(hi_file, 'w', encoding='utf-8') as f:
        for _ in lines:
            f.write("DUMMY\n")
    
    return len(lines)

def binarize_data():
    cmd = [
        "uv", "run", "fairseq-preprocess",
        "--source-lang", "kp",
        "--target-lang", "hi",
        "--testpref", "data/backtranslation/mono",
        "--destdir", "data/bin/mono_kphi",
        "--srcdict", "data/fairseq_kphi/joint_dict.txt",
        "--tgtdict", "data/fairseq_kphi/joint_dict.txt",
        "--workers", "4",
    ]
    
    result = subprocess.run(cmd, capture_output=False)
    
    if result.returncode != 0:  
        sys.exit(1)
    
def translate():
    checkpoint = Path("checkpoints/kphi_shared/checkpoint_best.pt")
    output_dir = Path("data/backtranslation")
    data_bin = Path("data/bin/mono_kphi")
    
    args_list = [
        str(data_bin),
        "--path", str(checkpoint),
        "--batch-size", "64",
        "--beam", "5",
        "--remove-bpe",
        "--source-lang", "kp",
        "--target-lang", "hi",
        "--gen-subset", "test",
        "--results-path", str(output_dir),
    ]
    
    try:
        parser = options.get_generation_parser()
        args = options.parse_args_and_arch(parser, args_list)
        fairseq_generate_main(args)
        return output_dir
    except Exception as e:
        print(f"\n✗ Error during generation: {e}")
        sys.exit(1)

def extract_translations(results_dir):
    """Extract source and hypothesis from fairseq output."""
    
    generate_file = results_dir / "generate-test.txt"
    mono_kp_file = results_dir / "mono.kp"
    
    if not generate_file.exists():
        sys.exit(1)
    
    if not mono_kp_file.exists():
        sys.exit(1)
    
    with open(mono_kp_file, 'r', encoding='utf-8') as f:
        original_lines = [line.strip() for line in f]
    
    print(f"Reading generation output: {generate_file}")
    
    # Store as dictionary {id: (source, hypothesis)}
    pairs = {}
    
    with open(generate_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line.startswith("H-"):
                # Format: H-{id}\t{score}\t{hypothesis}
                parts = line.split('\t')
                if len(parts) >= 3:
                    try:
                        idx = int(parts[0].split('-')[1])
                        hyp = parts[2]
                        
                        if 0 <= idx < len(original_lines):
                            src = original_lines[idx]
                            pairs[idx] = (src, hyp)
                    except (ValueError, IndexError):
                        continue
    
    print(f"Extracted: {len(pairs):,} pairs")
    
    # Sort by ID to maintain original order
    sorted_ids = sorted(pairs.keys())
    
    # Save parallel corpus
    output_kp = results_dir / "backtranslated.kp"
    output_hi = results_dir / "backtranslated.hi"
    
    with open(output_kp, 'w', encoding='utf-8') as f_kp, \
         open(output_hi, 'w', encoding='utf-8') as f_hi:
        for idx in sorted_ids:
            src, hyp = pairs[idx]
            f_kp.write(src + '\n')
            f_hi.write(hyp + '\n')
    
    print(f"  {output_kp}")
    print(f"  {output_hi}")
    
    return len(pairs)

def main():
    print("BACKTRANSLATION PIPELINE: Kinnauri → Hindi")
    
    try:
        num_lines = preprocess_monolingual()
        
        binarize_data()
        
        results_dir = translate()
        
        num_pairs = extract_translations(results_dir)
        
        print(f"\nGenerated: {num_pairs:,} synthetic parallel pairs")
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
