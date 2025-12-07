"""
Generate translations and extract hypothesis/reference files for sacrebleu evaluation.
"""

import subprocess
import sys
import re
from pathlib import Path

# Fix for PyTorch 2.6
import torch
import argparse
torch.serialization.add_safe_globals([argparse.Namespace])

# Patch for "Mask Type should be defined" error
import fairseq.modules.transformer_layer as tl
_orig_init = tl.TransformerEncoderLayer.__init__
def _patched_init(self, *args, **kwargs):
    _orig_init(self, *args, **kwargs)
    self.can_use_fastpath = False
tl.TransformerEncoderLayer.__init__ = _patched_init

def main():
    parser = argparse.ArgumentParser(description="Generate translations for sacrebleu")
    parser.add_argument('--data', required=True, help='Path to binary data directory')
    parser.add_argument('--path', required=True, help='Path to model checkpoint')
    parser.add_argument('--source-lang', default='hi', help='Source language')
    parser.add_argument('--target-lang', default='kp', help='Target language')
    parser.add_argument('--subset', default='test', help='Subset to evaluate')
    parser.add_argument('--beam', default='5', help='Beam size')
    parser.add_argument('--output-dir', default='eval-results', help='Output directory')
    
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    gen_output = output_dir / "generate-test.txt"
    hyp_file = output_dir / "hyp.txt"
    ref_file = output_dir / "ref.txt"
    src_file = output_dir / "src.txt"
    
    print("="*80)
    print(f"GENERATING TRANSLATIONS")
    print(f"Model: {args.path}")
    print(f"Data: {args.data}")
    print(f"Subset: {args.subset}")
    print(f"Output: {output_dir}")
    print("="*80)
    
    print(f"Running fairseq generate internally...")
    
    # Build args for fairseq
    from io import StringIO
    from contextlib import redirect_stdout
    from fairseq import options
    from fairseq_cli.generate import main as fairseq_generate_main
    
    gen_args = [
        args.data,
        "--path", args.path,
        "--gen-subset", args.subset,
        "--beam", args.beam,
        "--source-lang", args.source_lang,
        "--target-lang", args.target_lang,
        "--remove-bpe",
        "--batch-size", "64",
    ]
    
    # Capture output
    f_out = StringIO()
    with redirect_stdout(f_out):
        parser = options.get_generation_parser()
        parsed_args = options.parse_args_and_arch(parser, gen_args)
        fairseq_generate_main(parsed_args)
    
    output = f_out.getvalue()
    
    # Save raw output
    with open(gen_output, 'w') as f:
        f.write(output)
    
    # Parse the output
    # S-{id} = source
    # T-{id} = target (reference)
    # H-{id} = hypothesis (model output)
    
    sources = {}
    references = {}
    hypotheses = {}
    
    with open(gen_output, 'r') as f:
        for line in f:
            if line.startswith('S-'):
                match = re.match(r'S-(\d+)\t(.+)', line)
                if match:
                    sources[int(match.group(1))] = match.group(2).strip()
            elif line.startswith('T-'):
                match = re.match(r'T-(\d+)\t(.+)', line)
                if match:
                    references[int(match.group(1))] = match.group(2).strip()
            elif line.startswith('H-'):
                match = re.match(r'H-(\d+)\t[-\d.]+\t(.+)', line)
                if match:
                    hypotheses[int(match.group(1))] = match.group(2).strip()
    
    # Sort by ID and write files
    ids = sorted(hypotheses.keys())
    
    with open(hyp_file, 'w') as f:
        for i in ids:
            f.write(hypotheses[i] + '\n')
    
    with open(ref_file, 'w') as f:
        for i in ids:
            f.write(references[i] + '\n')
    
    with open(src_file, 'w') as f:
        for i in ids:
            f.write(sources[i] + '\n')
    
    print(f"\nExtracted {len(ids)} sentences:")
    print(f"  Source:     {src_file}")
    print(f"  Hypothesis: {hyp_file}")
    print(f"  Reference:  {ref_file}")
    
    print("\n" + "="*80)
    print("To compute BLEU with sacrebleu:")
    print(f"  sacrebleu {ref_file} -i {hyp_file} -m bleu chrf")
    print("="*80)

if __name__ == "__main__":
    main()
