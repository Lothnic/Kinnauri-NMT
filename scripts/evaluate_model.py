import sys
import argparse
from pathlib import Path
import re
import subprocess

# Fix for PyTorch 2.6
import torch
torch.serialization.add_safe_globals([argparse.Namespace])

from fairseq_cli.generate import main as fairseq_generate_main

def main():
    parser = argparse.ArgumentParser(description="Evaluate Fairseq Model")
    parser.add_argument('--data', required=True, help='Path to binary data directory')
    parser.add_argument('--path', required=True, help='Path to model checkpoint (.pt)')
    parser.add_argument('--subset', default='test', help='Subset to evaluate (valid/test)')
    parser.add_argument('--beam', default='5', help='Beam size')
    parser.add_argument('--batch-size', default='128', help='Batch size')
    parser.add_argument('--source-lang', default='hi', help='Source language')
    parser.add_argument('--target-lang', default='kp', help='Target language')
    
    args = parser.parse_args()
    
    print("="*80)
    print(f"EVALUATING MODEL: {args.path}")
    print(f"Data: {args.data}")
    print(f"Subset: {args.subset}")
    print("="*80)
    
    # Construct arguments for fairseq-generate
    # Note: fairseq expects a list of strings, not including the script name
    gen_args = [
        args.data,
        '--path', args.path,
        '--gen-subset', args.subset,
        '--beam', args.beam,
        '--batch-size', args.batch_size,
        '--source-lang', args.source_lang,
        '--target-lang', args.target_lang,
        '--remove-bpe',
        '--quiet',  # We only want the score at the end
    ]
    
    print(f"Running fairseq generation internally...")
    
    # Capture stdout to parse BLEU
    from io import StringIO
    from contextlib import redirect_stdout
    
    f = StringIO()
    try:
        with redirect_stdout(f):
            # We need to patch sys.argv because fairseq might use it
            old_argv = sys.argv
            sys.argv = ['fairseq-generate'] + gen_args
            
            # Call fairseq main
            # We need to use the internal main that takes args if possible, 
            # but fairseq_cli.generate.main parses args from sys.argv if not provided?
            # Actually fairseq_cli.generate.main doesn't take args in some versions, 
            # but let's check how we did it in backtranslate_kp.py
            
            # In backtranslate_kp.py we used:
            # from fairseq_cli.generate import main as fairseq_generate_main
            # fairseq_generate_main(args) -> But wait, fairseq_generate_main expects parsed args?
            # No, looking at fairseq source, main(args) takes parsed args.
            # But cli_main() parses sys.argv.
            
            # Let's use the parser to parse args first, then call main(args)
            from fairseq import options
            parser = options.get_generation_parser()
            parsed_args = options.parse_args_and_arch(parser, gen_args)
            fairseq_generate_main(parsed_args)
            
            sys.argv = old_argv
            
        output = f.getvalue()
        
        # Parse BLEU line
        # Example: Generate test with beam=5: BLEU4 = 25.43, ...
        match = re.search(r"BLEU4 = ([0-9.]+)", output)
        if match:
            bleu = match.group(1)
            print("\n" + "*"*40)
            print(f"BLEU Score: {bleu}")
            print("*"*40)
        else:
            print("\nCould not parse BLEU score from output:")
            # Print last few lines
            print('\n'.join(output.strip().split('\n')[-5:]))
            
    except Exception as e:
        print(f"Execution failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
