import sys
import os
from pathlib import Path

# Fix for PyTorch 2.6 checkpoint loading
import torch
import argparse
torch.serialization.add_safe_globals([argparse.Namespace])

from fairseq.options import get_training_parser, parse_args_and_arch
from fairseq_cli.train import main as fairseq_train_main

def main():

    args_list = [
        # Data location (Kp→Hi direction)
        'data/bin/kphi_char',
        
        # Model architecture
        '--arch', 'transformer',
        '--share-all-embeddings',  # Share embeddings between encoder and decoder
        '--encoder-layers', '4',
        '--decoder-layers', '4',
        '--encoder-embed-dim', '600',
        '--decoder-embed-dim', '600',
        '--encoder-ffn-embed-dim', '1200',
        '--decoder-ffn-embed-dim', '1200',
        '--encoder-attention-heads', '4',
        '--decoder-attention-heads', '4',
        
        # Regularization
        '--dropout', '0.3',
        '--attention-dropout', '0.1',
        '--activation-dropout', '0.1',
        
        # Optimization
        '--optimizer', 'adam',
        '--adam-betas', '(0.9, 0.98)',
        '--lr', '0.0005',
        '--lr-scheduler', 'inverse_sqrt',
        '--warmup-updates', '4000',
        '--max-update', '10000',
        '--weight-decay', '0.0001',
        '--clip-norm', '1.0',
        
        # Loss function
        '--criterion', 'label_smoothed_cross_entropy',
        '--label-smoothing', '0.1',
        
        # Data loading - INCREASED FOR BETTER GPU UTILIZATION
        '--max-tokens', '6144',   # 1.5 times 4096
        '--update-freq', '2',     # Keep gradient accumulation
        
        # Checkpointing
        '--save-dir', 'checkpoints/kphi_shared',
        '--save-interval', '5',
        '--keep-last-epochs', '5',
        
        # Logging
        '--tensorboard-logdir', 'logs/tensorboard_kphi',
        '--log-format', 'simple',
        '--log-interval', '100',
        '--seed', '42',
    ]
    
    # Parse arguments
    parser = get_training_parser()
    args = parse_args_and_arch(parser, args_list)
    
    if not Path(args.data).exists():
        print(f"Error: Data directory {args.data} not found", file=sys.stderr)
        sys.exit(1)
    
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.tensorboard_logdir, exist_ok=True)
    print("Running equivalent to:", file=sys.stderr)
    print(f"fairseq-train {' '.join(args_list)}", file=sys.stderr)
    print("-" * 80, file=sys.stderr)
    
    # Start training
    try:
        fairseq_train_main(args)
    except KeyboardInterrupt:
        print("\nTraining interrupted by user", file=sys.stderr)
        sys.exit(130)
    except Exception as e:
        import traceback
        print(f"Training failed: {e}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    main()
