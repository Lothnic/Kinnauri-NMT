"""
Train final Hi->Kp model on augmented dataset (Real + Synthetic).
"""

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
    # Parse custom arguments for modularity
    parser = argparse.ArgumentParser(description="Train Hi->Kp NMT Model")
    parser.add_argument('--data', default='data/bin/final_hikp', help='Path to binary data directory')
    parser.add_argument('--save-dir', default='checkpoints/final_hikp', help='Directory to save checkpoints')
    parser.add_argument('--log-dir', default='logs/tensorboard_final', help='Directory for tensorboard logs')
    parser.add_argument('--max-update', default='15000', help='Number of training updates')
    
    # Parse known args, leave the rest for fairseq
    args, unknown = parser.parse_known_args()
    
    # Arguments for fairseq-train
    fairseq_args = [
        args.data,  # Path to binary data
        '--arch', 'transformer',
        '--share-all-embeddings',
        
        # Model Architecture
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
        '--max-update', args.max_update,
        '--weight-decay', '0.0001',
        '--clip-norm', '1.0',
        '--criterion', 'label_smoothed_cross_entropy',
        '--label-smoothing', '0.1',
        
        # Data loading
        '--max-tokens', '24576',
        '--update-freq', '1',
        
        # Checkpointing
        '--save-dir', args.save_dir,
        '--save-interval', '5',
        '--keep-last-epochs', '5',
        
        # Logging
        '--tensorboard-logdir', args.log_dir,
        '--log-format', 'simple',
        '--log-interval', '100',
        '--seed', '42',
    ]
    
    print("="*80)
    print("STARTING TRAINING")
    print("="*80)
    print(f"Data: {args.data}")
    print(f"Save Dir: {args.save_dir}")
    print(f"Max Updates: {args.max_update}")
    print("-" * 80)
    
    # Create directories
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    
    # Run training
    parser = get_training_parser()
    args = parse_args_and_arch(parser, fairseq_args)
    
    try:
        fairseq_train_main(args)
    except Exception as e:
        print(f"\nError during training: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
