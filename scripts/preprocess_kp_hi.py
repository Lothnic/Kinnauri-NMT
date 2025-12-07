import os
import re
import random
from pathlib import Path

def normalize_spacing(text):
    text = text.replace('\r', '')
    text = re.sub(r' +', ' ', text)
    text = text.strip()
    return text

def load_and_normalize(file_path):
    print(f"Loading and normalizing: {file_path}")

    with open(file_path, 'r', encoding='utf-8') as f:
        lines = [normalize_spacing(line) for line in f]

    lines = [line for line in lines if line]

    print(f"  Loaded {len(lines)} lines")

    return lines

def save_split(lines, output_path):
    with open(output_path, 'w', encoding='utf-8') as f:
        for line in lines:
            f.write(line + '\n')

def main():
    
    # REVERSED: Kp is source, Hi is target
    kp_file = './data/Parallel/Parallel_data_KP.txt'
    hi_file = './data/Parallel/Parallel_data_Hi.txt'
    
    kp_lines = load_and_normalize(kp_file)
    hi_lines = load_and_normalize(hi_file)
    
    total_lines = len(kp_lines)
    
    # IMPORTANT: Shuffle data to ensure vocabulary coverage
    print(f"\nShuffling {total_lines} parallel lines...")
    random.seed(42)  # Same seed for consistency
    indices = list(range(total_lines))
    random.shuffle(indices)
    
    # Reorder both language files with same shuffled indices
    kp_lines = [kp_lines[i] for i in indices]
    hi_lines = [hi_lines[i] for i in indices]
    print("Shuffling complete!")
    
    train_size = 16000
    val_size = 2000
    test_size = 2000
    
    print(f"Train: {train_size} samples")
    print(f"Val: {val_size} samples")
    print(f"Test: {test_size} samples")
    
    train_kp = kp_lines[:train_size]
    train_hi = hi_lines[:train_size]
    
    val_kp = kp_lines[train_size:train_size + val_size]
    val_hi = hi_lines[train_size:train_size + val_size]
    
    test_kp = kp_lines[train_size + val_size:train_size + val_size + test_size]
    test_hi = hi_lines[train_size + val_size:train_size + val_size + test_size]
    
    # Save with KP as source, HI as target
    save_split(train_kp, './data/fairseq_kphi/train.kp')
    save_split(train_hi, './data/fairseq_kphi/train.hi')
    
    save_split(val_kp, './data/fairseq_kphi/valid.kp')
    save_split(val_hi, './data/fairseq_kphi/valid.hi')
    
    save_split(test_kp, './data/fairseq_kphi/test.kp')
    save_split(test_hi, './data/fairseq_kphi/test.hi')
    
    print("\nFiles created:")
    for split in ['train', 'valid', 'test']:
        for lang in ['kp', 'hi']:
            filepath = f'./data/fairseq_kphi/{split}.{lang}'
            line_count = sum(1 for _ in open(filepath))
            print(f"  {split}.{lang}: {line_count} lines")

if __name__ == '__main__':
    main()
