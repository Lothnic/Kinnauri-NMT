import shutil
from pathlib import Path

def main():
    # Paths
    original_dir = Path("data/fairseq")
    synthetic_dir = Path("data/backtranslation")
    output_dir = Path("data/FinalParallel")
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*80)
    print("PREPARING FINAL DATASET")
    print("="*80)
    
    # 1. Copy Valid and Test (Real data only)
    print("\n1. Copying Validation and Test sets (Real data only)...")
    for split in ['valid', 'test']:
        for lang in ['hi', 'kp']:
            src = original_dir / f"{split}.{lang}"
            dst = output_dir / f"{split}.{lang}"
            print(f"  {src} -> {dst}")
            shutil.copy(src, dst)
            
    # 2. Combine Train (Real + Synthetic)
    print("\n2. Creating Training set (Real + Synthetic)...")
    
    # Hindi (Source)
    real_hi = original_dir / "train.hi"
    syn_hi = synthetic_dir / "backtranslated.hi"
    final_hi = output_dir / "train.hi"
    
    print(f"  Combining Hindi:")
    print(f"    {real_hi}")
    print(f"    {syn_hi}")
    print(f"    -> {final_hi}")
    
    with open(final_hi, 'w', encoding='utf-8') as outfile:
        # Write Real
        with open(real_hi, 'r', encoding='utf-8') as infile:
            shutil.copyfileobj(infile, outfile)
        # Write Synthetic
        with open(syn_hi, 'r', encoding='utf-8') as infile:
            shutil.copyfileobj(infile, outfile)
            
    # Kinnauri (Target)
    real_kp = original_dir / "train.kp"
    syn_kp = synthetic_dir / "backtranslated.kp"
    final_kp = output_dir / "train.kp"
    
    print(f"  Combining Kinnauri:")
    print(f"    {real_kp}")
    print(f"    {syn_kp}")
    print(f"    -> {final_kp}")
    
    with open(final_kp, 'w', encoding='utf-8') as outfile:
        # Write Real
        with open(real_kp, 'r', encoding='utf-8') as infile:
            shutil.copyfileobj(infile, outfile)
        # Write Synthetic
        with open(syn_kp, 'r', encoding='utf-8') as infile:
            shutil.copyfileobj(infile, outfile)
            
    # Count lines
    def count_lines(p):
        with open(p) as f:
            return sum(1 for _ in f)
            
    n_train = count_lines(final_hi)
    n_valid = count_lines(output_dir / "valid.hi")
    n_test = count_lines(output_dir / "test.hi")
    
    print(f"Train: {n_train:,} lines (Real + Synthetic)")
    print(f"Valid: {n_valid:,} lines (Real)")
    print(f"Test:  {n_test:,} lines (Real)")
    print(f"\nOutput Directory: {output_dir}")

if __name__ == "__main__":
    main()
