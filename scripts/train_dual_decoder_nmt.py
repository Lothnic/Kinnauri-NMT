"""
Training script for Shared Encoder Dual Decoder NMT Model
using HuggingFace Transformers and Seq2SeqTrainer

This script trains a model with:
- Shared encoder for both languages
- Separate decoders for Hindi and Kinnauri
- Support for bidirectional translation
"""

import os
import sys
import argparse
from pathlib import Path
import json
import logging
from typing import Dict, List, Tuple, Optional

import torch
import numpy as np
from datasets import Dataset, load_dataset, DatasetDict
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
    AutoTokenizer,
    EarlyStoppingCallback,
    get_linear_schedule_with_warmup
)

# Import our custom model
from hf_dual_decoder_nmt import (
    SharedEncoderDualDecoderModel,
    create_dual_decoder_model_from_fairseq_data,
    load_vocabulary_from_fairseq
)

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DualDirectionDataset:
    """
    Dataset class that handles bidirectional translation data.
    
    Provides both Hindi→Kinnauri and Kinnauri→Hindi pairs in a single dataset.
    """
    
    def __init__(
        self,
        hi_file: str,
        kp_file: str,
        tokenizer: AutoTokenizer,
        max_length: int = 512,
        shuffle: bool = True
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # Load parallel data
        with open(hi_file, 'r', encoding='utf-8') as f:
            self.hi_sentences = [line.strip() for line in f if line.strip()]
        
        with open(kp_file, 'r', encoding='utf-8') as f:
            self.kp_sentences = [line.strip() for line in f if line.strip()]
        
        # Ensure equal lengths
        min_len = min(len(self.hi_sentences), len(self.kp_sentences))
        self.hi_sentences = self.hi_sentences[:min_len]
        self.kp_sentences = self.kp_sentences[:min_len]
        
        logger.info(f"Loaded {len(self.hi_sentences)} parallel sentence pairs")
        
        if shuffle:
            self._shuffle_data()
    
    def _shuffle_data(self):
        """Shuffle data maintaining parallel alignment."""
        indices = np.random.permutation(len(self.hi_sentences))
        self.hi_sentences = [self.hi_sentences[i] for i in indices]
        self.kp_sentences = [self.kp_sentences[i] for i in indices]
    
    def __len__(self):
        return len(self.hi_sentences)
    
    def __getitem__(self, idx):
        return {
            "hi": self.hi_sentences[idx],
            "kp": self.kp_sentences[idx]
        }
    
    def create_datasets(self, train_split: float = 0.8, val_split: float = 0.1):
        """
        Create train/validation/test splits.
        
        Args:
            train_split: Fraction of data for training
            val_split: Fraction of data for validation
            
        Returns:
            DatasetDict with train, validation, test splits
        """
        total_size = len(self)
        train_size = int(total_size * train_split)
        val_size = int(total_size * val_split)
        test_size = total_size - train_size - val_size
        
        # Create splits
        data = []
        for i in range(total_size):
            item = self[i]
            data.append(item)
        
        # Convert to Dataset format
        dataset = Dataset.from_dict({"data": data})
        
        # Split dataset
        splits = dataset.train_test_split(test_size=test_size + val_size, seed=42)
        test_val = splits["test"].train_test_split(test_size=val_split, seed=42)
        
        train_dataset = splits["train"]
        val_dataset = test_val["train"]
        test_dataset = test_val["test"]
        
        # Process datasets
        def process_function(examples):
            """Process examples for model input."""
            results = []
            for item in examples["data"]:
                # Hindi → Kinnauri
                hi_encoded = self.tokenizer(
                    item["hi"],
                    max_length=self.max_length,
                    truncation=True,
                    padding="max_length",
                    return_tensors=None
                )
                
                kp_encoded = self.tokenizer(
                    item["kp"],
                    max_length=self.max_length,
                    truncation=True,
                    padding="max_length",
                    return_tensors=None
                )
                
                results.append({
                    # Hindi → Kinnauri
                    "input_ids_hi": hi_encoded["input_ids"],
                    "attention_mask_hi": hi_encoded["attention_mask"],
                    "labels_kp": kp_encoded["input_ids"],
                    
                    # Kinnauri → Hindi  
                    "input_ids_kp": kp_encoded["input_ids"],
                    "attention_mask_kp": kp_encoded["attention_mask"],
                    "labels_hi": hi_encoded["input_ids"],
                })
            
            return {key: [d[key] for d in results] for key in results[0]}
        
        train_dataset = train_dataset.map(
            process_function,
            batched=True,
            remove_columns=["data"]
        )
        
        val_dataset = val_dataset.map(
            process_function,
            batched=True,
            remove_columns=["data"]
        )
        
        test_dataset = test_dataset.map(
            process_function,
            batched=True,
            remove_columns=["data"]
        )
        
        return DatasetDict({
            "train": train_dataset,
            "validation": val_dataset,
            "test": test_dataset
        })


class DualDirectionDataCollator:
    """
    Data collator for dual-direction training.
    """
    
    def __init__(
        self,
        tokenizer: AutoTokenizer,
        model: SharedEncoderDualDecoderModel,
        max_length: int = 512,
        pad_to_multiple_of: Optional[int] = None
    ):
        self.tokenizer = tokenizer
        self.model = model
        self.max_length = max_length
        self.pad_to_multiple_of = pad_to_multiple_of
        
        # Standard data collator for individual directions
        self.hi_collator = DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            model=model,
            max_length=max_length,
            pad_to_multiple_of=pad_to_multiple_of
        )
    
    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        """
        Collate features for dual-direction training.
        
        Args:
            features: List of feature dictionaries
            
        Returns:
            Batched features for model input
        """
        # Separate features by direction
        hi_to_kp_features = []
        kp_to_hi_features = []
        
        for feature in features:
            # Hindi → Kinnauri
            hi_to_kp_features.append({
                "input_ids": feature["input_ids_hi"],
                "attention_mask": feature["attention_mask_hi"],
                "labels": feature["labels_kp"],
                "target_language": "kp"
            })
            
            # Kinnauri → Hindi
            kp_to_hi_features.append({
                "input_ids": feature["input_ids_kp"], 
                "attention_mask": feature["attention_mask_kp"],
                "labels": feature["labels_hi"],
                "target_language": "hi"
            })
        
        # Randomly choose direction for each batch item
        batch_features = []
        for hi_feat, kp_feat in zip(hi_to_kp_features, kp_to_hi_features):
            # Randomly choose direction (50/50)
            if np.random.random() < 0.5:
                batch_features.append(hi_feat)
            else:
                batch_features.append(kp_feat)
        
        # Collate using standard collator
        return self.hi_collator(batch_features)


def create_trainer(
    model: SharedEncoderDualDecoderModel,
    tokenizer: AutoTokenizer,
    datasets: DatasetDict,
    output_dir: str,
    training_args: Seq2SeqTrainingArguments
) -> Seq2SeqTrainer:
    """
    Create and configure Seq2SeqTrainer.
    
    Args:
        model: The dual decoder model
        tokenizer: Tokenizer for the model
        datasets: DatasetDict with train/val/test splits
        output_dir: Directory to save outputs
        training_args: Training arguments
        
    Returns:
        Configured Seq2SeqTrainer
    """
    # Create data collator
    data_collator = DualDirectionDataCollator(
        tokenizer=tokenizer,
        model=model,
        max_length=training_args.max_length
    )
    
    # Create trainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=datasets["train"],
        eval_dataset=datasets["validation"],
        data_collator=data_collator,
        tokenizer=tokenizer,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=3)
        ]
    )
    
    return trainer


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train Shared Encoder Dual Decoder NMT Model")
    
    # Data arguments
    parser.add_argument("--train-hi", default="data/fairseq/train.hi", 
                       help="Path to Hindi training data")
    parser.add_argument("--train-kp", default="data/fairseq/train.kp", 
                       help="Path to Kinnauri training data")
    parser.add_argument("--valid-hi", default="data/fairseq/valid.hi", 
                       help="Path to Hindi validation data")
    parser.add_argument("--valid-kp", default="data/fairseq/valid.kp", 
                       help="Path to Kinnauri validation data")
    
    # Model arguments
    parser.add_argument("--dict-hi", default="data/bin/final_hikp/dict.hi.txt",
                       help="Path to Hindi dictionary")
    parser.add_argument("--dict-kp", default="data/bin/final_hikp/dict.kp.txt", 
                       help="Path to Kinnauri dictionary")
    
    # Training arguments
    parser.add_argument("--output-dir", default="checkpoints/hf_dual_decoder",
                       help="Directory to save model checkpoints")
    parser.add_argument("--max-length", type=int, default=512,
                       help="Maximum sequence length")
    parser.add_argument("--batch-size", type=int, default=16,
                       help="Training batch size")
    parser.add_argument("--learning-rate", type=float, default=5e-4,
                       help="Learning rate")
    parser.add_argument("--num-epochs", type=int, default=10,
                       help="Number of training epochs")
    parser.add_argument("--warmup-steps", type=int, default=1000,
                       help="Number of warmup steps")
    parser.add_argument("--weight-decay", type=float, default=0.01,
                       help="Weight decay")
    
    args = parser.parse_args()
    
    # Create output directory
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    logger.info("="*80)
    logger.info("STARTING TRAINING - SHARED ENCODER DUAL DECODER NMT")
    logger.info("="*80)
    logger.info(f"Data: Hindi={args.train_hi}, Kinnauri={args.train_kp}")
    logger.info(f"Output Directory: {args.output_dir}")
    logger.info(f"Max Length: {args.max_length}")
    logger.info(f"Batch Size: {args.batch_size}")
    logger.info(f"Learning Rate: {args.learning_rate}")
    logger.info("-" * 80)
    
    # Create model and tokenizer
    logger.info("Loading model and tokenizer...")
    model, tokenizer = create_dual_decoder_model_from_fairseq_data(
        dict_path_hi=args.dict_hi,
        dict_path_kp=args.dict_kp,
        encoder_layers=4,
        decoder_layers=4,
        d_model=600,
        encoder_ffn_dim=1200,
        decoder_ffn_dim=1200,
        encoder_attention_heads=4,
        decoder_attention_heads=4,
        dropout=0.3,
        attention_dropout=0.1,
        activation_dropout=0.1,
        share_encoder_embeddings=True,
    )
    
    logger.info(f"Model created with {model.config.vocab_size} vocabulary size")
    logger.info(f"Encoder layers: {model.config.encoder_layers}")
    logger.info(f"Decoder layers: {model.config.decoder_layers}")
    logger.info(f"Hidden dimension: {model.config.d_model}")
    
    # Create datasets
    logger.info("Loading and preparing datasets...")
    
    # Combine train and validation data
    with open(args.train_hi, 'r', encoding='utf-8') as f:
        train_hi = f.read().strip().split('\n')
    with open(args.train_kp, 'r', encoding='utf-8') as f:
        train_kp = f.read().strip().split('\n')
    with open(args.valid_hi, 'r', encoding='utf-8') as f:
        valid_hi = f.read().strip().split('\n')
    with open(args.valid_kp, 'r', encoding='utf-8') as f:
        valid_kp = f.read().strip().split('\n')
    
    # Create temporary files with combined data
    combined_hi = train_hi + valid_hi
    combined_kp = train_kp + valid_kp
    
    temp_hi_file = "/tmp/combined_hi.txt"
    temp_kp_file = "/tmp/combined_kp.txt"
    
    with open(temp_hi_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(combined_hi))
    with open(temp_kp_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(combined_kp))
    
    # Create dataset
    dataset_manager = DualDirectionDataset(
        hi_file=temp_hi_file,
        kp_file=temp_kp_file,
        tokenizer=tokenizer,
        max_length=args.max_length,
        shuffle=True
    )
    
    datasets = dataset_manager.create_datasets(train_split=0.8, val_split=0.1)
    
    logger.info(f"Dataset splits - Train: {len(datasets['train'])}, "
                f"Valid: {len(datasets['validation'])}, "
                f"Test: {len(datasets['test'])}")
    
    # Create training arguments
    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        overwrite_output_dir=True,
        do_train=True,
        do_eval=True,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=3,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        weight_decay=args.weight_decay,
        num_train_epochs=args.num_epochs,
        warmup_steps=args.warmup_steps,
        logging_dir=f"{args.output_dir}/logs",
        logging_steps=100,
        save_steps=500,
        eval_steps=500,
        predict_with_generate=True,
        generation_max_length=args.max_length,
        generation_num_beams=5,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=torch.cuda.is_available(),
        dataloader_pin_memory=True,
        remove_unused_columns=False,
        report_to=["tensorboard"],
    )
    
    # Create trainer
    logger.info("Creating trainer...")
    trainer = create_trainer(
        model=model,
        tokenizer=tokenizer,
        datasets=datasets,
        output_dir=args.output_dir,
        training_args=training_args
    )
    
    # Train model
    logger.info("Starting training...")
    try:
        trainer.train()
        logger.info("Training completed successfully!")
        
        # Evaluate on test set
        logger.info("Evaluating on test set...")
        test_results = trainer.evaluate(datasets["test"])
        logger.info(f"Test results: {test_results}")
        
        # Save final model
        logger.info("Saving final model...")
        trainer.save_model()
        tokenizer.save_pretrained(args.output_dir)
        
        logger.info("Model and tokenizer saved successfully!")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    finally:
        # Clean up temporary files
        if os.path.exists(temp_hi_file):
            os.remove(temp_hi_file)
        if os.path.exists(temp_kp_file):
            os.remove(temp_kp_file)


if __name__ == "__main__":
    main()