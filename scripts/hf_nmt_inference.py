"""
Inference script for Shared Encoder Dual Decoder NMT Model

This script demonstrates how to use the trained model for:
1. Hindi → Kinnauri translation
2. Kinnauri → Hindi translation
3. Batch translation
4. Interactive translation
"""

import argparse
import sys
import torch
from typing import List, Optional, Dict
import json

from hf_dual_decoder_nmt import (
    SharedEncoderDualDecoderModel,
    create_dual_decoder_model_from_fairseq_data
)
from transformers import AutoTokenizer


class NMTInference:
    """
    Inference class for Hindi ↔ Kinnauri translation.
    """
    
    def __init__(
        self,
        model_path: str,
        tokenizer_path: Optional[str] = None,
        device: Optional[str] = None
    ):
        """
        Initialize the inference system.
        
        Args:
            model_path: Path to trained model directory
            tokenizer_path: Path to tokenizer (if None, uses model_path)
            device: Device to use ('cuda', 'cpu', or None for auto)
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_path = model_path
        self.tokenizer_path = tokenizer_path or model_path
        
        print(f"Loading model from: {model_path}")
        print(f"Using device: {self.device}")
        
        # Load model
        try:
            self.model = SharedEncoderDualDecoderModel.from_pretrained(model_path)
            self.model.to(self.device)
            self.model.eval()
            print("Model loaded successfully!")
        except Exception as e:
            print(f"Error loading model: {e}")
            sys.exit(1)
        
        # Load tokenizer
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_path)
            print("Tokenizer loaded successfully!")
        except Exception as e:
            print(f"Error loading tokenizer: {e}")
            # Fallback: create from Fairseq data
            try:
                _, self.tokenizer = create_dual_decoder_model_from_fairseq_data()
                print("Created fallback tokenizer from Fairseq data!")
            except Exception as e2:
                print(f"Error creating fallback tokenizer: {e2}")
                sys.exit(1)
    
    def translate_hindi_to_kinnauri(
        self,
        text: str,
        max_length: int = 512,
        num_beams: int = 5,
        show_attention: bool = False
    ) -> str:
        """
        Translate Hindi text to Kinnauri.
        
        Args:
            text: Input Hindi text
            max_length: Maximum output length
            num_beams: Number of beams for beam search
            show_attention: Whether to show attention weights
            
        Returns:
            Translated Kinnauri text
        """
        return self._translate(
            text=text,
            direction="hi_to_kp",
            max_length=max_length,
            num_beams=num_beams,
            show_attention=show_attention
        )
    
    def translate_kinnauri_to_hindi(
        self,
        text: str,
        max_length: int = 512,
        num_beams: int = 5,
        show_attention: bool = False
    ) -> str:
        """
        Translate Kinnauri text to Hindi.
        
        Args:
            text: Input Kinnauri text
            max_length: Maximum output length
            num_beams: Number of beams for beam search
            show_attention: Whether to show attention weights
            
        Returns:
            Translated Hindi text
        """
        return self._translate(
            text=text,
            direction="kp_to_hi",
            max_length=max_length,
            num_beams=num_beams,
            show_attention=show_attention
        )
    
    def _translate(
        self,
        text: str,
        direction: str,
        max_length: int,
        num_beams: int,
        show_attention: bool
    ) -> str:
        """
        Internal translation method.
        
        Args:
            text: Input text
            direction: Translation direction ('hi_to_kp' or 'kp_to_hi')
            max_length: Maximum output length
            num_beams: Number of beams
            show_attention: Whether to show attention
            
        Returns:
            Translated text
        """
        # Tokenize input
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length
        )
        
        # Move to device
        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)
        
        # Translate based on direction
        with torch.no_grad():
            if direction == "hi_to_kp":
                outputs = self.model.generate_kp(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_length=max_length,
                    num_beams=num_beams,
                    return_dict_in_generate=True,
                    output_scores=True,
                    output_attentions=show_attention
                )
            elif direction == "kp_to_hi":
                outputs = self.model.generate_hi(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_length=max_length,
                    num_beams=num_beams,
                    return_dict_in_generate=True,
                    output_scores=True,
                    output_attentions=show_attention
                )
            else:
                raise ValueError(f"Invalid direction: {direction}")
        
        # Decode output
        translated_text = self.tokenizer.decode(
            outputs[0], 
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True
        )
        
        return translated_text.strip()
    
    def translate_batch(
        self,
        texts: List[str],
        direction: str,
        max_length: int = 512,
        num_beams: int = 5,
        batch_size: int = 8
    ) -> List[str]:
        """
        Translate a batch of texts.
        
        Args:
            texts: List of input texts
            direction: Translation direction ('hi_to_kp' or 'kp_to_hi')
            max_length: Maximum output length
            num_beams: Number of beams
            batch_size: Batch size for processing
            
        Returns:
            List of translated texts
        """
        translations = []
        
        # Process in batches
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_translations = []
            
            for text in batch_texts:
                if direction == "hi_to_kp":
                    translation = self.translate_hindi_to_kinnauri(
                        text, max_length, num_beams
                    )
                elif direction == "kp_to_hi":
                    translation = self.translate_kinnauri_to_hindi(
                        text, max_length, num_beams
                    )
                else:
                    raise ValueError(f"Invalid direction: {direction}")
                
                batch_translations.append(translation)
            
            translations.extend(batch_translations)
            
            print(f"Processed batch {i//batch_size + 1}/{(len(texts)-1)//batch_size + 1}")
        
        return translations
    
    def interactive_mode(self):
        """Run interactive translation mode."""
        print("\n" + "="*80)
        print("HINDI ↔ KINNAURI NEURAL MACHINE TRANSLATION")
        print("Shared Encoder Dual Decoder Model")
        print("="*80)
        print("Commands:")
        print("  hi→kp : Translate Hindi to Kinnauri")
        print("  kp→hi : Translate Kinnauri to Hindi")
        print("  quit   : Exit the program")
        print("-"*80)
        
        while True:
            try:
                user_input = input("\nEnter command (hi→kp/kp→hi/quit): ").strip()
                
                if user_input.lower() in ['quit', 'q', 'exit']:
                    print("Goodbye!")
                    break
                
                if user_input.lower() == 'hi→kp':
                    text = input("Enter Hindi text: ").strip()
                    if text:
                        translation = self.translate_hindi_to_kinnauri(text)
                        print(f"\nHindi:    {text}")
                        print(f"Kinnauri: {translation}\n")
                
                elif user_input.lower() == 'kp→hi':
                    text = input("Enter Kinnauri text: ").strip()
                    if text:
                        translation = self.translate_kinnauri_to_hindi(text)
                        print(f"\nKinnauri: {text}")
                        print(f"Hindi:     {translation}\n")
                
                else:
                    print("Invalid command. Please try again.")
                    
            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}")
    
    def evaluate_model(self):
        """Evaluate model performance on test examples."""
        print("\n" + "="*80)
        print("MODEL EVALUATION")
        print("="*80)
        
        # Test examples
        test_examples = [
            # Hindi → Kinnauri
            ("नमस्ते", "hi_to_kp"),
            ("आप कैसे हैं", "hi_to_kp"),
            ("मैं ठीक हूं", "hi_to_kp"),
            
            # Kinnauri → Hindi
            ("नमस्कार", "kp_to_hi"),
            ("तूं कूँ", "kp_to_hi"),
            ("बिह लाय", "kp_to_hi"),
        ]
        
        print("Testing model on example translations:")
        print("-"*80)
        
        for text, direction in test_examples:
            try:
                if direction == "hi_to_kp":
                    translation = self.translate_hindi_to_kinnauri(text)
                    print(f"Hindi:     {text}")
                    print(f"Kinnauri:  {translation}")
                elif direction == "kp_to_hi":
                    translation = self.translate_kinnauri_to_hindi(text)
                    print(f"Kinnauri:  {text}")
                    print(f"Hindi:     {translation}")
                print("-"*40)
                
            except Exception as e:
                print(f"Error translating '{text}': {e}")
                print("-"*40)
    
    def model_info(self):
        """Display model information."""
        print("\n" + "="*80)
        print("MODEL INFORMATION")
        print("="*80)
        print(f"Model Path: {self.model_path}")
        print(f"Tokenizer Path: {self.tokenizer_path}")
        print(f"Device: {self.device}")
        print(f"Model Type: {type(self.model).__name__}")
        
        # Model configuration
        config = self.model.config
        print(f"\nArchitecture:")
        print(f"  Encoder Layers: {config.encoder_layers}")
        print(f"  Decoder Layers: {config.decoder_layers}")
        print(f"  Hidden Dimension: {config.d_model}")
        print(f"  Attention Heads: {config.encoder_attention_heads}")
        print(f"  Feed-forward Dimension: {config.encoder_ffn_dim}")
        
        print(f"\nVocabulary:")
        print(f"  Source Vocab Size: {config.src_vocab_size}")
        print(f"  Hindi Target Vocab Size: {config.tgt_vocab_size_hi}")
        print(f"  Kinnauri Target Vocab Size: {config.tgt_vocab_size_kp}")
        print(f"  Shared Embeddings: {config.share_encoder_embeddings}")
        
        print(f"\nRegularization:")
        print(f"  Dropout: {config.dropout}")
        print(f"  Attention Dropout: {config.attention_dropout}")
        print(f"  Activation Dropout: {config.activation_dropout}")


def main():
    """Main function for inference script."""
    parser = argparse.ArgumentParser(description="Hindi ↔ Kinnauri NMT Inference")
    
    parser.add_argument("--model-path", required=True,
                       help="Path to trained model directory")
    parser.add_argument("--tokenizer-path", 
                       help="Path to tokenizer (optional, defaults to model path)")
    parser.add_argument("--device", choices=['cuda', 'cpu', 'auto'], default='auto',
                       help="Device to use for inference")
    parser.add_argument("--mode", choices=['interactive', 'batch', 'evaluate', 'info'],
                       default='interactive', help="Mode of operation")
    
    # Batch mode arguments
    parser.add_argument("--input-file", help="Input file for batch translation")
    parser.add_argument("--output-file", help="Output file for batch results")
    parser.add_argument("--direction", choices=['hi_to_kp', 'kp_to_hi'],
                       help="Translation direction for batch mode")
    parser.add_argument("--max-length", type=int, default=512,
                       help="Maximum output length")
    parser.add_argument("--num-beams", type=int, default=5,
                       help="Number of beams for beam search")
    parser.add_argument("--batch-size", type=int, default=8,
                       help="Batch size for batch processing")
    
    args = parser.parse_args()
    
    # Initialize inference system
    try:
        nmt = NMTInference(
            model_path=args.model_path,
            tokenizer_path=args.tokenizer_path,
            device=args.device if args.device != 'auto' else None
        )
    except Exception as e:
        print(f"Error initializing inference: {e}")
        sys.exit(1)
    
    # Run in specified mode
    if args.mode == 'interactive':
        nmt.interactive_mode()
    
    elif args.mode == 'info':
        nmt.model_info()
    
    elif args.mode == 'evaluate':
        nmt.evaluate_model()
    
    elif args.mode == 'batch':
        if not args.input_file or not args.output_file or not args.direction:
            print("Error: batch mode requires --input-file, --output-file, and --direction")
            sys.exit(1)
        
        # Read input file
        try:
            with open(args.input_file, 'r', encoding='utf-8') as f:
                input_texts = [line.strip() for line in f if line.strip()]
        except Exception as e:
            print(f"Error reading input file: {e}")
            sys.exit(1)
        
        print(f"Translating {len(input_texts)} texts from {args.direction}...")
        
        # Translate batch
        translations = nmt.translate_batch(
            texts=input_texts,
            direction=args.direction,
            max_length=args.max_length,
            num_beams=args.num_beams,
            batch_size=args.batch_size
        )
        
        # Write output file
        try:
            with open(args.output_file, 'w', encoding='utf-8') as f:
                for translation in translations:
                    f.write(translation + '\n')
            print(f"Translations saved to {args.output_file}")
        except Exception as e:
            print(f"Error writing output file: {e}")
            sys.exit(1)


if __name__ == "__main__":
    main()