# HuggingFace Transformers NMT for Hindi ↔ Kinnauri Translation

This implementation provides a modern, HuggingFace-compatible Neural Machine Translation system for Hindi ↔ Kinnauri languages.

## Architecture Overview

### Shared Encoder with Dual Decoders

Our implementation uses an innovative **shared encoder with dual decoder** architecture:

```
Input Text (Hindi/Kinnauri)
        ↓
   Shared Encoder
    (4 layers, 600 hidden dim)
        ↓
┌─────────────────┬─────────────────┐
│   Hindi Decoder │ Kinnauri Decoder │
│   (4 layers)   │   (4 layers)   │
│  Hindi Output   │ Kinnauri Output │
└─────────────────┴─────────────────┘
        ↓
   Translated Text
```

### Key Advantages

1. **Shared Representation Learning**: The encoder learns common linguistic features shared between both languages
2. **Language-Specific Generation**: Separate decoders capture language-specific patterns and vocabulary
3. **Efficient Training**: Single model handles both translation directions
4. **Memory Efficiency**: Shared parameters reduce memory usage compared to two separate models
5. **Easy Direction Switching**: Seamlessly switch between Hindi→Kinnauri and Kinnauri→Hindi

## Files Overview

### Core Implementation
- **`hf_dual_decoder_nmt.py`**: Main model implementation with shared encoder and dual decoders
- **`train_dual_decoder_nmt.py`**: Training script using HuggingFace Seq2SeqTrainer
- **`hf_nmt_inference.py`**: Inference script with interactive and batch modes
- **`hf_nmt_config.json`**: Configuration file with hyperparameters and settings

### Key Classes

#### `SharedEncoderDualDecoderModel`
The main model class featuring:
- **SharedEncoderBert**: Common BERT-based encoder
- **LanguageSpecificDecoder**: Separate decoders for Hindi and Kinnauri
- **Bidirectional Support**: Handles both translation directions in one model

#### `SharedEncoderDualDecoderConfig`
Configuration class with parameters:
- **Architecture**: 4 layers, 600 hidden dim, 4 attention heads (matching Fairseq)
- **Vocabulary**: 36K tokens with shared embeddings option
- **Regularization**: 0.3 dropout, 0.1 attention dropout
- **Generation**: Beam search with early stopping

## Usage Examples

### Model Creation

```python
from hf_dual_decoder_nmt import create_dual_decoder_model_from_fairseq_data

# Create model with existing Fairseq data
model, tokenizer = create_dual_decoder_model_from_fairseq_data(
    dict_path_hi="data/bin/final_hikp/dict.hi.txt",
    dict_path_kp="data/bin/final_hikp/dict.kp.txt",
    encoder_layers=4,
    decoder_layers=4,
    d_model=600,
    share_encoder_embeddings=True
)
```

### Translation

```python
# Hindi to Kinnauri
kp_translation = model.generate_kp(
    input_ids=encoded_input["input_ids"],
    attention_mask=encoded_input["attention_mask"],
    max_length=512,
    num_beams=5
)

# Kinnauri to Hindi  
hi_translation = model.generate_hi(
    input_ids=encoded_input["input_ids"],
    attention_mask=encoded_input["attention_mask"],
    max_length=512,
    num_beams=5
)
```

### Interactive Inference

```bash
python hf_nmt_inference.py \
    --model-path checkpoints/hf_dual_decoder \
    --mode interactive
```

### Batch Translation

```bash
python hf_nmt_inference.py \
    --model-path checkpoints/hf_dual_decoder \
    --mode batch \
    --direction hi_to_kp \
    --input-file hindi_sentences.txt \
    --output-file kinnauri_translations.txt
```

## Training

### Command Line Training

```bash
python train_dual_decoder_nmt.py \
    --train-hi data/fairseq/train.hi \
    --train-kp data/fairseq/train.kp \
    --valid-hi data/fairseq/valid.hi \
    --valid-kp data/fairseq/valid.kp \
    --dict-hi data/bin/final_hikp/dict.hi.txt \
    --dict-kp data/bin/final_hikp/dict.kp.txt \
    --output-dir checkpoints/hf_dual_decoder \
    --batch-size 16 \
    --learning-rate 5e-4 \
    --num-epochs 10
```

### Training Features

- **Dual Direction Training**: Randomly samples both translation directions each batch
- **Seq2SeqTrainer**: Uses HuggingFace's optimized trainer
- **Early Stopping**: Prevents overfitting with validation monitoring
- **TensorBoard Logging**: Real-time training visualization
- **Checkpointing**: Automatic model saving and best model selection

## Configuration

### Model Architecture (matching Fairseq)

```json
{
  "encoder_layers": 4,
  "decoder_layers": 4, 
  "d_model": 600,
  "encoder_ffn_dim": 1200,
  "decoder_ffn_dim": 1200,
  "encoder_attention_heads": 4,
  "decoder_attention_heads": 4,
  "dropout": 0.3,
  "attention_dropout": 0.1,
  "activation_dropout": 0.1,
  "share_encoder_embeddings": true
}
```

### Training Hyperparameters

```json
{
  "learning_rate": 5e-4,
  "weight_decay": 0.01,
  "warmup_steps": 1000,
  "batch_size": 16,
  "num_epochs": 10,
  "gradient_clip_norm": 1.0,
  "label_smoothing": 0.1
}
```

## Data Integration

### Fairseq Compatibility

The implementation is fully compatible with existing Fairseq data:

- **Vocabulary**: Direct loading from Fairseq dictionary files
- **Data Format**: Uses existing parallel text files
- **Tokenization**: Space-separated word tokenization (same as Fairseq)
- **Special Tokens**: Compatible with Fairseq special token indices

### Data Pipeline

1. **Preprocessing**: Existing scripts (`preprocess_fairseq.py`) remain unchanged
2. **Vocabulary**: Direct loading from `dict.hi.txt` and `dict.kp.txt`
3. **Training**: New HF-based training with same data
4. **Evaluation**: Compatible with existing evaluation scripts

## Inference Modes

### Interactive Mode
- Real-time translation interface
- Switch between Hindi→Kinnauri and Kinnauri→Hindi
- Immediate feedback and error handling

### Batch Mode
- File-based batch translation
- Efficient processing of multiple sentences
- Configurable batch sizes

### Evaluation Mode
- Built-in test examples
- Performance validation
- Error analysis

## Integration with Existing Workflow

### Step 1: Data Preparation (unchanged)
```bash
python preprocess_fairseq.py  # Creates train/valid/test splits
```

### Step 2: Model Training (new HF approach)
```bash
python train_dual_decoder_nmt.py  # HF-based training
```

### Step 3: Inference (new HF approach)
```bash
python hf_nmt_inference.py  # HF-based inference
```

### Step 4: Evaluation (compatible)
```bash
# Existing evaluation scripts work with HF model outputs
python generate_for_sacrebleu.py  # Uses model outputs for BLEU scoring
```

## Performance Considerations

### Memory Usage
- **Shared Parameters**: ~50% reduction vs. two separate models
- **Efficient Attention**: Cross-attention between encoder and decoder
- **Gradient Memory**: Optimized for both directions

### Training Speed
- **Dual Batches**: Each batch trains both directions
- **Shared Computation**: Encoder processing reused
- **Faster Convergence**: Shared representations learn faster

### Translation Quality
- **Shared Knowledge**: Encoder learns both languages simultaneously
- **Language Specificity**: Decoders capture unique patterns
- **Beam Search**: Improved generation quality

## Advanced Features

### Custom Generation Strategies
```python
# Custom beam search
outputs = model.generate_kp(
    input_ids=input_ids,
    num_beams=10,
    length_penalty=1.2,
    early_stopping=True,
    no_repeat_ngram_size=3
)
```

### Attention Visualization
```python
# Get attention weights
outputs = model.generate_kp(
    input_ids=input_ids,
    output_attentions=True
)

# Access attention weights
attention_weights = outputs.attentions
```

### Model Exporting
```python
# Save model for deployment
model.save_pretrained("deployment_model")
tokenizer.save_pretrained("deployment_model")

# Load for inference
model = SharedEncoderDualDecoderModel.from_pretrained("deployment_model")
```

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**:
   - Reduce batch size
   - Use gradient accumulation
   - Enable mixed precision (fp16)

2. **Slow Training**:
   - Increase learning rate slightly
   - Check data quality
   - Verify vocabulary coverage

3. **Poor Translation Quality**:
   - Increase number of beams
   - Adjust length penalty
   - Train for more epochs

### Debug Mode

```python
# Enable detailed logging
import logging
logging.basicConfig(level=logging.DEBUG)

# Check model forward pass
with torch.no_grad():
    outputs = model(
        input_ids=input_ids,
        target_language="kp",
        output_hidden_states=True,
        output_attentions=True
    )
    print(f"Output shapes: {[k: v.shape if hasattr(v, 'shape') else type(v) for k, v in outputs.items()]}")
```

## Future Extensions

### Multilingual Support
- Add more language decoders
- Multi-way translation capabilities
- Cross-lingual transfer learning

### Advanced Architectures
- Transformer variants (RoBERTa, DeBERTa)
- Adapter-based fine-tuning
- Sparse attention mechanisms

### Optimization
- Model distillation for faster inference
- Quantization for mobile deployment
- Knowledge distillation

## Comparison with Fairseq

| Feature | Fairseq | HuggingFace Implementation |
|----------|-----------|---------------------------|
| Training | Custom training loop | Seq2SeqTrainer |
| Ecosystem | Standalone | HF ecosystem |
| Deployment | Manual | Easy sharing/loading |
| Monitoring | Basic | TensorBoard/W&B |
| Optimization | Manual | Automatic mixed precision |
| Community | Limited | Active community |
| Documentation | Academic | User-friendly |

## Quick Start

1. **Install Dependencies**:
   ```bash
   pip install transformers datasets torch accelerate
   ```

2. **Prepare Data**:
   ```bash
   python preprocess_fairseq.py
   ```

3. **Train Model**:
   ```bash
   python train_dual_decoder_nmt.py --output-dir my_model
   ```

4. **Translate**:
   ```bash
   python hf_nmt_inference.py --model-path my_model --mode interactive
   ```

This HuggingFace implementation provides a modern, maintainable, and extensible NMT system while maintaining full compatibility with the existing Hindi ↔ Kinnauri translation pipeline.