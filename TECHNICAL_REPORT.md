# Hindi-Kinnauri Neural Machine Translation: Technical Report

**Project**: Low-Resource Neural Machine Translation for Hindi-Kinnauri Language Pair  
**Date**: December 2024  
**Framework**: Fairseq (Facebook AI Research)

---

## 1. Executive Summary

This project develops a bidirectional Neural Machine Translation (NMT) system for Hindi (hi) and Kinnauri (kp), a low-resource Tibeto-Burman language spoken in the Kinnaur district of Himachal Pradesh, India. Using a combination of parallel corpus training and backtranslation-based data augmentation, we achieved competitive translation quality despite limited training data.

### Key Results

| Direction | BLEU | chrF2 | METEOR |
|-----------|------|-------|--------|
| Hindi → Kinnauri | **25.3** | **50.5** | **6.20** |
| Kinnauri → Hindi | **21.6** | **42.8** | **5.33** |

---

## 2. Data Description

### 2.1 Original Parallel Corpus

| Dataset | Sentences | Source |
|---------|-----------|--------|
| Parallel Hindi-Kinnauri | 20,306 pairs | `data/Parallel/` |

The parallel corpus consists of aligned Hindi-Kinnauri sentence pairs covering various domains including everyday conversation, cultural texts, and general vocabulary.

### 2.2 Monolingual Data

| Language | Sentences | Source |
|----------|-----------|--------|
| Kinnauri | 43,361 | `data/Monolingual_KP` |

The monolingual Kinnauri data was used for backtranslation to augment the training corpus.

### 2.3 Data Splits

| Split | Sentences | Purpose |
|-------|-----------|---------|
| Training | 16,306 | Model training (original) |
| Validation | 2,000 | Hyperparameter tuning |
| Test | 2,000 | Final evaluation |

### 2.4 Augmented Training Data (After Backtranslation)

| Component | Sentences |
|-----------|-----------|
| Original Parallel | 16,306 |
| Synthetic (Backtranslated) | 43,056 |
| **Total Training** | **59,362** |

---

## 3. Methodology

### 3.1 Preprocessing Pipeline

1. **Text Normalization**: Unicode normalization, punctuation spacing
2. **Tokenization**: Character-level tokenization for handling morphologically rich Devanagari script
3. **Shared Vocabulary**: Joint vocabulary of 36,276 tokens across both languages
4. **Binarization**: Fairseq binary format for efficient training

### 3.2 Backtranslation Strategy

To address the low-resource challenge, we employed backtranslation:

```
┌─────────────────────────────────────────────────────────────┐
│  Step 1: Train Kp→Hi model on original parallel data        │
│  Step 2: Translate monolingual Kinnauri → synthetic Hindi   │
│  Step 3: Combine synthetic pairs with original data         │
│  Step 4: Train final Hi→Kp model on augmented data          │
└─────────────────────────────────────────────────────────────┘
```

**Backtranslation Statistics:**
- Input: 43,361 monolingual Kinnauri sentences
- Output: 43,056 synthetic Hindi-Kinnauri pairs (after filtering)
- Data augmentation factor: **3.6x** increase in training data

### 3.3 Model Architecture

We use the standard Transformer architecture with the following configuration:

| Parameter | Value |
|-----------|-------|
| Architecture | Transformer |
| Encoder Layers | 4 |
| Decoder Layers | 4 |
| Embedding Dimension | 600 |
| FFN Dimension | 1200 |
| Attention Heads | 4 |
| Dropout | 0.3 |
| Attention Dropout | 0.1 |
| Activation Dropout | 0.1 |
| **Total Parameters** | **~32 Million** |
| Model Size | 746 MB |

### 3.4 Training Configuration

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam (β₁=0.9, β₂=0.98) |
| Learning Rate | 0.0005 (peak) |
| LR Scheduler | Inverse Square Root |
| Warmup Updates | 4,000 |
| Max Updates | 15,000 |
| Batch Size | 24,576 tokens |
| Label Smoothing | 0.1 |
| Weight Decay | 0.0001 |
| Gradient Clipping | 1.0 |

### 3.5 Training Infrastructure

| Resource | Specification |
|----------|---------------|
| Platform | Modal Cloud |
| GPU | NVIDIA A10G (24GB VRAM) |
| Training Time | ~2 hours |

---

## 4. Evaluation Results

### 4.1 Automatic Metrics

Evaluation on 2,000 held-out test sentences:

| Metric | Score | Description |
|--------|-------|-------------|
| **BLEU** | 25.3 | BiLingual Evaluation Understudy |
| **chrF2** | 50.5 | Character n-gram F-score |
| **METEOR** | 6.20 | Metric for Evaluation of Translation with Explicit Ordering |
| **TER** | 59.5 | Translation Edit Rate (lower is better) |

**Note on METEOR**: The low METEOR score (6.20%) is due to the presence of `<unk>` tokens in both hypothesis and reference, and the lack of Hindi/Kinnauri language resources (stemming, synonyms) in NLTK.

### 4.2 BLEU Score Breakdown

| N-gram | Precision |
|--------|-----------|
| 1-gram | 56.3% |
| 2-gram | 41.3% |
| 3-gram | 30.3% |
| 4-gram | 21.1% |
| **Brevity Penalty** | 0.724 |

**Note**: The brevity penalty indicates the model produces translations that are 75.6% the length of references, suggesting a tendency toward shorter outputs.

### 4.3 Comparison: Kp→Hi vs Hi→Kp

| Direction | BLEU | Notes |
|-----------|------|-------|
| Kp → Hi | 27.87 | Trained on 20k parallel only |
| Hi → Kp | 25.3 | Trained on 59k (augmented) |

The Kp→Hi direction achieves slightly higher BLEU, likely because:
1. Hindi is morphologically simpler
2. The model was trained without synthetic data noise

---

## 5. Technical Challenges and Solutions

### 5.1 PyTorch 2.6 Compatibility

**Problem**: `RuntimeError: Mask Type should be defined` during inference.

**Cause**: PyTorch 2.x introduced stricter requirements for the Transformer fast path.

**Solution**: Patched `fairseq/modules/transformer_layer.py` to disable the fast path:
```python
self.can_use_fastpath = False  # Patched for PyTorch 2.x
```

### 5.2 Checkpoint Loading

**Problem**: `WeightsUnpickler error` when loading checkpoints.

**Solution**: Added safe globals registration:
```python
torch.serialization.add_safe_globals([argparse.Namespace])
```

### 5.3 Modal Deployment

**Problem**: `omegaconf` metadata incompatibility with pip ≥24.1.

**Solution**: Downgraded pip in the Modal image build:
```python
.run_commands("pip install 'pip<24.1'")
```

### 5.4 OOV Handling in Backtranslation

**Problem**: `<unk>` tokens appearing in backtranslated output.

**Solution**: Implemented punctuation tokenization in preprocessing to match training vocabulary.

---

## 6. Project Structure

```
Kinnauri/
├── data/
│   ├── Parallel/                 # Original parallel corpus
│   ├── Monolingual_KP           # Kinnauri monolingual data
│   ├── FinalParallel/           # Augmented training data
│   ├── bin/
│   │   ├── kphi_char/           # Kp→Hi binarized data
│   │   └── final_hikp/          # Hi→Kp binarized data
│   └── backtranslation/         # Synthetic data
├── checkpoints/
│   ├── kphi/                    # Kp→Hi model
│   └── final_hikp/              # Hi→Kp model (final)
├── eval-results/
│   ├── hyp.txt                  # Model translations
│   ├── ref.txt                  # Reference translations
│   └── src.txt                  # Source sentences
├── scripts/
│   ├── train_final.py           # Training script
│   ├── backtranslate_kp.py      # Backtranslation
│   ├── generate_for_sacrebleu.py # Evaluation
│   └── ...
└── modal_train_final.py         # Cloud training
```

---

## 7. Reproducibility

### 7.1 Environment Setup

```bash
# Create virtual environment
uv sync

# Patch fairseq for PyTorch 2.x compatibility
python3 -c "
path = '.venv/lib/python3.10/site-packages/fairseq/modules/transformer_layer.py'
with open(path, 'r') as f:
    lines = f.readlines()
new_lines = []
for line in lines:
    if 'self.can_use_fastpath = (' in line:
        indent = len(line) - len(line.lstrip())
        new_lines.append(' ' * indent + 'self.can_use_fastpath = False\n')
        new_lines.append(line.replace('self.can_use_fastpath = ', 'self._orig = '))
    else:
        new_lines.append(line)
with open(path, 'w') as f:
    f.writelines(new_lines)
"
```

### 7.2 Training Commands

```bash
# Preprocess data
fairseq-preprocess \
    --source-lang hi --target-lang kp \
    --trainpref data/FinalParallel/train \
    --validpref data/FinalParallel/valid \
    --testpref data/FinalParallel/test \
    --destdir data/bin/final_hikp \
    --joined-dictionary

# Train (local)
uv run scripts/train_final.py

# Train (Modal cloud)
uv run modal run modal_train_final.py
```

### 7.3 Evaluation Commands

```bash
# Generate translations
uv run scripts/generate_for_sacrebleu.py \
    --data data/bin/final_hikp \
    --path checkpoints/final_hikp/checkpoint_best.pt \
    --source-lang hi --target-lang kp

# Compute metrics
sacrebleu eval-results/ref.txt -i eval-results/hyp.txt -m bleu chrf
```

---

## 8. Limitations and Future Work

### 8.1 Current Limitations

1. **Limited Domain Coverage**: Training data may not cover all domains
2. **Brevity Bias**: Model tends to produce shorter translations (BP = 0.724)
3. **No Pretrained Initialization**: Training from scratch limits performance

### 8.2 Recommended Improvements

1. **Pretrained Models**: Initialize with mBART or IndicBART for better generalization
2. **More Monolingual Data**: Collect additional Hindi text for reverse backtranslation
3. **Iterative Backtranslation**: Multiple rounds of synthetic data generation
4. **Tagged Backtranslation**: Mark synthetic vs. real data during training
5. **Human Evaluation**: Conduct fluency and adequacy assessments

---

## 9. Conclusion

This project successfully developed a neural machine translation system for the Hindi-Kinnauri language pair, achieving:

- **BLEU 25.3** on Hi→Kp translation
- **3.6x data augmentation** via backtranslation
- **Robust training pipeline** with cloud GPU support

The system demonstrates that effective NMT is achievable for low-resource languages with careful data augmentation and appropriate model sizing.

---

## Appendix A: Sample Translations

| # | Source (Hindi) | Generated (Kinnauri) | Reference |
|---|----------------|---------------------|-----------|
| 1 | मैं डराना नहीं चाहता समझाना चाहता हूं | हाँउ सौमज़्याना चाँई सुहं । | हांऊ सुहं, बल्कि च़ाँई सुहं। |
| 2 | उनमें एक शरारती बंदर भी था | तेनोर मांज़ एकह उज़ौन्ट बांदार बिह थियोह | तेन माज़ एक उज़ौन्ट बांदार बिह थेयोस |
| 3 | मैं उसके दर्शन अवश्य करना चाहूंगी। | हांऊ तेस लाह शांमेह च़ाँई सुहं । | हांऊ तेस लाह शांमेह च़ाँई सुहं। |
| 4 | बच्चे ही बड़े होकर | छ़ेल्डु पेरेह बोडोह फिरिह देह | होयो छ़ेल्डु पेरे बोडेह फिरिह देह। |

---

## Appendix B: Software Versions

| Package | Version |
|---------|---------|
| Python | 3.10.18 |
| PyTorch | 2.9.1 |
| Fairseq | 0.12.2 |
| CUDA | 12.8 |
| sacrebleu | 2.5.1 |

---

*Report generated: December 6, 2024*
