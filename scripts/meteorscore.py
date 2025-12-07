# scripts/meteorscore_honest.py
from nltk.translate.meteor_score import meteor_score

def load_sentences(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return [line.strip() for line in f]

def tokenize(sentences):
    # Use .split() for whitespace tokenization ONLY
    return [sent.split() for sent in sentences]

# Load detokenized files (words separated by spaces)
refs = load_sentences('eval-results-kphi/ref_detok.txt')
hyps = load_sentences('eval-results-kphi/hyp_detok.txt')

# Verify they have spaces
print(f"Sample ref: '{refs[0]}'")
print(f"Sample hyp: '{hyps[0]}'")

# Tokenize
refs_tok = tokenize(refs)
hyps_tok = tokenize(hyps)

# Calculate METEOR
scores = [meteor_score([ref], hyp) for ref, hyp in zip(refs_tok, hyps_tok)]
avg_meteor = sum(scores) / len(scores)

print(f"METEOR: {avg_meteor:.4f} (0-1 scale)")
print(f"METEOR: {avg_meteor*100:.2f} (0-100 scale)")