# Feature extraction recipe

How Chunarkar et al.'s released BEATs and T5 features were made, verified by reproducing them exactly. Any features we extract (for example, for Clotho, to train the alignment heads) must follow this recipe, so they match the released CASTELLA and Clotho-Moment features the network is trained and evaluated on.

Verified Dec 5, 2026. Notebooks: `notebooks/day1_setup_and_feature_check.ipynb`, `notebooks/beats_resampler_test.ipynb`. Raw results: `results/day1/`.

## Audio: BEATs

| Step | Setting |
| --- | --- |
| Loading | `librosa.load(path, sr=16000)`: librosa's default resampler (soxr_hq), mono |
| Windowing | Non-overlapping 1 s windows starting at t = 0; the last partial window is zero-padded |
| Model | BEATs_iter3+ (AS2M), the **self-supervised** checkpoint (not the AudioSet-fine-tuned cpt2) |
| Pooling | Mean of the encoder's output tokens within each window |
| Output | `<audio stem>.npz`, key `features`, shape (T, 768), float32; T = ceil(duration in s) |

**Code:** `feature_extraction/extract_beats.py`.

**Checkpoint source:** Microsoft's official download link no longer works. The weights come from the Hugging Face mirror `alibabasglab/beats` (`BEATs_iter3_plus_AS2M.pt`). They are loaded with `weights_only=True`. Reproducing the released features exactly confirms they are the right weights.

**Verification** (5 Clotho-Moment validation recordings, against Zenodo record 20770460):

| Variant | Mean cosine |
| --- | --- |
| librosa (soxr_hq), windows from t = 0 (**the recipe**) | **1.000** (min 0.9999997) |
| torchaudio, Kaiser window | 0.995 |
| torchaudio, default resampler | 0.931 |
| scipy polyphase | 0.932 |
| Windows offset by 0.25 s / 0.5 s (librosa) | 0.968 / 0.949 |
| No resampling | 0.793 |
| Whole recording encoded once, pooled per second | 0.556 |
| AudioSet-fine-tuned checkpoint (cpt2) | about 0.05 |

The resampler is what matters: the default torchaudio resampler alone drops the match to 0.93.

## Text: T5

| Step | Setting |
| --- | --- |
| Model | `google-t5/t5-base`, encoder only (`T5EncoderModel`) |
| Tokenizer | Default settings, **including** the end-of-sentence token `</s>` |
| Output | `qid<qid>.npz`, key `last_hidden_state`, shape (L, 768) |

```python
from transformers import AutoTokenizer, T5EncoderModel
tok = AutoTokenizer.from_pretrained("google-t5/t5-base")
enc = T5EncoderModel.from_pretrained("google-t5/t5-base").eval()
ids = tok(caption, return_tensors="pt")              # adds </s> by default
feats = enc(**ids).last_hidden_state[0]              # (L, 768)
```

**Verification** (10 CASTELLA validation queries, against Zenodo record 20772071): with `</s>`, token count matches and cosine is 1.000 for every query. Without it, cosine is 0.24–0.69.

## How the training code uses these features

From `src/dataset.py`:

- **Audio:** frames are L2-normalized per frame on load, so only the direction of each vector matters, not its scale.
- **Text:** the token sequence is **averaged into a single 768-d vector** per query. The network never sees individual tokens. A text alignment head trained on mean-pooled T5 embeddings therefore matches exactly what the network receives.

## File naming notes

- Clotho-Moment audio files on Hugging Face are named `City_a_b` with a and b in **tenths of a second** (e.g. `Singapore_60_660.wav`). The matching feature file is `City_{a/10}_{b/10}.npz` (e.g. `Singapore_6.0_66.0.npz`).
- Released features: Clotho-Moment (BEATs, T5) at Zenodo record 20770460; CASTELLA at record 20772071; Chunarkar's trained checkpoints at record 21626882.