"""BEATs feature extraction that reproduces Chunarkar et al.'s released features exactly.

Recipe (verified Dec 5, 2026: per-frame cosine 1.000 against the released Clotho-Moment features):
  1. Load audio with librosa.load(path, sr=16000)  (librosa's default soxr_hq resampler, mono)
  2. Cut into non-overlapping 1 s windows starting at t = 0; zero-pad the last partial window
  3. Run the self-supervised BEATs_iter3+ (AS2M) checkpoint on each window
  4. Average the output tokens of each window  ->  one 768-d vector per second
  5. Save as <stem>.npz with key "features", shape (T, 768), float32
     (the same layout src/dataset.py reads)

Usage as a library:
    from feature_extraction.extract_beats import load_beats, extract_file
    model = load_beats()
    feats = extract_file(model, "clip.wav")          # torch.Tensor (T, 768)

Usage from the command line:
    python feature_extraction/extract_beats.py --audio_dir /content/data/clotho/development \
        --out_dir features/clotho/BEATs/BEATs_audio
    # check a few files against released features:
    python feature_extraction/extract_beats.py --audio_dir <dir> --out_dir <tmp> \
        --verify_dir features/clotho_moment/BEATs/BEATs_audio --limit 5
"""

import argparse
import glob
import math
import os
import sys

import librosa
import numpy as np
import requests
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

SR = 16000
WINDOW = SR                     # 1 s windows, 1 s hop
AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg")
BEATS_CODE_URL = "https://raw.githubusercontent.com/microsoft/unilm/master/beats/{}"
# The official Microsoft download link is dead (Dec 2026); this Hugging Face mirror's
# weights reproduce the released features exactly, which confirms they are the right file.
CKPT_REPO, CKPT_FILE = "alibabasglab/beats", "BEATs_iter3_plus_AS2M.pt"


def _import_beats(cache_dir):
    """Fetch Microsoft's BEATs model code once, then import it."""
    os.makedirs(cache_dir, exist_ok=True)
    for f in ("BEATs.py", "backbone.py", "modules.py"):
        path = os.path.join(cache_dir, f)
        if not os.path.exists(path):
            r = requests.get(BEATS_CODE_URL.format(f), timeout=60)
            r.raise_for_status()
            with open(path, "w") as fh:
                fh.write(r.text)
    if cache_dir not in sys.path:
        sys.path.insert(0, cache_dir)
    from BEATs import BEATs, BEATsConfig
    return BEATs, BEATsConfig


def load_beats(device=None, cache_dir=os.path.expanduser("~/.cache/beats_code")):
    """Load the self-supervised BEATs_iter3+ (AS2M) encoder in eval mode."""
    from huggingface_hub import hf_hub_download
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    BEATs, BEATsConfig = _import_beats(cache_dir)
    # weights_only=True: the checkpoint comes from a community mirror, so refuse anything
    # that is not plain tensors and settings.
    ck = torch.load(hf_hub_download(CKPT_REPO, CKPT_FILE), map_location="cpu", weights_only=True)
    model = BEATs(BEATsConfig(ck["cfg"]))
    model.load_state_dict(ck["model"])
    model.predictor = None      # encoder output (768-d), not classification logits
    return model.eval().to(device)


def load_audio(path):
    """Mono float32 waveform at 16 kHz, resampled exactly as the released features were."""
    y, _ = librosa.load(path, sr=SR, mono=True)
    return torch.from_numpy(y)


@torch.no_grad()
def beats_per_window(model, wav, max_windows_per_batch=256):
    """(n_samples,) waveform -> (T, 768) features, one per 1 s window, T = ceil(duration)."""
    device = next(model.parameters()).device
    T = max(1, math.ceil(wav.shape[0] / WINDOW))
    windows = F.pad(wav, (0, T * WINDOW - wav.shape[0])).view(T, WINDOW)
    out = []
    for i in range(0, T, max_windows_per_batch):
        w = windows[i:i + max_windows_per_batch].to(device)
        feats, _ = model.extract_features(w, padding_mask=torch.zeros_like(w, dtype=torch.bool))
        out.append(feats.mean(1).float().cpu())
    return torch.cat(out)


def extract_file(model, path):
    return beats_per_window(model, load_audio(path))


def save_npz(feats, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez(out_path, features=feats.numpy().astype(np.float32))


def stem(path):
    return os.path.splitext(os.path.basename(path))[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio_dir", required=True, help="folder searched recursively for audio files")
    ap.add_argument("--out_dir", required=True, help="where <stem>.npz files are written")
    ap.add_argument("--verify_dir", help="optional: folder of released .npz files to compare against")
    ap.add_argument("--limit", type=int, help="process only the first N files")
    args = ap.parse_args()

    files = sorted(p for p in glob.glob(os.path.join(args.audio_dir, "**", "*"), recursive=True)
                   if p.lower().endswith(AUDIO_EXTS))[: args.limit]
    print(f"{len(files)} audio files")
    model = load_beats()

    cos_means = []
    for p in tqdm(files):
        out_path = os.path.join(args.out_dir, stem(p) + ".npz")
        if os.path.exists(out_path) and not args.verify_dir:
            continue                                   # resume after a disconnect
        feats = extract_file(model, p)
        save_npz(feats, out_path)
        if args.verify_dir:
            ref_path = os.path.join(args.verify_dir, stem(p) + ".npz")
            if os.path.exists(ref_path):
                ref = torch.from_numpy(np.load(ref_path)["features"]).float()
                T = min(len(ref), len(feats))
                cos = F.cosine_similarity(feats[:T], ref[:T], dim=-1)
                cos_means.append(cos.mean().item())
                print(f"{stem(p)}: T ours/theirs {len(feats)}/{len(ref)}, cos mean {cos.mean():.4f}, min {cos.min():.4f}")
    if args.verify_dir:
        print(f"verified {len(cos_means)} files, mean cosine {np.mean(cos_means) if cos_means else float('nan'):.4f}")


if __name__ == "__main__":
    main()