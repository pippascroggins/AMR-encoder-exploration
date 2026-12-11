"""BEATs feature extraction that reproduces Chunarkar et al.'s released features exactly.

Recipe (verified Dec 5, 2026: per-frame cosine 1.000 against the released Clotho-Moment features):
  1. Load audio with librosa.load(path, sr=16000)  (librosa's default soxr_hq resampler, mono)
  2. Cut into non-overlapping 1 s windows starting at t = 0; zero-pad the last partial window
  3. Run the self-supervised BEATs_iter3+ (AS2M) checkpoint on each window
  4. Average the output tokens of each window  ->  one 768-d vector per second
  5. Save as <stem>.npz with key "features", shape (T, 768), float32
     (the same layout src/dataset.py reads)

A7 additions (fine-tuned encoder and Clotho-Moment file names):
  --ft_weights  best_beats_ft.pt from alignment/finetune_beats.py. The option stored in the file is applied.
  --name_mode clotho_moment  Clotho-Moment audio is City_a_b.wav with a, b in tenths of a second;
                the feature file is City_{a/10:.1f}_{b/10:.1f}.npz (released naming).
  Writes are atomic, a manifest is kept, and a DONE marker is written only when every file exists.

Usage as a library:
    from feature_extraction.extract_beats import load_beats, extract_file
    model = load_beats()                                  # or load_beats(ft_weights="best_beats_ft.pt")
    feats = extract_file(model, "clip.wav")               # torch.Tensor (T, 768)

Usage from the command line:
    python feature_extraction/extract_beats.py --audio_dir /content/data/clotho/development \
        --out_dir features/clotho/BEATs/BEATs_audio
    # check a few files against released features:
    python feature_extraction/extract_beats.py --audio_dir <dir> --out_dir <tmp> \
        --verify_dir features/clotho_moment/BEATs/BEATs_audio --limit 5
    # A7: fine-tuned encoder on Clotho-Moment
    python feature_extraction/extract_beats.py --audio_dir /content/clotho_moment_audio/train \
        --out_dir /content/features_ft/clotho_moment/BEATsFT/BEATsFT_audio \
        --ft_weights /content/drive/MyDrive/amr_runs/A7_beats_ft/top2/best_beats_ft.pt \
        --name_mode clotho_moment
"""

import argparse
import glob
import json
import math
import os
import sys

import librosa
import numpy as np
import requests
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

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


def load_beats(device=None, cache_dir=os.path.expanduser("~/.cache/beats_code"), ft_weights=None):
    """Load the self-supervised BEATs_iter3+ (AS2M) encoder in eval mode.

    ft_weights: optional A7 fine-tuning file; its trainable tensors are loaded on top of the base weights.
    """
    from huggingface_hub import hf_hub_download
    if device is None:
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    BEATs, BEATsConfig = _import_beats(cache_dir)
    # weights_only=True: the checkpoint comes from a community mirror, so refuse anything
    # that is not plain tensors and settings.
    ck = torch.load(hf_hub_download(CKPT_REPO, CKPT_FILE), map_location="cpu", weights_only=True)
    model = BEATs(BEATsConfig(ck["cfg"]))
    model.load_state_dict(ck["model"])
    model.predictor = None      # encoder output (768-d), not classification logits
    if ft_weights:
        from feature_extraction.beats_ft import load_ft
        load_ft(model, ft_weights)
    return model.eval().to(device)


def load_audio(path):
    """Mono float32 waveform at 16 kHz, resampled exactly as the released features were."""
    y, _ = librosa.load(path, sr=SR, mono=True)
    return torch.from_numpy(y)


def to_windows(wav):
    """(n_samples,) waveform -> (T, 16000) non-overlapping 1 s windows, last one zero-padded."""
    T = max(1, math.ceil(wav.shape[0] / WINDOW))
    return F.pad(wav, (0, T * WINDOW - wav.shape[0])).view(T, WINDOW)


@torch.no_grad()
def beats_per_window(model, wav, max_windows_per_batch=256):
    """(n_samples,) waveform -> (T, 768) features, one per 1 s window, T = ceil(duration)."""
    device = next(model.parameters()).device
    windows = to_windows(wav)
    out = []
    for i in range(0, windows.shape[0], max_windows_per_batch):
        w = windows[i:i + max_windows_per_batch].to(device)
        feats, _ = model.extract_features(w, padding_mask=torch.zeros_like(w, dtype=torch.bool))
        out.append(feats.mean(1).float().cpu())
    return torch.cat(out)


def extract_file(model, path):
    return beats_per_window(model, load_audio(path))


def stem(path):
    return os.path.splitext(os.path.basename(path))[0]


def feature_stem(path, name_mode="same"):
    """Name of the feature file for an audio file."""
    s = stem(path)
    if name_mode == "same":
        return s
    if name_mode == "clotho_moment":          # City_60_660 -> City_6.0_66.0
        city, a, b = s.rsplit("_", 2)
        if "." in a or "." in b:              # already in seconds
            return f"{city}_{float(a):.1f}_{float(b):.1f}"
        return f"{city}_{int(a) / 10:.1f}_{int(b) / 10:.1f}"
    raise ValueError(f"unknown name_mode {name_mode!r}")


def save_npz(feats, out_path):
    """Atomic write: a disconnect mid-save leaves no half-written file behind."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = out_path + ".part"                  # not *.npz, so a leftover is never mistaken for a feature file
    with open(tmp, "wb") as f:
        np.savez(f, features=feats.numpy().astype(np.float32))
    os.replace(tmp, out_path)


class _Audio(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return load_audio(self.paths[i])


def extract_dir(model, files, out_dir, name_mode="same", num_workers=None, verify_dir=None, write_done=True):
    """Extract every file not yet in out_dir. Resumable: finished files are skipped.
    write_done=False: for callers that extract a folder in parts and decide completeness themselves."""
    os.makedirs(out_dir, exist_ok=True)
    jobs = [(p, os.path.join(out_dir, feature_stem(p, name_mode) + ".npz")) for p in files]
    todo = [(p, o) for p, o in jobs if not os.path.exists(o)]
    print(f"{len(jobs)} files, {len(todo)} still to do -> {out_dir}")
    cos_means = []
    if todo:
        nw = num_workers if num_workers is not None else os.cpu_count()
        kw = {"prefetch_factor": 4} if nw > 0 else {}
        loader = DataLoader(_Audio([p for p, _ in todo]), batch_size=None, num_workers=nw, **kw)
        with open(os.path.join(out_dir, "manifest.tsv"), "a") as manifest:
            for (p, o), wav in tqdm(zip(todo, loader), total=len(todo), desc="extract"):
                feats = beats_per_window(model, wav)
                save_npz(feats, o)
                manifest.write(f"{os.path.basename(o)}\t{len(feats)}\n")
                manifest.flush()
                if verify_dir:
                    ref_path = os.path.join(verify_dir, os.path.basename(o))
                    if os.path.exists(ref_path):
                        ref = torch.from_numpy(np.load(ref_path)["features"]).float()
                        T = min(len(ref), len(feats))
                        cos = F.cosine_similarity(feats[:T], ref[:T], dim=-1)
                        cos_means.append(cos.mean().item())
                        print(f"{stem(p)}: T ours/theirs {len(feats)}/{len(ref)}, cos mean {cos.mean():.4f}, min {cos.min():.4f}")
    missing = [o for _, o in jobs if not os.path.exists(o)]
    if not write_done:
        pass
    elif missing:
        print(f"{len(missing)} files still missing; no DONE marker written")
    else:
        with open(os.path.join(out_dir, "DONE"), "w") as f:
            f.write(json.dumps({"files": len(jobs)}))
    if verify_dir:
        print(f"verified {len(cos_means)} files, mean cosine {np.mean(cos_means) if cos_means else float('nan'):.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio_dir", required=True, help="folder searched recursively for audio files")
    ap.add_argument("--out_dir", required=True, help="where <stem>.npz files are written")
    ap.add_argument("--name_mode", choices=["same", "clotho_moment"], default="same")
    ap.add_argument("--ft_weights", help="optional: A7 fine-tuning file (best_beats_ft.pt)")
    ap.add_argument("--verify_dir", help="optional: folder of released .npz files to compare against")
    ap.add_argument("--limit", type=int, help="process only the first N files")
    ap.add_argument("--num_workers", type=int, help="audio decoding workers (default: all CPUs)")
    ap.add_argument("--device", choices=["cuda", "mps", "cpu"], help="default: cuda, else mps (Apple silicon), else cpu")
    args = ap.parse_args()

    files = sorted(p for p in glob.glob(os.path.join(args.audio_dir, "**", "*"), recursive=True)
                   if p.lower().endswith(AUDIO_EXTS))[: args.limit]
    if not files:
        sys.exit(f"no audio files under {args.audio_dir}")
    model = load_beats(device=args.device, ft_weights=args.ft_weights)
    print("device:", next(model.parameters()).device)
    if args.ft_weights:
        os.makedirs(args.out_dir, exist_ok=True)
        meta = os.path.join(args.out_dir, "extract_meta.json")
        if not os.path.exists(meta):
            with open(meta, "w") as f:
                json.dump({"ft_weights": os.path.abspath(args.ft_weights), "name_mode": args.name_mode}, f, indent=2)
    extract_dir(model, files, args.out_dir, name_mode=args.name_mode,
                num_workers=args.num_workers, verify_dir=args.verify_dir)


if __name__ == "__main__":
    main()
    