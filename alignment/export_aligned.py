"""Apply trained alignment heads to the released BEATs / T5 features and write new feature
folders that AM-DETR's loader (src/dataset.py) reads unchanged.

Two variants (--mode):
  aligned_raw  (default, run R5):  audio 768 + 512 = 1280-d per frame,  text 768 + 512 = 1280-d
  aligned_only (optional, R10):    audio 512-d per frame,               text 512-d

How the two halves are balanced
  Audio: the loader L2-normalizes each concatenated frame. We store
         [ normalize(raw BEATs frame) , normalize(aligned frame) ]
         so after the loader's normalization each half carries exactly the same weight.
         (If the folders were listed separately instead, e.g. --feature_model_audio BEATs BEATsAl,
         the raw BEATs half would keep its own, larger scale and drown out the aligned half.)
  Text:  the loader averages tokens and does NOT normalize. We store a single row
         [ mean raw T5 vector , normalize(aligned) * ||mean raw T5 vector|| ]
         so the raw half is exactly what M4 sees and the aligned half has the same length.
         The text head is linear on the mean T5 vector, as in training.

Outputs (same layout and keys as the released folders):
  <feat_root>/<dataset>/BEATsAl/BEATsAl_audio/<vid>.npz      key "features"           (T, D) float16
  <feat_root>/<dataset>/T5Al/T5Al_text/qid<qid>.npz          key "last_hidden_state"  (1, D) float32
  (float16 halves the disk size; the loader casts audio to float32 on load.)

Runtime: CPU is enough. It's a small MLP over about 2.2M Clotho-Moment frames, mostly file reading.
Expect roughly 5-15 min for Clotho-Moment train+val and about 1 min for CASTELLA.

Usage (from the repo root, after the released features are under features/):
  python alignment/export_aligned.py --heads alignment/heads/d512_fixT_crop_mlp.pt
  python alignment/export_aligned.py --heads alignment/heads/d512_fixT_crop_mlp.pt --mode aligned_only
It prints the config entries to add to config.yml and config_pretraining.yml.
"""

import argparse
import glob
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from alignment.train_alignment import AlignmentHeads  # noqa: E402

DATASETS = ("castella", "clotho_moment")


def load_heads(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    c = ck["config"]
    m = AlignmentHeads(dim=c["dim"], audio_head=c["audio_head"], learn_temp=c["learn_temp"], temp=c["temp"])
    m.load_state_dict(ck["state_dict"])
    return m.eval(), c


@torch.no_grad()
def export_audio(model, src_dir, dst_dir, mode):
    os.makedirs(dst_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(src_dir, "*.npz")))
    dim = None
    for f in tqdm(files, desc=f"audio {os.path.basename(os.path.dirname(dst_dir))}"):
        out = os.path.join(dst_dir, os.path.basename(f))
        if os.path.exists(out):
            continue
        raw = F.normalize(torch.from_numpy(np.load(f)["features"]).float(), dim=-1)     # as in training
        al = F.normalize(model.audio.forward_frames(raw), dim=-1)
        feats = torch.cat([raw, al], -1) if mode == "aligned_raw" else al
        dim = feats.shape[1]
        np.savez(out, features=feats.numpy().astype(np.float16))
    return len(files), dim


@torch.no_grad()
def export_text(model, src_dir, dst_dir, mode):
    os.makedirs(dst_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(src_dir, "qid*.npz")))
    dim = None
    for f in tqdm(files, desc=f"text  {os.path.basename(os.path.dirname(dst_dir))}"):
        out = os.path.join(dst_dir, os.path.basename(f))
        if os.path.exists(out):
            continue
        raw = torch.from_numpy(np.load(f)["last_hidden_state"]).float().mean(0)          # (768,), what M4 sees
        al = model.text(raw) * raw.norm()                                                # unit length, then scaled
        feats = torch.cat([raw, al]) if mode == "aligned_raw" else al
        dim = feats.shape[0]
        np.savez(out, last_hidden_state=feats[None].numpy().astype(np.float32))
    return len(files), dim


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--heads", required=True, help="heads.pt from train_alignment.py")
    ap.add_argument("--feat_root", default="features", help="folder holding <dataset>/BEATs and <dataset>/T5")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--mode", choices=["aligned_raw", "aligned_only"], default="aligned_raw")
    # A7: source = fine-tuned BEATs (BEATsFT) and output names BEATsFTAl / T5FTAl. Defaults = A2 (BEATs -> BEATsAl).
    ap.add_argument("--src_audio", default="BEATs", help="raw audio folder under <dataset>/ (BEATs or BEATsFT)")
    ap.add_argument("--src_text", default="T5", help="raw text folder under <dataset>/ (T5)")
    ap.add_argument("--a_name", help="output audio folder name (default BEATsAl / BEATsAlOnly)")
    ap.add_argument("--t_name", help="output text folder name (default T5Al / T5AlOnly)")
    args = ap.parse_args()

    model, cfg = load_heads(args.heads)
    a_name, t_name = ("BEATsAl", "T5Al") if args.mode == "aligned_raw" else ("BEATsAlOnly", "T5AlOnly")
    a_name, t_name = args.a_name or a_name, args.t_name or t_name
    print(f"heads: {args.heads}  (dim {cfg['dim']}, {cfg['audio_head']})  mode: {args.mode}")

    dims = {}
    for ds in args.datasets:
        root = os.path.join(args.feat_root, ds)
        a_src = os.path.join(root, args.src_audio, f"{args.src_audio}_audio")
        t_src = os.path.join(root, args.src_text, f"{args.src_text}_text")
        for p in (a_src, t_src):
            if not os.path.isdir(p):
                sys.exit(f"missing {p}: fetch and link the released features first")
        na, da = export_audio(model, a_src, os.path.join(root, a_name, f"{a_name}_audio"), args.mode)
        nt, dt = export_text(model, t_src, os.path.join(root, t_name, f"{t_name}_text"), args.mode)
        print(f"{ds}: {na} audio files, {nt} query files")
        dims = {"a": da or dims.get("a"), "t": dt or dims.get("t")}

    a_dim = dims["a"] or (768 + cfg["dim"] if args.mode == "aligned_raw" else cfg["dim"])
    t_dim = dims["t"] or (768 + cfg["dim"] if args.mode == "aligned_raw" else cfg["dim"])
    print("\nAdd under '# feature-specific config' in BOTH config.yml (castella) and config_pretraining.yml"
          " (clotho_moment), changing the dataset folder name to match:\n")
    for ds in ("castella", "clotho_moment"):
        print(f"# --- {'config.yml' if ds == 'castella' else 'config_pretraining.yml'} ---")
        print(f"{a_name}:\n  ctx_mode: audio_tef\n  a_feat_dir: features/{ds}/{a_name}/{a_name}_audio\n"
              f"  a_feat_type: {a_name}\n  a_feat_dim: {a_dim}\n")
        print(f"{t_name}:\n  ctx_mode: audio_tef\n  t_feat_dir: features/{ds}/{t_name}/{t_name}_text\n"
              f"  t_feat_type: {t_name}\n  t_feat_dim: {t_dim}\n")
    print(f"Train with:  --feature_model_audio {a_name} --feature_model_text {t_name}")


if __name__ == "__main__":
    main()