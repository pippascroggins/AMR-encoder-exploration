"""Frame-level check: do the trained alignment heads localize moments on CASTELLA, using
Chunarkar's released features, with no AM-DETR involved?

For each CASTELLA validation query:
  1. Apply the audio head to every 1 s frame (L2-normalized first, as in training and in
     src/dataset.py) and the text head to the mean T5 vector.
  2. Frame score = cosine similarity between each frame and the query.
  3. Metrics:
     - AUC: how well frame scores separate in-moment from out-of-moment seconds (0.5 = chance)
     - top-1 moment: the contiguous span with the largest total (score - mean score), found
       with a max-subarray search (no thresholds to tune). R1@0.5 and R1@0.7 against the
       ground-truth windows, the same IoU rule as the task metric.
Untrained heads (same architecture, random init) are the baseline.

Usage (from the repo root):
  # first time: fetch just the CASTELLA validation features (about 213 recordings) from Zenodo
  python alignment/frame_check.py --fetch --castella_dir ~/amr-results/castella_val
  # compare the two shortlisted runs
  python alignment/frame_check.py --castella_dir ~/amr-results/castella_val \
      --runs results/alignment/d512_fixT_nocrop_mlp results/alignment/d512_fixT_crop_mlp
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from alignment.train_alignment import AlignmentHeads  # noqa: E402

ZENODO_CASTELLA = "20772071"


def read_jsonl(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh]


# --------------------------------------------------------------------------- fetching
def fetch(castella_dir, queries):
    """Pull only the validation files out of the Zenodo zips, using HTTP range requests."""
    import requests
    from remotezip import RemoteZip
    rec = requests.get(f"https://zenodo.org/api/records/{ZENODO_CASTELLA}", timeout=60).json()
    urls = {f["key"]: f["links"]["self"] for f in rec["files"]}
    vids = {q["vid"] for q in queries}
    qids = {q["qid"] for q in queries}
    targets = {"BEATs.zip": ("BEATs_audio", {f"{v}.npz" for v in vids}),
               "T5.zip": ("T5_text", {f"qid{q}.npz" for q in qids})}
    for zipname, (sub, wanted) in targets.items():
        out = os.path.join(castella_dir, sub)
        os.makedirs(out, exist_ok=True)
        with RemoteZip(urls[zipname]) as rz:
            names = [n for n in rz.namelist() if os.path.basename(n) in wanted]
            print(f"{zipname}: fetching {len(names)} of {len(wanted)} wanted files")
            for n in names:
                dest = os.path.join(out, os.path.basename(n))
                if not os.path.exists(dest):
                    with rz.open(n) as src, open(dest, "wb") as fh:
                        fh.write(src.read())


# ----------------------------------------------------------------------------- metrics
def auc(scores, labels):
    """Probability that a random in-moment second outscores a random out-of-moment second."""
    pos, neg = scores[labels], scores[~labels]
    if len(pos) == 0 or len(neg) == 0:
        return None
    ranks = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def best_span(scores):
    """Contiguous span maximizing sum(score - mean): Kadane's algorithm. Returns [start, end) in frames."""
    x = scores - scores.mean()
    best, best_s, best_e, cur, cur_s = -np.inf, 0, 1, 0.0, 0
    for i, v in enumerate(x):
        if cur <= 0:
            cur, cur_s = v, i
        else:
            cur += v
        if cur > best:
            best, best_s, best_e = cur, cur_s, i + 1
    return best_s, best_e


def iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def in_moment_labels(T, windows):
    centers = np.arange(T) + 0.5                 # frame t covers [t, t+1) seconds
    lab = np.zeros(T, dtype=bool)
    for s, e in windows:
        lab |= (centers >= s) & (centers < e)
    return lab


# ---------------------------------------------------------------------------- running
@torch.no_grad()
def score_all(model, queries, castella_dir):
    model.eval()
    rows, curves = [], {}
    for q in queries:
        a_path = os.path.join(castella_dir, "BEATs_audio", f"{q['vid']}.npz")
        t_path = os.path.join(castella_dir, "T5_text", f"qid{q['qid']}.npz")
        if not (os.path.exists(a_path) and os.path.exists(t_path)):
            continue
        frames = F.normalize(torch.from_numpy(np.load(a_path)["features"]).float(), dim=-1)
        text = torch.from_numpy(np.load(t_path)["last_hidden_state"]).float().mean(0)
        a = F.normalize(model.audio.forward_frames(frames), dim=-1)    # (T, dim), frame by frame
        t = model.text(text)                                           # (dim,)
        s = (a @ t).numpy()
        T = len(s)
        windows = q["relevant_windows"]
        lab = in_moment_labels(T, windows)
        st, en = best_span(s)
        best_iou = max(iou((st, en), w) for w in windows)
        rows.append({"auc": auc(s, lab), "iou": best_iou})
        curves[q["qid"]] = (s, windows, q["query"])
    aucs = [r["auc"] for r in rows if r["auc"] is not None]
    ious = np.array([r["iou"] for r in rows])
    return {"n_queries": len(rows), "AUC": float(np.mean(aucs)),
            "R1@0.5": float((ious >= 0.5).mean() * 100), "R1@0.7": float((ious >= 0.7).mean() * 100),
            "mean_IoU": float(ious.mean())}, curves


def load_run(run_dir):
    ck = torch.load(os.path.join(run_dir, "heads.pt"), map_location="cpu", weights_only=False)
    c = ck["config"]
    m = AlignmentHeads(dim=c["dim"], audio_head=c["audio_head"], learn_temp=c["learn_temp"], temp=c["temp"])
    m.load_state_dict(ck["state_dict"])
    return m, c


def plot_examples(curves, out_png, n=4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    qids = list(curves)[:n]
    fig, axes = plt.subplots(len(qids), 1, figsize=(10, 2.2 * len(qids)), squeeze=False)
    for ax, qid in zip(axes[:, 0], qids):
        s, windows, text = curves[qid]
        ax.plot(np.arange(len(s)) + 0.5, s, lw=1)
        for (a, b) in windows:
            ax.axvspan(a, b, alpha=0.2)
        st, en = best_span(s)
        ax.axvspan(st, en, ymin=0, ymax=0.08, color="k", alpha=0.6)
        ax.set_title(text[:110], fontsize=9)
        ax.set_xlim(0, len(s)); ax.set_ylabel("cosine")
    axes[-1, 0].set_xlabel("time (s)   shaded = ground truth, black bar = predicted span")
    fig.tight_layout(); fig.savefig(out_png, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--castella_dir", required=True, help="folder holding BEATs_audio/ and T5_text/")
    ap.add_argument("--jsonl", default="data/castella_val_release.jsonl")
    ap.add_argument("--runs", nargs="*", default=[], help="run folders from train_alignment.py")
    ap.add_argument("--fetch", action="store_true", help="download the validation features from Zenodo first")
    ap.add_argument("--out_dir", default="results/frame_check")
    args = ap.parse_args()

    castella_dir = os.path.expanduser(args.castella_dir)
    queries = read_jsonl(args.jsonl)
    if args.fetch:
        fetch(castella_dir, queries)
        if not args.runs:
            return
    os.makedirs(args.out_dir, exist_ok=True)

    results = {}
    torch.manual_seed(0)
    cfg0 = load_run(args.runs[0])[1] if args.runs else {"dim": 512, "audio_head": "mlp"}
    untrained = AlignmentHeads(dim=cfg0["dim"], audio_head=cfg0["audio_head"])
    results["untrained"], _ = score_all(untrained, queries, castella_dir)
    for run in args.runs:
        model, _ = load_run(run)
        name = os.path.basename(os.path.normpath(run))
        results[name], curves = score_all(model, queries, castella_dir)
        plot_examples(curves, os.path.join(args.out_dir, f"{name}_examples.png"))

    print(f"\nCASTELLA validation, {results['untrained']['n_queries']} queries, frame-level (no AM-DETR):")
    print(f"  {'run':28s} {'AUC':>6s} {'R1@0.5':>7s} {'R1@0.7':>7s} {'meanIoU':>8s}")
    for name, r in results.items():
        print(f"  {name:28s} {r['AUC']:6.3f} {r['R1@0.5']:7.2f} {r['R1@0.7']:7.2f} {r['mean_IoU']:8.3f}")
    json.dump(results, open(os.path.join(args.out_dir, "frame_check.json"), "w"), indent=2)
    print(f"\nsaved {args.out_dir}/frame_check.json and example plots")


if __name__ == "__main__":
    main()