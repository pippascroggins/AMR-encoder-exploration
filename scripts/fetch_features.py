"""Get Chunarkar's released BEATs + T5 features into features/<dataset>/... where the configs expect them.

Source: private Hugging Face dataset repo (about a minute) if the zips are stashed there,
otherwise Zenodo (about an hour). Use --stash once to upload the Zenodo zips to Hugging Face.

  # one-off, on a CPU runtime: Zenodo -> Hugging Face
  python scripts/fetch_features.py --hf_repo <user>/amr-clotho-audio --stash
  # every training session: Hugging Face -> features/
  python scripts/fetch_features.py --hf_repo <user>/amr-clotho-audio

Needs HF_TOKEN in the environment (or `huggingface-cli login`) for a private repo.
"""

import argparse
import os
import subprocess
import zipfile

import requests

RECORDS = {"castella": "20772071", "clotho_moment": "20770460"}
ZIPS = ("BEATs.zip", "T5.zip")
SUBDIRS = {"BEATs.zip": ("BEATs", "BEATs_audio"), "T5.zip": ("T5", "T5_text")}


def zenodo_download(dataset, name, dest):
    rec = requests.get(f"https://zenodo.org/api/records/{RECORDS[dataset]}", timeout=60).json()
    url = next(f["links"]["self"] for f in rec["files"] if f["key"] == name)
    subprocess.run(["wget", "-c", "-q", "--show-progress", "-O", dest, url], check=True)


def find_dir(root, name):
    for d, _, _ in os.walk(root):
        if os.path.basename(d) == name:
            return d
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf_repo", help="private HF dataset repo, e.g. you/amr-clotho-audio")
    ap.add_argument("--download_dir", default="/content/data/released")
    ap.add_argument("--feat_root", default="features")
    ap.add_argument("--datasets", nargs="+", default=list(RECORDS))
    ap.add_argument("--stash", action="store_true", help="download from Zenodo and upload the zips to --hf_repo")
    args = ap.parse_args()

    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    on_hf = set()
    if args.hf_repo:
        try:
            on_hf = set(api.list_repo_files(args.hf_repo, repo_type="dataset"))
        except Exception as e:
            print("could not list HF repo (falling back to Zenodo):", e)

    for ds in args.datasets:
        dl = os.path.join(args.download_dir, ds)
        os.makedirs(dl, exist_ok=True)
        for name in ZIPS:
            path_in_repo = f"released/{ds}/{name}"
            local = os.path.join(dl, name)
            if args.stash and path_in_repo in on_hf:
                print(f"{path_in_repo}: already on Hugging Face")
                continue
            if not os.path.exists(local):
                if path_in_repo in on_hf and not args.stash:
                    print(f"{ds}/{name}: from Hugging Face")
                    local = hf_hub_download(args.hf_repo, path_in_repo, repo_type="dataset", local_dir=args.download_dir)
                else:
                    print(f"{ds}/{name}: from Zenodo (slow)")
                    zenodo_download(ds, name, local)
            if args.stash and path_in_repo not in on_hf:
                print(f"uploading {path_in_repo}")
                api.upload_file(path_or_fileobj=local, path_in_repo=path_in_repo,
                                repo_id=args.hf_repo, repo_type="dataset")
            if args.stash:
                continue
            enc, sub = SUBDIRS[name]
            dst = os.path.join(args.feat_root, ds, enc, sub)
            if os.path.isdir(dst) and os.listdir(dst):
                print(f"{dst}: already there ({len(os.listdir(dst))} files)")
                continue
            ex = os.path.join(args.download_dir, "extracted", ds)
            print(f"extracting {name} ...")
            zipfile.ZipFile(local).extractall(ex)
            src = find_dir(ex, sub)
            if src is None:
                raise SystemExit(f"no folder named {sub} inside {name}")
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.islink(dst) or os.path.exists(dst):
                os.remove(dst) if os.path.islink(dst) else os.rmdir(dst)
            os.symlink(os.path.abspath(src), dst)
            print(f"{dst}: {len(os.listdir(dst))} files")


if __name__ == "__main__":
    main()