import os
import time
import json
import pprint
import random
import argparse
import copy
import numpy as np
from tqdm import tqdm, trange
from collections import defaultdict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from easydict import EasyDict

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config import BaseOptions
from dataset import start_end_collate, prepare_batch_inputs, StartEndDataset
from evaluate import eval_epoch, start_inference, setup_model

from basic_utils import AverageMeter, dict_to_markdown, write_log, save_checkpoint, rename_latest_to_best
from model_utils import count_parameters, ModelEMA

import logging
logger = logging.getLogger(__name__)
logging.basicConfig(format="%(asctime)s.%(msecs)03d:%(levelname)s:%(name)s - %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S",
                    level=logging.INFO)


# [Added for interruption recovery]
# Every epoch, the full training state is saved to <run dir>/resume_state.pth (written to a temp
# file first, then renamed, so a disconnect mid-save can't corrupt it). If train.py is started
# again with the same config and finds that file, it continues from the next epoch instead of
# starting over. When all epochs finish, it writes <run dir>/DONE. Nothing is ever deleted.
def run_dir_of(opt):
    return os.path.dirname(opt.ckpt_filepath)


def atomic_torch_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_resume_state(model, optimizer, lr_scheduler, epoch_i, prev_best_score, opt, model_ema=None):
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "lr_scheduler": lr_scheduler.state_dict(),
        "epoch": epoch_i,                       # last COMPLETED epoch (0-based)
        "prev_best_score": prev_best_score,
        "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
        "model_ema": model_ema.module.state_dict() if model_ema is not None else None,
    }
    atomic_torch_save(state, os.path.join(run_dir_of(opt), "resume_state.pth"))


def load_resume_state(model, optimizer, lr_scheduler, opt, model_ema=None):
    path = os.path.join(run_dir_of(opt), "resume_state.pth")
    if not os.path.exists(path):
        return 0, 0
    state = torch.load(path, weights_only=False)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    lr_scheduler.load_state_dict(state["lr_scheduler"])
    if model_ema is not None and state.get("model_ema") is not None:
        model_ema.module.load_state_dict(state["model_ema"])
    rng = state["rng"]
    random.setstate(rng["python"]); np.random.set_state(rng["numpy"]); torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])
    logger.info(f"RESUMING from {path}: {state['epoch'] + 1} epochs already done, "
                f"best val R1@0.7 so far {state['prev_best_score']}")
    return state["epoch"] + 1, state["prev_best_score"]


def set_seed(seed, use_cuda=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)


def train_epoch(
        model,
        criterion,
        train_loader,
        optimizer,
        opt,
        epoch_i
    ):
    logger.info(f"[Epoch {epoch_i+1}]")
    model.train()
    criterion.train()

    # init meters
    loss_meters = defaultdict(AverageMeter)

    num_training_examples = len(train_loader)
    timer_dataloading = time.time()
    for batch_idx, batch in tqdm(enumerate(train_loader),
                                 desc="Training Iteration",
                                 total=num_training_examples):
        model_inputs, targets = prepare_batch_inputs(batch[1], opt.device)

        outputs = model(**model_inputs, targets=targets) if opt.model_name == 'cg_detr' else model(**model_inputs)
        loss_dict = criterion(outputs, targets)
        losses = sum(loss_dict[k] * criterion.weight_dict[k] for k in loss_dict.keys() if k in criterion.weight_dict)

        optimizer.zero_grad()
        losses.backward()

        if opt.grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), opt.grad_clip)
        optimizer.step()

        loss_dict["loss_overall"] = float(losses)
        for k, v in loss_dict.items():
            loss_meters[k].update(float(v) * criterion.weight_dict[k] if k in criterion.weight_dict else float(v))

    write_log(opt, epoch_i, loss_meters)


def train(
        model,
        criterion,
        optimizer,
        lr_scheduler,
        train_dataset,
        val_dataset,
        opt
    ):
    opt.train_log_txt_formatter = "{time_str} [Epoch] {epoch:03d} [Loss] {loss_str}\n"
    opt.eval_log_txt_formatter = "{time_str} [Epoch] {epoch:03d} [Loss] {loss_str} [Metrics] {eval_metrics_str}\n"
    save_submission_filename = "latest_{}_val_preds.jsonl".format(opt.dset_name)

    train_loader = DataLoader(
        train_dataset,
        collate_fn=start_end_collate,
        batch_size=opt.bsz,
        num_workers=opt.num_workers,
        shuffle=True,
    )

    model_ema = None
    if opt.model_ema:
        logger.info("Using model EMA...")
        model_ema = ModelEMA(model, decay=opt.ema_decay)

    # [Added for interruption recovery] continue where a previous, interrupted run stopped
    start_epoch, prev_best_score = load_resume_state(model, optimizer, lr_scheduler, opt, model_ema)

    for epoch_i in trange(start_epoch, opt.n_epoch, desc="Epoch", initial=start_epoch, total=opt.n_epoch):
        train_epoch(model, criterion, train_loader, optimizer, opt, epoch_i)
        lr_scheduler.step()

        if opt.model_ema:
            model_ema.update(model)

        if (epoch_i + 1) % opt.eval_epoch_interval == 0:
            with torch.no_grad():
                if opt.model_ema:
                    metrics, eval_loss_meters, latest_file_paths = \
                        eval_epoch(model_ema.module, val_dataset, opt, save_submission_filename, criterion)
                else:
                    metrics, eval_loss_meters, latest_file_paths = \
                        eval_epoch(model, val_dataset, opt, save_submission_filename, criterion)

            write_log(opt, epoch_i, eval_loss_meters, metrics=metrics, mode='val')
            logger.info("metrics {}".format(pprint.pformat(metrics["brief"], indent=4)))

            stop_score = metrics["brief"]["MR-full-R1@0.7"]

            if stop_score > prev_best_score:
                prev_best_score = stop_score
                save_checkpoint(model, optimizer, lr_scheduler, epoch_i, opt)
                logger.info("The checkpoint file has been updated.")
                rename_latest_to_best(latest_file_paths)

        # [Added for interruption recovery] full state every `resume_save_every` epochs (config key,
        # default 1) and always after the last epoch; a disconnect loses at most that many epochs
        every = int(opt.get("resume_save_every", 1))
        if (epoch_i + 1) % every == 0 or epoch_i + 1 == opt.n_epoch:
            t_save = time.time()
            save_resume_state(model, optimizer, lr_scheduler, epoch_i, prev_best_score, opt, model_ema)
            logger.info(f"resume state saved in {time.time() - t_save:.1f}s")

    # [Added for interruption recovery] only reached when every epoch has finished
    with open(os.path.join(run_dir_of(opt), "DONE"), "w") as f:
        f.write(json.dumps({"epochs": opt.n_epoch, "best_val_R1@0.7": prev_best_score,
                            "finished": time.strftime("%Y-%m-%d %H:%M:%S")}))
    logger.info(f"Training finished; wrote {os.path.join(run_dir_of(opt), 'DONE')}")


# [Modified by Snehit]: Modification - 1. EasyDict, 2. StartEndDataset, 3. setup_model (updated objects deal with ensemble features)
def main(opt, resume=None):
    logger.info("Setup config, data and model...")
    set_seed(opt.seed)

    # dataset & data loader
    dataset_config = EasyDict(
        data_path=opt.train_path,
        ctx_mode=opt[opt.feature_model_audio[0]].ctx_mode,
        a_feat_dir=[opt[_feature_model_audio].a_feat_dir for _feature_model_audio in opt.feature_model_audio],
        q_feat_dir=[opt[_feature_model_text].t_feat_dir for _feature_model_text in opt.feature_model_text],
        q_feat_type="last_hidden_state",
        a_feat_type=opt[opt.feature_model_audio[0]].a_feat_type,
        max_q_l=opt.max_q_l,
        max_a_l=opt.max_a_l,
        clip_len=opt.clip_length,
        max_windows=opt.max_windows,
        span_loss_type=opt.span_loss_type,
        load_labels=True,
    )


    train_dataset = StartEndDataset(**dataset_config)
    copied_eval_config = copy.deepcopy(dataset_config)
    copied_eval_config.data_path = opt.val_path
    eval_dataset = StartEndDataset(**copied_eval_config)

    # prepare model
    model, criterion, optimizer, lr_scheduler = setup_model(opt)

    logger.info(f"Model {model}")
    count_parameters(model, verbose=True)

    if os.path.exists(os.path.join(run_dir_of(opt), "DONE")):
        logger.info(f"{run_dir_of(opt)} already has DONE: nothing to do. "
                    "Use a different results_dir to train again.")
        return

    # --resume = initial weights (e.g. the pretrained checkpoint for fine-tuning). If this run was
    # interrupted earlier, resume_state.pth (loaded in train()) overrides these weights.
    if resume is not None:
        checkpoint = torch.load(resume, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        logger.info("Loaded model checkpoint: {}".format(resume))

    logger.info("Start Training...")

    # start training
    train(
        model,
        criterion,
        optimizer,
        lr_scheduler,
        train_dataset,
        eval_dataset,
        opt
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', '-c', type=str, required=True, help='config path')
    parser.add_argument(
        "--resume",
        "-r",
        type=str,
        help="specify model path for fine-tuning. If None, train the model from scratch.",
    )
    # [Modified by Snehit]: New inputs - 1. feature_model_audio, 2. feature_model_text
    parser.add_argument('--feature_model_audio', nargs='+', type=str, required=True, help='[MSCLAP, M2D, LAION, OpenFLAM, WavLM, BEATs]')
    parser.add_argument('--feature_model_text', nargs='+', type=str, required=True, help='[MSCLAP, M2D, LAION, OpenFLAM, RoBERTa, T5]')

    args = parser.parse_args()
    option_manager = BaseOptions(args)   # [Modified by Snehit]: BaseOptions
    option_manager.parse()
    opt = option_manager.option

    main(opt, args.resume)
