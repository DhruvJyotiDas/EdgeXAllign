import os
import random
import json
from argparse import ArgumentParser

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- Lightning 2.x imports
import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.utilities import rank_zero_only

# ---- Metrics (pl.metrics is gone in PL2)
from torchmetrics import Accuracy

# ---- Optimizers / HF
from torch.optim import AdamW  # kept available if you switch from Adafactor later
from transformers import (
    Adafactor,
    MT5ForConditionalGeneration,
    MT5Tokenizer,
    get_linear_schedule_with_warmup,
    get_constant_schedule_with_warmup,
)

from logger import MyLogger, LOG_LEVELS
from dataloader import get_dataset_loaders

base_dir = os.path.dirname(os.path.realpath(__file__))


# allow deterministic pseudo-random-initialization
def random_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class ModelWrapper(pl.LightningModule):
    def __init__(self, args):
        super().__init__()
        self.config_args = args
        self.save_hyperparameters(vars(args))

        self.tokenizer = MT5Tokenizer.from_pretrained(args.model_name)

        if args.use_pretrained:
            # using pretrained transformers
            self.model = MT5ForConditionalGeneration.from_pretrained(
                args.model_name, dropout_rate=args.dropout_rate
            )
        else:
            # training transformer from scratch (use config from pretrained)
            cfg = MT5ForConditionalGeneration.from_pretrained(
                args.model_name, dropout_rate=args.dropout_rate
            ).config
            self.model = MT5ForConditionalGeneration(cfg)

        # metrics: 3-class (entail / neutral / contradict)
        self.val_metric = Accuracy(task="multiclass", num_classes=3)

    def forward(
        self,
        input_ids,
        attention_mask=None,
        decoder_input_ids=None,
        decoder_attention_mask=None,
        lm_labels=None,
    ):
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=lm_labels,
            decoder_attention_mask=decoder_attention_mask,
        )
        return outputs

    def configure_optimizers(self):
        # Prepare optimizer and schedule (linear warmup and decay)
        no_decay = ["bias", "LayerNorm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in self.named_parameters() if not any(nd in n for nd in no_decay)],
                "weight_decay": self.config_args.weight_decay,
            },
            {
                "params": [p for n, p in self.named_parameters() if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]

        # Adafactor is the default in the original script
        optimizer = Adafactor(
            optimizer_grouped_parameters,
            lr=self.config_args.learning_rate,
            scale_parameter=False,
            relative_step=False,
            warmup_init=False,
        )
        # If you later want AdamW: optimizer = AdamW(optimizer_grouped_parameters, lr=self.config_args.learning_rate)

        if self.config_args.enable_scheduler:
            total_dataset_count = int(self.config_args.train_dataset_count)
            # If not provided, fall back to a safe estimate from batch size to avoid 0 steps
            if total_dataset_count <= 0:
                # rough fallback: assume at least one step per epoch
                total_dataset_count = self.config_args.batch_size

            devices_for_steps = max(1, int(self.config_args.gpus))
            total_steps = int(
                np.ceil(
                    (self.config_args.epochs * total_dataset_count)
                    / (self.config_args.batch_size * devices_for_steps)
                )
            )
            total_steps = max(1, total_steps)
            warmup_steps = int(max(0, self.config_args.warmup_steps) * total_steps)

            scheduler = {
                "scheduler": get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps),
                # alternative:
                # "scheduler": get_constant_schedule_with_warmup(optimizer, warmup_steps),
                "interval": "step",
                "name": "linear_with_warmup",
            }
            return [optimizer], [scheduler]

        return optimizer

    def get_entailment(self, batch):
        # Labels as subword tokens in mT5 vocab
        ENTAILS_LABEL = "▁0"
        NEUTRAL_LABEL = "▁1"
        CONTRADICTS_LABEL = "▁2"
        device = batch[2].device

        label_inds = self.tokenizer.convert_tokens_to_ids(
            [ENTAILS_LABEL, NEUTRAL_LABEL, CONTRADICTS_LABEL]
        )
        with torch.no_grad():
            out = self.model.generate(
                input_ids=batch[0].to(device),
                attention_mask=batch[1].to(device),
                output_scores=True,
                return_dict_in_generate=True,
                num_beams=1,
            )
            # First generated token scores; choose among our label tokens
            score_idx = out.scores[0][:, label_inds].argmax(dim=-1).cpu().tolist()

        # Convert predicted index-in-[0,1,2] back to label token id to match labels' first token
        score = torch.tensor([label_inds[x] for x in score_idx], dtype=torch.long).to(device)
        return score

    def _step(self, batch, step_type: str):
        lm_labels = batch[2].clone()
        lm_labels[lm_labels[:, :] == self.tokenizer.pad_token_id] = -100

        outputs = self(
            batch[0],
            attention_mask=batch[1],
            lm_labels=lm_labels,
            decoder_attention_mask=batch[3],
        )

        task_loss = outputs.loss  # safer than outputs[0]

        if step_type == "val":
            label_ids = lm_labels[:, 0]
            with torch.no_grad():
                preds = self.get_entailment(batch)
                acc = self.val_metric(preds, label_ids.long())

            self.log("val_loss", task_loss, prog_bar=True, on_step=False, on_epoch=True)
            self.log("overall_val_acc", acc, prog_bar=True, on_step=False, on_epoch=True)

            # also feed attached logger (e.g., W&B)
            if hasattr(self, "logger") and self.logger is not None:
                self.logger.log_metrics({"val_loss": task_loss, "val_acc": acc}, step=self.global_step)
            return {"val_loss": task_loss, "val_acc": acc}

        # train step
        self.log("train_loss", task_loss, prog_bar=True, on_step=True, on_epoch=True)
        if hasattr(self, "logger") and self.logger is not None:
            self.logger.log_metrics({"loss": task_loss}, step=self.global_step)
        return {"loss": task_loss}

    def _epoch_end(self, step_outputs, end_type: str):
        if end_type == "val":
            avg_loss = torch.stack([x["val_loss"] for x in step_outputs]).mean()
            overall_acc = self.val_metric.compute()

            self.config_args.logger.info(
                "epoch : %d - average_%s_loss : %f, overall_%s_acc : %f"
                % (self.current_epoch, end_type, avg_loss.item(), end_type, overall_acc.item())
            )
            if hasattr(self, "logger") and self.logger is not None:
                self.logger.log_metrics(
                    {f"avg_{end_type}_loss": avg_loss, f"overall_{end_type}_acc": overall_acc},
                    step=self.global_step,
                )
        elif end_type == "train":
            avg_loss = torch.stack([x["loss"] for x in step_outputs]).mean()
            self.config_args.logger.info(
                "epoch : %d - average_%s_loss : %f" % (self.current_epoch, end_type, avg_loss.item())
            )
            if hasattr(self, "logger") and self.logger is not None:
                self.logger.log_metrics({f"avg_{end_type}_loss": avg_loss}, step=self.global_step)

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def training_epoch_end(self, train_step_outputs):
        self._epoch_end(train_step_outputs, "train")

    def validation_step(self, batch, batch_idx):
        return self._step(batch, "val")

    def validation_epoch_end(self, val_step_outputs):
        self._epoch_end(val_step_outputs, "val")


class TextDataModule(pl.LightningDataModule):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.tokenizer = MT5Tokenizer.from_pretrained(args.model_name)

    # ---------- helpers ----------
    def _resolve_file(self, *candidates):
        """Return the first existing path among candidates; raise if none exist."""
        for p in candidates:
            if os.path.isfile(p):
                return p
        raise FileNotFoundError("None of the dataset candidates exist:\n" + "\n".join(candidates))

    # ---------- loaders ----------
    def val_dataloader(self):
        base = os.path.abspath(self.args.dataset_path)

        # If user passed languages, prefer <base>/<lang>/val*.
        
        if getattr(self.args, "lang", None):
            if len(self.args.lang) == 1:
                lang = self.args.lang[0]
                candidates = [
                    os.path.join(base, lang, "val.jsonl"),
                    os.path.join(base, lang, "validation.jsonl"),
                    os.path.join(base, lang, "dev.jsonl"),
                ]
                dev_file_path = self._resolve_file(*candidates)
            else:
                # multiple langs path — keep your original merging behavior if implemented
                merged_directory = self._intiate_dataset_merging(
                    "val", self.args.dataset_path, self.args.lang, self.args.logger
                )
                dev_file_path = self._resolve_file(os.path.join(os.path.abspath(merged_directory), "val.jsonl"))
        else:
            # flat files
            candidates = [
                os.path.join(base, "dev.jsonl"),
                os.path.join(base, "validation.jsonl"),
                os.path.join(base, "val.jsonl"),
            ]
            dev_file_path = self._resolve_file(*candidates)

        val_dataset = get_dataset_loaders(
            self.tokenizer,
            dev_file_path,
            self.args.logger,
            dataset_count=self.args.val_dataset_count,
            batch_size=self.args.batch_size,
            max_seq_len=self.args.max_seq_len,
        )
        return val_dataset

    def train_dataloader(self):
        base = os.path.abspath(self.args.dataset_path)

        if getattr(self.args, "lang", None):
            if len(self.args.lang) == 1:
                lang = self.args.lang[0]
                candidates = [
                    os.path.join(base, lang, "train.jsonl"),
                    os.path.join(base, "train.jsonl"),
                ]
                train_file_path = self._resolve_file(*candidates)
            else:
                merged_directory = self._intiate_dataset_merging(
                    "train", self.args.dataset_path, self.args.lang, self.args.logger
                )
                train_file_path = self._resolve_file(os.path.join(os.path.abspath(merged_directory), "train.jsonl"))
        else:
            train_file_path = self._resolve_file(os.path.join(base, "train.jsonl"))

        train_dataset = get_dataset_loaders(
            self.tokenizer,
            train_file_path,
            self.args.logger,
            dataset_count=self.args.train_dataset_count,
            batch_size=self.args.batch_size,
            max_seq_len=self.args.max_seq_len,
        )
        return train_dataset


def start_training(args):
    model_name = args.logger_exp_name
    args.logger.debug("initiating training process...")

    final_checkpoint_path = os.path.join(args.checkpoint_path, model_name)
    os.makedirs(final_checkpoint_path, exist_ok=True)

    # Load datasets
    dm = TextDataModule(args)

    # Checkpointing (PL2 API)
    call_back_parameters = {
        "dirpath": final_checkpoint_path,
        "filename": "{epoch}-{overall_val_acc:.4f}",
        "save_top_k": 1,
        "monitor": "overall_val_acc",
        "mode": "max",
    }
    checkpoint_callback = ModelCheckpoint(**call_back_parameters)

    model = ModelWrapper(args)

    args.logger.debug(str(model))
    args.logger.info("Model has %d trainable parameters" % count_parameters(model))

    callback_list = []

    # Precision (PL2 strings)
    precision_val = "16-mixed" if args.fp16 > 0 else "32-true"

    # Strategy selection
        # Strategy selection (safe default for Lightning 2.x)
    # Use "auto" so Lightning selects the appropriate strategy for your environment.
    strategy = "auto"
    if args.gpus and args.gpus > 1:
        # prefer distributed data parallel for multi-gpu runs
        strategy = "ddp"

    # If you want DeepSpeed and have it installed, uncomment the assignment below
    try:
        import deepspeed  # noqa: F401
        # If you wish to force deepspeed, uncomment and set the appropriate stage:
        # strategy = "deepspeed_stage_2"
    except Exception:
        pass


    trainer = pl.Trainer(
    callbacks=[*callback_list, checkpoint_callback],
    max_epochs=args.epochs,
    min_epochs=1,
    gradient_clip_val=(args.clip_grad_norm if args.clip_grad_norm > 0 else None),
    accelerator="gpu" if args.gpus > 0 else "cpu",
    devices=(args.gpus if args.gpus > 0 else 1),
    strategy=strategy,
    logger=args.online_logger,
    precision=precision_val,
)


    args.logger.debug("about to start training loop...")
    trainer.fit(model, dm)
    args.logger.debug("training done.")


if __name__ == "__main__":
    parser = ArgumentParser()

    default_checkpoint_path = os.path.join(base_dir, "lightning_checkpoints")

    # Global model configuration
    parser.add_argument(
        "--checkpoint_path",
        default=default_checkpoint_path,
        type=str,
        help="directory where checkpoints are stored",
    )
    parser.add_argument(
        "--dataset_path", required=True, type=str, help="directory where dataset exists"
    )
    parser.add_argument(
        "--lang",
        nargs="+",
        default=[],
        help="Language codes to use (e.g., en hi bn). Leave empty to use flat files in --dataset_path.",
    )
    parser.add_argument("--gpus", default=1, type=int, help="number of gpus per node")
    parser.add_argument("--epochs", default=1, type=int, help="number of total epochs to run")
    parser.add_argument("--batch_size", default=2, type=int, help="adjust batch size per gpu")
    parser.add_argument("--learning_rate", default=1e-3, type=float, help="learning rate")
    parser.add_argument(
        "--clip_grad_norm",
        default=0.0,
        type=float,
        help="clip gradients with norm above specified value, 0 disables it.",
    )
    parser.add_argument("--weight_decay", default=0.01, type=float, help="weight decay")
    parser.add_argument(
        "--dropout_rate",
        default=0.1,
        type=float,
        help="dropout rate for all layers, applies to transformer layers too.",
    )
    parser.add_argument(
        "--enable_scheduler",
        action="store_true",
        help="activates the linear decay scheduler.",
    )
    parser.add_argument(
        "--warmup_steps",
        default=0.01,
        type=float,
        help="percentage of total steps used for linear warmup.",
    )
    parser.add_argument(
        "--max_seq_len", type=int, default=200, help="maximum sequence length for dataset."
    )

    # Debugging limits for dataset sizes
    parser.add_argument(
        "--train_dataset_count",
        type=int,
        default=0,
        help="number of training instances to use (0 = all).",
    )
    parser.add_argument(
        "--val_dataset_count",
        type=int,
        default=0,
        help="number of validation instances to use (0 = all).",
    )

    # Logger configs
    parser.add_argument(
        "--online_mode",
        default=0,
        type=int,
        help="disables weights & biases sync if 0 is passed",
    )

    # Model identity
    parser.add_argument(
        "--model_name", type=str, default="google/mt5-small", help="pretrained transformer name."
    )
    parser.add_argument(
        "--use_pretrained", type=int, default=1, help="load pretrained transformer weights."
    )

    # GPU memory utilization optimizations
    parser.add_argument(
        "--fp16", type=int, default=1, help="enable automatic mixed precision training"
    )

    args = parser.parse_args()

    # Build experiment name and local file logger
    args.logger_exp_name = "%s-%s-%s" % (args.model_name, args.epochs, args.learning_rate)
    args.logger_exp_name = args.logger_exp_name.replace("/", "-")

    args.logger = MyLogger(
        "",
        os.path.join(base_dir, "%s.log" % args.logger_exp_name),
        use_stdout=True,
        log_level=LOG_LEVELS.DEBUG,
        overwrite=True,
    )

    # Gather params for W&B config (exclude live logger objects)
    params = {}
    for arg in vars(args):
        if arg in ["online_logger", "logger"]:
            continue
        params[arg] = getattr(args, arg)

    logger_args = {
        "project": "stage-II-NLI-based-models",  # create a project in Weights & Biases (local or cloud)
        "name": args.logger_exp_name,
        "config": params,
        "tags": ["pytorch-lightning"],
    }

    # turn off online sync if requested
    if args.online_mode == 0:
        logger_args.update({"offline": True})

    # configure and add W&B logger to arguments
    args.online_logger = WandbLogger(**logger_args)

    # Log captured CLI arguments to the local file logger
    args.logger.info("\ncommand line argument captured ..")
    args.logger.info("--" * 30)
    for key, value in params.items():
        args.logger.info("%s - %s" % (key, value))
    args.logger.info("--" * 30)

    # Start training
    start_training(args)
