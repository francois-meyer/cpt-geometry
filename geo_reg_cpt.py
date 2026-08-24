"""
Continued pretraining with geometric regularisation.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset, concatenate_datasets
from trl import SFTConfig, SFTTrainer
from transformers.trainer_utils import get_last_checkpoint
from transformers import DataCollatorForLanguageModeling
from transformers import default_data_collator
from torch import bfloat16
from transformers import TrainerCallback
from typing import Optional, Any, Dict
import argparse

from isotropy.regularizers import istar, cosine_regularizer
from geo_reg_utils import get_ci

ACCESS_TOKEN = "" # Add your HF access token here.

languages = [
    "English",
    "Kiswahili",
    "Hausa",
    "Amharic",
    "isiXhosa",
    "chiShona",
    "isiZulu",
    "Igbo",
    "Yorùbá",
    "Wolof",
]

lang_codes = [
    "eng",
    "swh",
    "hau",
    "amh",
    "xho",
    "sna",
    "zul",
    "ibo",
    "yor",
    "wol"
]

def extract_points_from_final_layer(
    final_hidden,
    hidden_size,
):
    """
    Extract points from FINAL layer hidden states only.

    Args:
        final_hidden: Tensor of shape [B, T, H]
        hidden_size: int (H)

    Returns:
        points: Tensor of shape [(B*T), H]
    """

    # final_hidden: [batch, seq_len, hidden]
    assert final_hidden.dim() == 3, "final_hidden must be [B, T, H]"

    B, T, H = final_hidden.shape
    assert H == hidden_size, f"Hidden size mismatch: {H} vs {hidden_size}"

    # Flatten batch
    points = final_hidden.reshape(B * T, H)

    return points

def init_sftconfig(args, device):

    print("Initializing SFTConfig with the following parameters:")
    print(f"Device: {device}")

    if device == 'cuda':
        print("In init_sftconfig: GPU detected, using bfloat16 and auto_find_batch_size=True")
        training_args = SFTConfig(
            ## GROUP 1: Memory usage
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={'use_reentrant': False},
            gradient_accumulation_steps=1,
            per_device_train_batch_size=args.batch_size,
            auto_find_batch_size=True,

            ## GROUP 2: Dataset-related
            max_length=args.max_seq_len,
            packing=False,  # packing=True leads to concatenation of unrelated prompts

            ## GROUP 3: These are typical training parameters
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            warmup_steps=100,  # warmup steps for learning rate scheduler
            lr_scheduler_type="cosine_with_min_lr",
            lr_scheduler_kwargs={"min_lr_rate": args.lr * 0.1},

            ## GROUP 4: Logging parameters
            logging_steps=10,
            logging_dir='./logs',
            output_dir=args.output_dir,
            report_to='none',

            ## GROUP 5: Checkpointing parameters
            save_strategy=args.save_strategy,
            save_steps=1000,
            save_total_limit=1,
            eval_strategy="steps",
            eval_steps=5000,

            ## GROUP 6: Mixed precision for GPU
            bf16=True,  # must be False on CPU
            optim='paged_adamw_8bit',

            remove_unused_columns=False
        )
    else:
        print("In init_sftconfig: No GPU detected, using no mixed precision and auto_find_batch_size=False")
        # Use bfloat16 for GPU training
        training_args = SFTConfig(
            ## GROUP 1: Memory usage
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={'use_reentrant': False},
            gradient_accumulation_steps=1,
            per_device_train_batch_size=args.batch_size,
            auto_find_batch_size=False,

            ## GROUP 2: Dataset-related
            max_length=args.max_seq_len,
            packing=False,  # packing=True leads to concatenation of unrelated prompts

            ## GROUP 3: These are typical training parameters
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            warmup_steps=100,  # warmup steps for learning rate scheduler
            lr_scheduler_type="cosine_with_min_lr",
            lr_scheduler_kwargs={"min_lr_rate": args.lr * 0.1},

            ## GROUP 4: Logging parameters
            logging_steps=10,
            logging_dir='./logs',
            output_dir=args.output_dir,
            report_to='none',

            ## GROUP 5: Checkpointing parameters
            save_strategy=args.save_strategy,
            save_steps=1000,
            save_total_limit=1,
            eval_strategy="steps",
            eval_steps=5000,

            ## GROUP 6: Mixed precision (turned off for CPU)
            no_cuda=True,  # force CPU
            fp16=False,  # must be False on CPU
            bf16=False,  # must be False on CPU

            remove_unused_columns=False
        )

    return training_args



def sft(model, tokenizer, dataset, args):

    training_args = init_sftconfig(args, device=model.device.type)

    if args.regularizer == "istar":
        regularizer = istar()
        reg_config = RegularizationConfig(regularizer=args.regularizer, layer=args.layer, hidden_size=args.hidden_size,
                                          zeta=args.zeta, tuning_param=args.tuning_param, num_all_samples=args.num_all_samples, max_ci_points=args.max_ci_points)
    elif args.regularizer == "cos_sim":
        regularizer = cosine_regularizer()
        reg_config = RegularizationConfig(regularizer=args.regularizer, layer=args.layer, hidden_size=args.hidden_size, tuning_param=args.tuning_param, num_all_samples=args.num_all_samples)
    elif args.regularizer == "joint":
        regularizer = joint_regularizer()
        reg_config = RegularizationConfig(regularizer=args.regularizer, layer=args.layer, hidden_size=args.hidden_size,
                                          zeta=args.zeta, tuning_param=args.tuning_param, num_all_samples=args.num_all_samples, max_ci_points=args.max_ci_points)
    else:
        regularizer = None
        reg_config = None

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    base_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
        return_tensors="pt"
    )
    collator = CollatorWithLanguage(base_collator)

    trainer = RegularizedSFTTrainer(
        model=model,
        train_dataset=dataset['train'],
        eval_dataset=dataset['validation'],
        args=training_args,
        processing_class=tokenizer,
        data_collator=collator,
        reg_config=reg_config,
        regularizer=regularizer,
        bilingual=args.include_english
    )

    c0_callback = RegularizationCallback(trainer=trainer, reg_config=reg_config,
                                         train_data=dataset['train'], model=model, device=trainer.model.device)

    trainer.add_callback(c0_callback)

    print(f"Trainer model device: {trainer.model.device}")
    if trainer.args.device == 'cuda':
        print("The Trainer is configured to use a GPU.")
    else:
        print("The Trainer is configured to use the CPU.")

    last_checkpoint = get_last_checkpoint(training_args.output_dir)
    if last_checkpoint:
        print(f"Checkpoint found - resuming trainer state (optimizer/scheduler/step) from: {last_checkpoint}")
    else:
        print(f"No checkpoint found in '{training_args.output_dir}' - trainer state will start from scratch")
    trainer.train(resume_from_checkpoint=last_checkpoint if last_checkpoint else None)



class joint_regularizer(torch.nn.Module):
    """
    Applies both istar and cosine regularisation by combining into a single term:
        reg_loss = (1 - IsoScore*) + cosine_reg
    With a positive tuning_param this simultaneously encourages higher isotropy (higher IsoScore*) 
    and lower pairwise cosine similarity.
    """
    def __init__(self):
        super().__init__()
        self.istar_reg = istar()
        self.cos_reg = cosine_regularizer()


class RegularizationConfig:
    def __init__(self, regularizer="cos_sim", layer="12", hidden_size=768, zeta=0.1, tuning_param=0.01, num_all_samples=250000, max_ci_points=250000):
        self.regularizer = regularizer
        self.layer = layer
        self.hidden_size = hidden_size
        self.zeta = zeta
        self.tuning_param = tuning_param
        self.C0 = None
        self.num_all_samples = num_all_samples  # default value for cross-layer regularization
        self.max_ci_points = max_ci_points


class RegularizationCallback(TrainerCallback):
    def __init__(self, trainer, reg_config, train_data, model, device):
        self.trainer = trainer
        self.reg_config = reg_config
        self.train_data = train_data
        self.model = model
        self.device = device 


    def on_epoch_begin(self, args, state, control, **kwargs):
        if self.reg_config is None or self.reg_config.regularizer not in ("istar", "joint"):
            print("[Callback] No regularization or not I-STAR/joint, skipping C0 update.")
            return

        # compute new C0 here
        print("Getting the new C0 for I-STAR regularization...")
        # Fetch a fresh dataloader so it uses the current batch size (otherwise auto_find_batch_size can reduce it)
        data_loader = self.trainer.get_train_dataloader()
        new_C0 = get_ci(self.reg_config, data_loader, self.model, max_points=self.reg_config.max_ci_points, bilingual=self.trainer.bilingual)
        print("New C0 computed.")

        if self.trainer.bilingual:
            new_C0["tgt"] = new_C0["tgt"].to(self.device)
            new_C0["eng"] = new_C0["eng"].to(self.device)
        else:
            new_C0 = new_C0.to(self.device)

        self.trainer.reg_config.C0 = new_C0
        print(f"[Callback] Epoch {state.epoch}: updated C0 = {new_C0}")




class RegularizedSFTTrainer(SFTTrainer):

    def __init__(self, *args, reg_config=None, regularizer=None, bilingual=False, cross_lingual_regularizer=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.reg_config = reg_config  # Pass your regularizer object here
        self.regularizer =  regularizer
        self.bilingual = bilingual
        self.cross_lingual_regularizer = cross_lingual_regularizer

    def _load_optimizer_and_scheduler(self, checkpoint):
        # For memory efficiency
        pass

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # No regularisation
        if self.reg_config is None:
            nll_loss, outputs = super().compute_loss(
                model,
                inputs,
                return_outputs=True,
                num_items_in_batch=num_items_in_batch
            )
            return (nll_loss, outputs) if return_outputs else nll_loss

        # Hook final norm layer to capture the last hidden state with gradients from one forward pass.
        # Avoids second forward pass and storing all intermediate hidden states (output_hidden_states=True).
        captured = {}
        base_model = getattr(model, "model", model)
        if hasattr(base_model, 'language_model'):
            base_model = getattr(base_model.language_model, 'model', base_model.language_model)
        handle = base_model.norm.register_forward_hook(
            lambda mod, inp, out: captured.update(hidden=out)
        )

        nll_loss, outputs = super().compute_loss(
            model,
            inputs,
            return_outputs=True,
            num_items_in_batch=num_items_in_batch
        )
        handle.remove()

        final_hidden = captured['hidden']  # [B, T, H]

        # Extract points from FINAL layer only
        languages = inputs["language"]
        points = extract_points_from_final_layer(
            final_hidden,
            hidden_size=self.reg_config.hidden_size,
        )

        # Compute regularisation
        if self.reg_config.regularizer == "istar":
            if self.bilingual:
                pts_tgt, pts_eng = points
                batch_iso = (
                        self.regularizer.isoscore_star(pts_tgt, self.reg_config.C0["tgt"], zeta=self.reg_config.zeta)
                        + self.regularizer.isoscore_star(pts_eng, self.reg_config.C0["eng"], zeta=self.reg_config.zeta)
                )
            else:
                batch_iso = self.regularizer.isoscore_star(points, self.reg_config.C0, zeta=self.reg_config.zeta)

            reg_loss = 1.0 - batch_iso

        elif self.reg_config.regularizer == "cos_sim":
            if self.bilingual:
                pts_tgt, pts_eng = points
                reg_loss = self.regularizer.forward(pts_tgt) + self.regularizer.forward(pts_eng)
            else:
                reg_loss = self.regularizer.forward(points)

        elif self.reg_config.regularizer == "joint":
            if self.bilingual:
                pts_tgt, pts_eng = points
                batch_iso = (
                        self.regularizer.istar_reg.isoscore_star(pts_tgt, self.reg_config.C0["tgt"], zeta=self.reg_config.zeta)
                        + self.regularizer.istar_reg.isoscore_star(pts_eng, self.reg_config.C0["eng"], zeta=self.reg_config.zeta)
                )
                cos_loss = self.regularizer.cos_reg.forward(pts_tgt) + self.regularizer.cos_reg.forward(pts_eng)
            else:
                batch_iso = self.regularizer.istar_reg.isoscore_star(points, self.reg_config.C0, zeta=self.reg_config.zeta)
                cos_loss = self.regularizer.cos_reg.forward(points)

            reg_loss = (1.0 - batch_iso) + cos_loss

        loss = nll_loss + self.reg_config.tuning_param * reg_loss

        return (loss, outputs) if return_outputs else loss

    @torch.no_grad()
    def _eval_components_on_batch(self, model, batch):
        """
        Compute evaluation-time NLL and regularisation value on a single batch,
        consistent with compute_loss(), but without backprop.
        """

        batch = {
            k: (v.to(model.device) if hasattr(v, "to") else v)
            for k, v in batch.items()
        }

        nll_loss, lm_outputs = super(RegularizedSFTTrainer, self).compute_loss(
            model,
            batch,
            return_outputs=True
        )

        reg_value = torch.tensor(0.0, device=model.device)

        if self.reg_config is None:
            return float(nll_loss.item()), float(reg_value.item())

        base_model = getattr(model, "model", None) or getattr(model, "transformer", None)
        if base_model is None:
            raise RuntimeError("Could not locate base transformer for evaluation")
        if hasattr(base_model, 'language_model'):
            base_model = getattr(base_model.language_model, 'model', base_model.language_model)

        base_out = base_model(
            input_ids=batch["input_ids"],
            attention_mask=batch.get("attention_mask"),
            use_cache=False,
            return_dict=True,
        )

        final_hidden = base_out.last_hidden_state  # [B, T, H]

        points = extract_points_from_final_layer(
            final_hidden,
            hidden_size=self.reg_config.hidden_size,
        )

        # Compute regularisation valuewithout backprop
        if self.reg_config.regularizer == "istar":
            if self.bilingual:
                pts_tgt, pts_eng = points
                batch_iso = (
                        self.regularizer.isoscore_star(
                            pts_tgt, self.reg_config.C0["tgt"], zeta=self.reg_config.zeta, is_eval=True
                        ) +
                        self.regularizer.isoscore_star(
                            pts_eng, self.reg_config.C0["eng"], zeta=self.reg_config.zeta, is_eval=True
                        )
                )
            else:
                batch_iso = self.regularizer.isoscore_star(
                    points, self.reg_config.C0, zeta=self.reg_config.zeta, is_eval=True
                )

            reg_value = 1.0 - batch_iso 

        elif self.reg_config.regularizer == "cos_sim":
            if self.bilingual:
                pts_tgt, pts_eng = points
                reg_value = (
                        self.regularizer.forward(pts_tgt) +
                        self.regularizer.forward(pts_eng)
                )
            else:
                reg_value = self.regularizer.forward(points)

        elif self.reg_config.regularizer == "joint":
            if self.bilingual:
                pts_tgt, pts_eng = points
                batch_iso = (
                        self.regularizer.istar_reg.isoscore_star(
                            pts_tgt, self.reg_config.C0["tgt"], zeta=self.reg_config.zeta, is_eval=True
                        ) +
                        self.regularizer.istar_reg.isoscore_star(
                            pts_eng, self.reg_config.C0["eng"], zeta=self.reg_config.zeta, is_eval=True
                        )
                )
                cos_value = (
                        self.regularizer.cos_reg.forward(pts_tgt) +
                        self.regularizer.cos_reg.forward(pts_eng)
                )
            else:
                batch_iso = self.regularizer.istar_reg.isoscore_star(
                    points, self.reg_config.C0, zeta=self.reg_config.zeta, is_eval=True
                )
                cos_value = self.regularizer.cos_reg.forward(points)

            reg_value = (1.0 - batch_iso) + cos_value

        return float(nll_loss.item()), float(reg_value.item())

    @torch.no_grad()
    def evaluate(
            self,
            eval_dataset: Optional[Any] = None,
            ignore_keys: Optional[list] = None,
            metric_key_prefix: str = "eval",
    ) -> Dict[str, float]:
        model = self.model
        was_training = model.training
        model.eval()

        dataloader = self.get_eval_dataloader(eval_dataset)
        nll_sum = 0.0
        reg_sum = 0.0
        count = 0

        max_batches = getattr(self.args, "eval_max_batches", None)

        for i, batch in enumerate(dataloader):
            if max_batches is not None and i >= max_batches:
                break
            bs = batch["input_ids"].shape[0]
            nll, reg = self._eval_components_on_batch(model, batch)
            nll_sum += nll * bs
            reg_sum += reg * bs
            count += bs

        if count > 0:
            nll_mean = nll_sum / count
            reg_mean = reg_sum / count
            total_mean = nll_mean + (float(self.reg_config.tuning_param) * reg_mean
                                     if getattr(self, "reg_config", None) is not None else 0.0)

            metrics = {
                f"{metric_key_prefix}/nll_mean": nll_mean,
                f"{metric_key_prefix}/reg_mean": reg_mean,
                f"{metric_key_prefix}/total_mean": nll_mean + (float(self.reg_config.tuning_param) * reg_mean
                                                               if getattr(self, "reg_config",
                                                                          None) is not None else 0.0),
            }
            # If you want a single scalar that mirrors Trainer's 'eval_loss', you can set it:
            metrics[f"{metric_key_prefix}_loss"] = total_mean  # optional

            self.log(metrics)
        else:
            metrics = {}

        if was_training:
            model.train()

        return metrics



class CollatorWithLanguage:
    def __init__(self, base_collator):
        self.base_collator = base_collator

    def __call__(self, features):
        # Extract language
        languages = [f["language"] for f in features]

        # Remove all non-tensor keys except language
        allowed_keys = {"input_ids", "attention_mask", "labels"}  # extend if needed
        clean_features = [{k: v for k, v in f.items() if k in allowed_keys} for f in features]

        # Collate
        batch = self.base_collator(clean_features)

        # Inject language back
        batch["language"] = languages
        return batch

def load_model_for_cpt(model_name):

    # Check if cuda available and move model to GPU if it is
    if torch.cuda.is_available():
        print("A GPU is available! Loading model directly to GPU.")
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=bfloat16, output_hidden_states=False, token=ACCESS_TOKEN, device_map="cuda")
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, output_hidden_states=False, token=ACCESS_TOKEN)

    model.config.use_cache = False
    tokenizer = AutoTokenizer.from_pretrained(model_name, token=ACCESS_TOKEN)
    return model, tokenizer


def load_wura(lang_code, include_english=False):
    wura = load_dataset("castorini/wura", lang_code, level="passage", verification_mode="no_checks", trust_remote_code=True)
    wura = wura.map(lambda example: {"language": lang_code})

    dataset = {"train": wura['train'], "validation": wura['validation']}

    train_size = len(dataset["train"])
    valid_size = len(dataset["validation"])
    print(f"WURA dataset loaded for language code '{lang_code}'.")
    print(f"Training set size: {train_size} samples.")
    print(f"Validation set size: {valid_size} samples.")

    if include_english:
        print("Including English WURA dataset in training and validation sets...")
        include_code="orm"

        wura_english = load_dataset("castorini/wura", include_code, level="passage", verification_mode="no_checks", trust_remote_code=True)
        wura_english = wura_english.map(lambda example: {"language": "eng"})

        print(f"English WURA dataset loaded")
        print(f"English Training set size: {len(wura_english['train'])} samples.")
        print(f"English Validation set size: {len(wura_english['validation'])} samples.")

        dataset["train"] = concatenate_datasets([dataset["train"], wura_english['train']])
        dataset["validation"] = concatenate_datasets([dataset["validation"], wura_english['validation']])

    return dataset


def main():

    # Model name should be command line argument
    parser = argparse.ArgumentParser(description="Supervised Fine-Tuning (SFT) of a language model on Aya dataset.")
    parser.add_argument("--model_name", type=str, default="gpt2", help="Name of the model to be fine-tuned.")
    parser.add_argument("--output_dir", type=str, default="./sft_output", help="Directory to save the fine-tuned model.")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for training.")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs for training.")
    parser.add_argument("--max_seq_len", type=int, default=512, help="Maximum sequence length for the model.")
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate for the optimizer.")
    parser.add_argument("--lang_code", type=str, default="eng", help="Language code for the WURA dataset (default: 'eng' for English).")
    parser.add_argument("--include_english", action='store_true', help="Include English in the training dataset.")

    parser.add_argument("--regularizer", type=str, default="none", choices=["istar", "cos_sim", "joint", "none"], help="Regularization method to use (default: 'none'). 'joint' combines istar and cos_sim: encourages higher isotropy and lower pairwise cosine similarity.")
    parser.add_argument("--layer", type=str, nargs="+", help="One or more layer indices, or 'all'")
    parser.add_argument("--zeta", type=float, default=0.1, help="Zeta parameter for I-STAR regularization (default: 0.1).")
    parser.add_argument("--tuning_param", type=float, default=0.01, help="Tuning parameter for the regularization (default: 0.01).")
    parser.add_argument("--num_all_samples", type=int, default=250000, help="If regularisation is applied to all layers, number of point samples (embeddings) to use PER BATCH to compute istar score.")
    parser.add_argument("--max_ci_points", type=int, default=250000)
    parser.add_argument("--save_strategy", type=str, default="epoch", choices=["epoch", "steps"],
                        help="Save strategy for the trainer (default: 'epoch').")

    args = parser.parse_args()

    if args.layer == ["all"]:
        args.layer = "all"
    else:
        args.layer = [int(l) for l in args.layer]

    print("Arguments:")
    print(f"Model Name: {args.model_name}")
    print(f"Output Directory: {args.output_dir}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Epochs: {args.epochs}")
    print(f"Max Sequence Length: {args.max_seq_len}")
    print(f"Learning Rate: {args.lr}")
    print(f"Minimum Learning Rate: {args.lr * 0.1}")
    print(f"Language Code: {args.lang_code}")
    print(f"Include English: {args.include_english}")

    print("Regularization Config:")
    print(f"Regularizer: {args.regularizer}")
    print(f"Tuning Parameter: {args.tuning_param}")
    print(f"Layer: {args.layer}")
    print(f"Save strategy: {args.save_strategy}")

    if args.layer == "all":
        print(f"Number of cross-layer samples for all-layer-regularisation: {args.num_all_samples}")

    if args.regularizer == "istar":
        print(f"Zeta: {args.zeta}")
        print(f"Max CI'm Points: {args.max_ci_points}")

    dataset = load_wura(args.lang_code, args.include_english)

    last_checkpoint = get_last_checkpoint(args.output_dir)
    model_to_load = last_checkpoint if last_checkpoint else args.model_name
    if last_checkpoint:
        print(f"[Checkpoint] ✓ Resuming model weights from checkpoint: {last_checkpoint}")
    else:
        print(f"[Checkpoint] ✗ No checkpoint found in '{args.output_dir}' — loading fresh base model: {args.model_name}")
    model, tokenizer = load_model_for_cpt(model_to_load)

    if "gemma-3-1b" in args.model_name:
        args.hidden_size = model.config.hidden_size
    elif "gemma-3" in args.model_name:
        args.hidden_size = model.config.text_config.hidden_size
    else:
        args.hidden_size = model.config.hidden_size

    print(tokenizer.chat_template)

    sft(model, tokenizer, dataset, args)


if __name__ == "__main__":
    import torch

    if torch.cuda.is_available():
        print("A GPU is available!")
        print(f"Current device: {torch.cuda.current_device()}")
    else:
        print("No GPU detected. Training will likely occur on the CPU.")
    main()
