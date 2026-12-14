"""EXP3RT on our splits, step 2: fine-tune the student rating predictor with EXP3RT's recipe.

Usage: python exp3rt_train.py <Name> [--base mistralai/Mistral-7B-Instruct-v0.2] [--limit N]

Recipe of external/EXP3RT/train.py and shell/train_amazon-book.sh: QLoRA (nf4, double quantization, bf16
compute), LoRA r = 128, alpha = 32, dropout 0.1 on every linear layer except lm_head, learning rate 2e-4,
constant schedule with 3% warm-up, 3 epochs, batch 32, gradient clipping 0.3, no weight decay, cut-off 1,200
tokens, loss on the response ("Reasoning: <teacher rationale>\\nPredicted User Rating: <r>") only, examples
grouped by length. EXP3RT keeps the epoch with the best validation RMSE; here the adapter of every epoch is
saved (exp3rt/<Name>/student/epoch<k>) and exp3rt_infer.py selects the epoch on our validation targets.
"""
import argparse
import json
import os
import sys

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, BitsAndBytesConfig, DataCollatorForSeq2Seq, Trainer,
                          TrainerCallback, TrainingArguments, set_seed)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp3rt_common as ec
from tokenization import load_tokenizer

LINEAR = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class SaveEpoch(TrainerCallback):
    def __init__(self, out):
        self.out = out

    def on_epoch_end(self, args, state, control, model=None, **kw):
        if state.is_world_process_zero:  # one writer under torch.distributed.run
            model.save_pretrained(os.path.join(self.out, f"epoch{round(state.epoch)}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--base", default="mistralai/Mistral-7B-Instruct-v0.2")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--seed", type=int, default=425)  # EXP3RT's training seed
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None, help="output folder (default exp3rt/<Name>/student); for smoke tests")
    args = ap.parse_args()
    set_seed(args.seed)
    # multi-GPU (added 2026-12-12): launched by torch.distributed.run, which sets LOCAL_RANK / WORLD_SIZE
    rank, world = int(os.environ.get("LOCAL_RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    assert 32 % (args.micro * world) == 0, "the global batch of 32 must be micro x GPUs x accumulation"
    ddp = dict(ddp_find_unused_parameters=False, gradient_checkpointing_kwargs={"use_reentrant": False}) if world > 1 else {}
    out = args.out or os.path.join(HERE, "exp3rt", args.name, "student")
    tok = load_tokenizer(args.base)
    tok.padding_side = "right"

    recs = [r for r in ec.load(args.name) if r["split"] == "train"]
    miss = sum(r["rationale"] is None for r in recs)
    assert miss == 0, f"{miss} training targets without a teacher rationale"
    if args.limit:
        recs = recs[:args.limit]

    def encode(r):
        prompt = tok.apply_chat_template(ec.messages(args.name, r), tokenize=False, add_generation_prompt=True)
        full = prompt + " " + ec.target(r) + tok.eos_token
        ids = tok(full, add_special_tokens=False, truncation=True, max_length=1200)["input_ids"]
        n = len(tok(prompt, add_special_tokens=False)["input_ids"])
        # cap at len(ids): a prompt longer than the cut-off (33 Amazon-Books examples) left labels longer than
        # input_ids and crashed the loss (fixed 2026-12-12; such examples carry no loss, as in EXP3RT's truncation)
        return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": ([-100] * n + ids[n:])[:len(ids)]}
    train = Dataset.from_list([encode(r) for r in recs])
    trunc = sum(all(l == -100 for l in x) for x in train["labels"])
    print(f"{len(train)} examples, {trunc} with the response truncated away, "
          f"median length {sorted(map(len, train['input_ids']))[len(train) // 2]}", flush=True)

    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(args.base, quantization_config=quant, dtype=torch.bfloat16,
                                                 device_map={"": rank})
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(r=128, lora_alpha=32, lora_dropout=0.1, bias="none",
                                             target_modules=LINEAR, task_type="CAUSAL_LM"))
    targs = TrainingArguments(
        output_dir=os.path.join(out, "trainer"), num_train_epochs=args.epochs,
        per_device_train_batch_size=args.micro, gradient_accumulation_steps=32 // (args.micro * world),
        learning_rate=2e-4, lr_scheduler_type="constant_with_warmup", warmup_steps=0.03, weight_decay=0.0,
        max_grad_norm=0.3, bf16=True, logging_steps=10, save_strategy="steps", save_steps=200, save_total_limit=1,
        train_sampling_strategy="group_by_length", gradient_checkpointing=True, report_to=[], seed=args.seed, **ddp)
    trainer = Trainer(model=model, args=targs, train_dataset=train, callbacks=[SaveEpoch(out)],
                      data_collator=DataCollatorForSeq2Seq(tok, pad_to_multiple_of=8, label_pad_token_id=-100))
    resume = os.path.isdir(targs.output_dir) and any(d.startswith("checkpoint-") for d in os.listdir(targs.output_dir))
    trainer.train(resume_from_checkpoint=resume or None)
    if trainer.is_world_process_zero():
        json.dump({"args": vars(args), "n_train": len(train), "log": trainer.state.log_history},
                  open(os.path.join(out, "train_log.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
