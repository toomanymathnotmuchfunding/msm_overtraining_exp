#!/usr/bin/env python3
"""
Backward-compatible wrapper around scripts/03_run_aft.py adding:
  --lr_scheduler_type <str>   (e.g., constant, cosine)
  --early_save_steps <int>    (e.g., 5 -> save every 5 steps up to --early_save_until)
  --early_save_until <int>    (e.g., 60)

All remaining flags are forwarded verbatim to scripts/03_run_aft.py.
"""
import sys
import runpy
import argparse
import transformers
from transformers import TrainerCallback


class EarlyDenseSaveCallback(TrainerCallback):
    def __init__(self, every: int, until: int):
        self.every = int(every)
        self.until = int(until)

    def on_step_end(self, args, state, control, **kwargs):
        step = int(state.global_step)
        if self.every > 0 and 0 < step <= self.until and (step % self.every == 0):
            control.should_save = True
        return control


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--lr_scheduler_type", type=str, default="")
    p.add_argument("--early_save_steps", type=int, default=0)
    p.add_argument("--early_save_until", type=int, default=0)
    ext, rest = p.parse_known_args()

    if ext.lr_scheduler_type or ext.early_save_steps > 0:
        orig_ta_init = transformers.TrainingArguments.__init__

        def patched_ta_init(self, *args, **kwargs):
            if ext.lr_scheduler_type:
                kwargs["lr_scheduler_type"] = ext.lr_scheduler_type
                if ext.lr_scheduler_type == "constant":
                    kwargs["warmup_ratio"] = 0.0
                    kwargs["warmup_steps"] = 0
            if ext.early_save_steps > 0:
                kwargs["save_total_limit"] = None
            return orig_ta_init(self, *args, **kwargs)

        transformers.TrainingArguments.__init__ = patched_ta_init

    if ext.early_save_steps > 0:
        orig_tr_init = transformers.Trainer.__init__

        def patched_tr_init(self, *args, **kwargs):
            cb = EarlyDenseSaveCallback(ext.early_save_steps, ext.early_save_until)
            cbs = list(kwargs.get("callbacks") or [])
            cbs.append(cb)
            kwargs["callbacks"] = cbs
            return orig_tr_init(self, *args, **kwargs)

        transformers.Trainer.__init__ = patched_tr_init

    print(
        f"[03b EXT] lr_scheduler_type={ext.lr_scheduler_type or 'default'} "
        f"early_save_steps={ext.early_save_steps} early_save_until={ext.early_save_until}",
        flush=True,
    )
    sys.argv = ["scripts/03_run_aft.py"] + rest
    runpy.run_path("scripts/03_run_aft.py", run_name="__main__")


if __name__ == "__main__":
    main()
