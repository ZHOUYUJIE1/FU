#!/usr/bin/env python3
"""Run Source-only ASR validity pilots for CIFAR-10 client-count scaling.

This is an exploratory training-budget check, not a matched-partition client
scalability benchmark: each client count receives its own Dirichlet partition.
The target client index, poison rate, trigger, seed, and per-client local epochs
are held fixed. Global rounds are scaled linearly with N relative to the
10-client / 100-round reference to compensate for the smaller per-client data
volume. Always inspect the emitted config and ASR gate before launching FU.
"""
import argparse
import importlib
import os
import random
import subprocess
import sys
import shlex
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = ROOT / "dataset"
LOG_ROOT = ROOT / "system" / "heterogeneity_runs"
RESULT_ROOT = ROOT / "results" / "exp_configs"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(DATASET_ROOT) not in sys.path:
    sys.path.insert(0, str(DATASET_ROOT))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--client-counts", nargs="+", type=int, default=[20])
    p.add_argument("--seed", type=int, default=321)
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--target-client-id", type=int, default=5)
    p.add_argument("--base-rounds", type=int, default=100)
    p.add_argument("--base-clients", type=int, default=10)
    p.add_argument("--rounds-mode", choices=["scaled", "fixed"], default="scaled")
    p.add_argument("--local-epochs", type=int, default=1)
    p.add_argument("--join-ratio", type=float, default=1.0)
    p.add_argument("--poison-rate", type=float, default=0.5)
    p.add_argument("--target-label", type=int, default=0)
    p.add_argument("--source-asr-gate", type=float, default=0.8)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--local-learning-rate", type=float, default=0.02)
    p.add_argument("--eval-gap", type=int, default=10)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--device-id", type=str, default="0")
    p.add_argument("--python", type=str, default=sys.executable)
    p.add_argument("--dataset-prefix", type=str, default="ASRscale")
    p.add_argument("--run", action="store_true", help="Actually run Source training; otherwise print commands only.")
    p.add_argument("--skip-prepare", action="store_true")
    return p.parse_args()


def make_dataset(args, n_clients):
    dataset_name = f"Cifar10_{args.dataset_prefix}_a{args.alpha:g}_s{args.seed}_c{n_clients}"
    dataset_dir = DATASET_ROOT / dataset_name
    config = dataset_dir / "config.json"
    train_dir = dataset_dir / "train"
    test_dir = dataset_dir / "test"

    if not args.skip_prepare and not (config.exists() and train_dir.exists() and test_dir.exists()):
        from dataset.generate_Cifar10 import generate_dataset
        from dataset.utils import dataset_utils

        dataset_dir.mkdir(parents=True, exist_ok=True)
        raw_source = DATASET_ROOT / "Cifar10" / "rawdata"
        raw_target = dataset_dir / "rawdata"
        if not raw_target.exists() and raw_source.exists():
            raw_target.symlink_to(raw_source, target_is_directory=True)

        dataset_utils.set_partition_config(alpha_value=float(args.alpha))
        # The generator imports utils.dataset_utils through the legacy top-level
        # package name, which is a distinct module object from dataset.utils.
        legacy_dataset_utils = importlib.import_module("utils.dataset_utils")
        if hasattr(legacy_dataset_utils, "set_partition_config"):
            legacy_dataset_utils.set_partition_config(alpha_value=float(args.alpha))
        else:
            legacy_dataset_utils.alpha = float(args.alpha)
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        generate_dataset(
            str(dataset_dir) + os.sep,
            int(n_clients),
            True,
            True,
            "dir",
        )
    elif args.skip_prepare and not (config.exists() and train_dir.exists() and test_dir.exists()):
        raise FileNotFoundError(
            f"Dataset missing for --skip-prepare: {dataset_dir}. Run once without --skip-prepare."
        )
    return dataset_name


def command_for(args, dataset_name, n_clients):
    if args.target_client_id < 0 or args.target_client_id >= n_clients:
        raise ValueError(f"target-client-id={args.target_client_id} is invalid for N={n_clients}")
    if args.rounds_mode == "scaled":
        rounds = max(1, round(args.base_rounds * n_clients / args.base_clients))
    else:
        rounds = int(args.base_rounds)

    tag = f"asr_source_s{args.seed}_a{args.alpha:g}_c{n_clients}_{args.rounds_mode}_r{rounds}"
    cmd = [
        args.python, "-u", "system/main.py",
        "--goal", "test",
        "--device", args.device,
        "--device_id", args.device_id,
        "--dataset", dataset_name,
        "--num_classes", "10",
        "--model", "ResNet18",
        "--batch_size", str(args.batch_size),
        "--local_learning_rate", str(args.local_learning_rate),
        "--global_rounds", str(rounds),
        "--local_epochs", str(args.local_epochs),
        "--algorithm", "FedAvg",
        "--join_ratio", str(args.join_ratio),
        "--random_join_ratio", "false",
        "--num_clients", str(n_clients),
        "--times", "1",
        "--eval_gap", str(args.eval_gap),
        "--random_seed", str(args.seed),
        "--result_tag", tag,
        "--forget_strategy", "gradient_reversal",
        "--target_client_id", str(args.target_client_id),
        "--source_only", "true",
        "--evaluate_only", "false",
        "--enable_backdoor_attack", "true",
        "--enable_mia_attack", "false",
        "--backdoor_auto_trigger", "true",
        "--backdoor_target_label", str(args.target_label),
        "--backdoor_label_mode", "fixed_target",
        "--backdoor_trigger_patch_size", "3",
        "--backdoor_trigger_patch_value", "1.0",
        "--backdoor_eval_source", "test",
        "--backdoor_eval_attack_portion", "1.0",
        "--backdoor_eval_exclude_target_label", "true",
        "--backdoor_train_poison_enabled", "true",
        "--backdoor_train_poison_client_id", str(args.target_client_id),
        "--backdoor_train_poison_rate", str(args.poison_rate),
        "--backdoor_train_exclude_target_label", "true",
        "--backdoor_train_seed", str(args.seed),
        "--source_asr_gate", str(args.source_asr_gate),
    ]
    return rounds, tag, cmd


def main():
    args = parse_args()
    if not (0.0 < args.join_ratio <= 1.0):
        raise ValueError("join-ratio must be in (0, 1].")
    if args.join_ratio != 1.0:
        raise ValueError("For this pilot, use join-ratio=1.0 so every client, including the poisoned target, participates in every round.")
    if args.base_clients <= 0 or args.base_rounds <= 0:
        raise ValueError("base-clients and base-rounds must be positive.")
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    for n_clients in args.client_counts:
        if n_clients < args.base_clients:
            raise ValueError("This pilot expects client-counts >= base-clients.")
        dataset_name = make_dataset(args, n_clients)
        rounds, tag, cmd = command_for(args, dataset_name, n_clients)
        log_path = LOG_ROOT / f"{tag}.log"
        print(f"\n[N={n_clients}] dataset={dataset_name}")
        print(f"[N={n_clients}] global_rounds={rounds}, local_epochs={args.local_epochs}, "
              f"join_ratio={args.join_ratio}, target_client={args.target_client_id}, "
              f"poison_rate={args.poison_rate}")
        print("COMMAND:", shlex.join(cmd))
        print("LOG:", log_path)
        if args.run:
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = args.device_id if args.device == "cuda" else ""
            with log_path.open("w", encoding="utf-8") as log:
                subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            print(f"Completed Source-only run. Inspect [Source ASR Gate] in {log_path}")
            print(f"Expected checkpoint stem: {RESULT_ROOT / ('global_model_' + dataset_name + '_FedAvg_test_1_' + tag + '.pt')}")


if __name__ == "__main__":
    main()
