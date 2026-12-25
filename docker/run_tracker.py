#!/usr/bin/env python3
"""Run kitti_3DMOT.py unchanged, from a working folder outside the repository.

    python3 docker/run_tracker.py --data <data> --work <folder> [--split training]
                                  [--set key=value ...]

Two small faults stop the script of the repository; both are bridged here
without editing it:

* save_one_seq() calls tracker.format_convert(config), but the method takes no
  argument (TypeError after the first sequence).
* eval_kitti() parses the command line again and does not know --cfg_file, so
  with this option the script stops before the evaluation.

--set changes keys of config/fusion_mot.yaml for this run only.
"""
import argparse
import os
import pathlib
import sys

import yaml

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import kitti_3DMOT  # noqa: E402
from tracker.tracker import Tracker3D  # noqa: E402


def link(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        target.unlink()
    target.symlink_to(source.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=pathlib.Path, required=True)
    parser.add_argument("--work", type=pathlib.Path, required=True)
    parser.add_argument("--split", choices=["val", "training", "testing"], default="val")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()

    config = yaml.safe_load((REPO / "config/fusion_mot.yaml").read_text(encoding="utf-8"))
    if args.split == "training":
        config["tracking_seqs_val"] = list(range(21))
    elif args.split == "testing":
        config["train_or_test"] = "testing"
    for item in args.set:
        key, value = item.split("=", 1)
        if key not in config:
            parser.error(f"unknown key {key}")
        config[key] = yaml.safe_load(value)

    link(args.data, args.work / "data")
    link(args.data / "gt", args.work / "evaluation/data/tracking")
    (args.work / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    os.chdir(args.work)

    original = Tracker3D.format_convert
    Tracker3D.format_convert = lambda self, _config=None: original(self)
    if args.split == "testing":  # no public labels: only write the tracks
        kitti_3DMOT.eval_kitti = lambda: print("[tracker] test split: no evaluation")
    sys.argv = [sys.argv[0]] + (["--SPLIT_TO_EVAL", "training"] if args.split == "training" else [])
    kitti_3DMOT.tracking_val_seq(argparse.Namespace(cfg_file="config.yaml"))


if __name__ == "__main__":
    main()
