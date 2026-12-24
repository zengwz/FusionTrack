#!/usr/bin/env python3
"""Score the tracks with an unmodified TrackEval and print the verdict.

    python3 docker/check_result.py --data <data> --work <folder of run_tracker.py>

The limits were fixed before the first run (car class, 11 validation sequences):
* the evaluator of the repository and unmodified TrackEval agree within 0.001;
* MOTA >= 91.5: EagerMOT (arXiv 2104.14682, Table V) reports 92.5 with the same
  detectors on the same sequences;
* HOTA >= 78.50: the KITTI test-server value in the abstract of the paper. The
  validation sequences are a different set, so this is only a lower bound.
"""
import argparse
import csv
import pathlib
import sys

sys.path.insert(0, "/opt/TrackEval")
import trackeval  # noqa: E402

FIELDS = ("HOTA", "DetA", "AssA", "MOTA", "MOTP", "IDF1", "IDSW", "CLR_FP", "CLR_FN")
AVERAGED = ("HOTA", "DetA", "AssA")
COUNTS = ("IDSW", "CLR_FP", "CLR_FN")


def unmodified_trackeval(data, work, split):
    evaluator = trackeval.Evaluator({
        "PRINT_RESULTS": False, "PRINT_CONFIG": False, "TIME_PROGRESS": False,
        "OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False, "PLOT_CURVES": False})
    dataset = trackeval.datasets.Kitti2DBox({
        "GT_FOLDER": str(data / "gt"), "TRACKERS_FOLDER": str(work / "evaluation/results"),
        "TRACKERS_TO_EVAL": ["sha_key"], "CLASSES_TO_EVAL": ["car"],
        "SPLIT_TO_EVAL": split, "PRINT_CONFIG": False})
    quiet = {"PRINT_CONFIG": False}
    metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(quiet),
               trackeval.metrics.Identity(quiet)]
    results, _ = evaluator.evaluate([dataset], metrics)
    table = {}
    for seq, classes in results["Kitti2DBox"]["sha_key"].items():
        merged = {k: v for metric in classes["car"].values() for k, v in metric.items()}
        table[seq] = {}
        for field in FIELDS:
            value = merged[field].mean() if field in AVERAGED else merged[field]
            table[seq][field] = float(value) if field in COUNTS else 100 * float(value)
    return table


def repository_result(work):
    """The car_detailed.csv that the evaluator of the repository wrote."""
    table = {}
    with open(work / "evaluation/results/sha_key/car_detailed.csv", encoding="ascii") as handle:
        for row in csv.DictReader(handle):
            seq = "COMBINED_SEQ" if row["seq"] == "COMBINED" else row["seq"]
            table[seq] = {}
            for field in FIELDS:
                value = float(row[field + "___AUC" if field in AVERAGED else field])
                table[seq][field] = value if field in COUNTS else 100 * value
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=pathlib.Path, required=True)
    parser.add_argument("--work", type=pathlib.Path, required=True)
    parser.add_argument("--split", choices=["val", "training"], default="val")
    args = parser.parse_args()

    reference = unmodified_trackeval(args.data, args.work, args.split)
    own = repository_result(args.work)
    print("sequence     " + "".join(f"{name:>9}" for name in FIELDS))
    for seq in sorted(reference):
        print(f"{seq:<13}" + "".join(
            f"{reference[seq][f]:9.0f}" if f in COUNTS else f"{reference[seq][f]:9.3f}"
            for f in FIELDS))
    difference = max(abs(reference[s][f] - own[s][f]) for s in reference for f in FIELDS)
    total = reference["COMBINED_SEQ"]
    checks = [
        (f"evaluators agree, largest difference {difference:.6f}", difference <= 1e-3),
        (f"MOTA {total['MOTA']:.2f} >= 91.5", total["MOTA"] >= 91.5),
        (f"HOTA {total['HOTA']:.2f} >= 78.50", total["HOTA"] >= 78.50),
    ]
    for text, passed in checks:
        print(f"[demo] {'ok  ' if passed else 'FAIL'} {text}")
    passed = all(ok for _, ok in checks)
    print(f"[demo] RESULT: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
