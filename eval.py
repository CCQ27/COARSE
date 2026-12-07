"""Evaluation for COARSE."""

import argparse
from pathlib import Path

from config import DataPaths
from data.dataset import load_custom_manifest, load_split
from utils.metrics import aggregate_exams, evaluate_classification
from utils.runtime import atomic_json, read_json


def run_classification_from_predictions(args: argparse.Namespace, paths: DataPaths) -> dict:
    """Evaluate saved series predictions for AUC, 95% specificity metrics, and calibrated accuracy."""
    preds_by_role = read_json(Path(args.predictions))
    if args.manifest:
        rows_by_role = {"custom": load_custom_manifest(Path(args.manifest), role="custom")}
        if "custom" not in preds_by_role and "sid" in preds_by_role:
            preds_by_role = {"custom": preds_by_role}
    else:
        rows_by_role = load_split(args.fold, paths, roles=args.splits)

    split_metrics = {}
    for role, split_rows in rows_by_role.items():
        if role == "train" or role not in preds_by_role:
            continue
        pred = preds_by_role[role]
        # Aggregate series scores per examination (prefer logits when available).
        scores = pred["logit"] if "logit" in pred else pred["prob"]
        readout = "prob_mean" if "logit" in pred else "identity"
        if readout == "prob_mean":
            agg = aggregate_exams(split_rows, scores, readout="prob_mean")
        else:
            agg = aggregate_exams(split_rows, scores, readout="logit_mean")
        split_metrics[role] = {k: v for k, v in agg.items() if k != "preds"}
        auc_str = f"{agg['auc']:.6f}" if agg["auc"] is not None else "N/A"
        print(
            f"[classification] split={role} n_series={len(split_rows)} n_exams={agg['n_exams']} auc={auc_str}",
            flush=True,
        )

    # Load precomputed external calibration splits if available.
    partitions = None
    if paths.calibration_partitions.is_file():
        partitions = read_json(paths.calibration_partitions).get("external")

    eval_summary = evaluate_classification(rows_by_role, preds_by_role, partitions=partitions) if not args.manifest else None
    result = {
        "mode": "classification",
        "predictions_source": str(Path(args.predictions)),
        "fold": args.fold,
        "splits": split_metrics,
        "clinical_evaluation": eval_summary,
    }
    if args.output:
        atomic_json(Path(args.output), result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="COARSE evaluation")
    parser.add_argument("--mode",
        choices=("classification", "localization"),
        default="classification",
    )
    parser.add_argument("--predictions", default=None, help="saved predictions json")
    parser.add_argument("--checkpoint", default=None, help="model checkpoint (.pt)")
    parser.add_argument("--fold", type=int, choices=range(5), default=0, help="fold index (0-4)")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["val", "test", "cch", "zju"],
        help="evaluation splits",
    )
    parser.add_argument("--cohorts", nargs="+", default=None, help="localization cohorts")
    parser.add_argument("--manifest", default=None, help="custom manifest json")
    parser.add_argument("--data-root", default=None, help="root data dir")
    parser.add_argument("--manifests-dir", default=None, help="manifests dir")
    parser.add_argument("--inputs-dir", default=None, help="inputs dir")
    parser.add_argument("--reference-dir", default=None, help="reference dir")
    parser.add_argument("--support-manifest", default=None, help="support geometry json")
    parser.add_argument(
        "--localization-mapping",
        default=None,
        help="localization mapping json",
    )
    parser.add_argument("--output", default=None, help="output json path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = DataPaths.from_root(
        args.data_root,
        manifests_dir=args.manifests_dir,
        inputs_dir=args.inputs_dir,
        reference_dir=args.reference_dir,
        support_manifest=args.support_manifest,
        localization_mapping=args.localization_mapping,
    )
    if args.predictions:
        if args.mode != "classification":
            raise NotImplementedError("Localization map inference requires the core model modules released upon paper acceptance.")
        run_classification_from_predictions(args, paths)
        return
    raise NotImplementedError(
        "Core model modules and pretrained checkpoints will be released upon paper acceptance. "
        "Pass --predictions <path/to/preds.json> to evaluate saved series-level predictions."
    )


if __name__ == "__main__":
    main()
