"""Classification and localization metrics."""

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


CALIBRATION_SEED = 20261106  # fixed seed for stratified calibration splits
SCREENING_COHORTS = {"test": "PUTH", "cch": "CCH", "zju": "ZJU"}
CONFIRMED_COHORTS = {"rt": "RT", "msd": "MSD"}


def _required_id(row: dict, name: str) -> str:
    value = row.get(name)
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"missing or invalid {name}")
    return value


def exam_id(row: dict) -> str:
    return _required_id(row, "exam_id")


def person_id(row: dict) -> str:
    return _required_id(row, "person_id")


def binary_label(row: dict) -> int:
    label = row.get("label")
    if type(label) is not int or label not in (0, 1):
        raise ValueError("label must be integer 0 or 1")
    return label


def exam_labels(rows: Sequence[dict]) -> Dict[str, int]:
    """Map each exam_id to its binary label and check consistency across series."""
    labels, persons = {}, {}
    for row in rows:
        eid, pid, y = exam_id(row), person_id(row), binary_label(row)
        if eid in labels and labels[eid] != y:
            raise ValueError(f"conflicting labels within examination: {eid}")
        if eid in persons and persons[eid] != pid:
            raise ValueError(f"multiple persons within examination: {eid}")
        labels[eid], persons[eid] = y, pid
    return labels


def equal_frequency_ece(labels: np.ndarray, scores: np.ndarray, bins: int = 10) -> float:
    """Compute expected calibration error over equal-frequency score bins."""
    order = np.argsort(scores, kind="mergesort")
    edges = np.linspace(0, len(order), bins + 1, dtype=int)
    return float(
        sum(
            (edges[i + 1] - edges[i])
            / len(order)
            * abs(
                scores[order[edges[i] : edges[i + 1]]].mean()
                - labels[order[edges[i] : edges[i + 1]]].mean()
            )
            for i in range(bins)
            if edges[i + 1] > edges[i]
        )
    )


def aggregate_exams(rows: Sequence[dict], logits: Sequence[float], readout: str = "prob_mean") -> dict:
    """Aggregate series logits per examination and compute discrimination and calibration metrics."""
    rows, logits = list(rows), list(logits)
    if len(rows) != len(logits) or not rows:
        raise ValueError("examination rows and logits must be nonempty and aligned")
    labels = exam_labels(rows)
    grouped, persons = {}, {}
    for row, value in zip(rows, logits):
        if not math.isfinite(float(value)):
            raise ValueError("nonfinite sequence logit")
        eid = exam_id(row)
        grouped.setdefault(eid, []).append(float(value))
        persons[eid] = person_id(row)
    exams = []
    for eid in sorted(grouped):
        values = np.asarray(grouped[eid], np.float64)
        # Combine series logits per examination using mean odds or mean probability in float64.
        if readout == "odds_mean":
            logit = float(np.logaddexp.reduce(values) - np.log(len(values)))
        elif readout == "prob_mean":
            lp = np.logaddexp.reduce(-np.logaddexp(0.0, -values)) - np.log(len(values))
            lq = np.logaddexp.reduce(-np.logaddexp(0.0, values)) - np.log(len(values))
            logit = float(lp - lq)
        else:
            raise ValueError(f"unknown examination readout: {readout}")
        exams.append(
            {
                "exam_id": eid,
                "person_id": persons[eid],
                "label": labels[eid],
                "logit": logit,
                "score": float(np.exp(-np.logaddexp(0.0, -logit))),
                "n_bags": len(values),
            }
        )
    y = np.asarray([r["label"] for r in exams], np.int64)
    z = np.asarray([r["logit"] for r in exams], np.float64)
    p = np.asarray([r["score"] for r in exams], np.float64)
    return {
        "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "exam_bce": float(np.mean(np.logaddexp(0.0, z) - y * z)),
        "brier": float(np.mean((p - y) ** 2)),
        "ece_10_equal_freq": equal_frequency_ece(y, p),
        "n_exams": len(exams),
        "n_persons": len(set(persons.values())),
        "n_bags": len(rows),
        "n_pos": int(y.sum()),
        "n_neg": int(len(y) - y.sum()),
        "score_aggregation": readout,
        "median_neg": float(np.median(p[y == 0])) if (y == 0).any() else None,
        "median_pos": float(np.median(p[y == 1])) if (y == 1).any() else None,
        "preds": exams,
    }


def center_auc(rows: Sequence[dict], probs: Sequence[float]) -> Tuple[Optional[float], dict]:
    """Average series probabilities per examination and compute AUC and calibration metrics."""
    rows, probs = list(rows), list(probs)
    if len(rows) != len(probs) or not rows:
        raise ValueError("rows and probabilities must be nonempty and aligned")
    labels = exam_labels(rows)
    grouped, persons = {}, {}
    for row, score in zip(rows, probs):
        score = float(score)
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError(f"invalid probability score: {score}")
        eid = exam_id(row)
        grouped.setdefault(eid, []).append(score)
        persons[eid] = person_id(row)
    exams = [
        {
            "exam_id": eid,
            "person_id": persons[eid],
            "label": labels[eid],
            "score": float(np.mean(grouped[eid])),
            "n_bags": len(grouped[eid]),
        }
        for eid in sorted(grouped)
    ]
    y = np.asarray([r["label"] for r in exams], dtype=np.int64)
    p = np.asarray([r["score"] for r in exams], dtype=np.float64)
    result = {
        "auc": None if len(np.unique(y)) < 2 else float(roc_auc_score(y, p)),
        "exam_bce": float(-np.mean(y * np.log(np.clip(p, 1e-12, 1.0)) + (1 - y) * np.log(np.clip(1.0 - p, 1e-12, 1.0)))),
        "brier": float(np.mean((p - y) ** 2)),
        "ece_10_equal_freq": equal_frequency_ece(y, p),
        "n_exams": len(exams),
        "n_persons": len(set(persons.values())),
        "n_bags": len(rows),
        "n_pos": int(y.sum()),
        "n_neg": int(len(y) - y.sum()),
        "preds": exams,
    }
    return result["auc"], result


def confusion_metrics(labels, predictions) -> dict:
    """Compute confusion counts, accuracy, sensitivity, specificity, predictive values, and F1."""
    labels = np.asarray(labels, dtype=int)
    predictions = np.asarray(predictions, dtype=bool)
    if labels.shape != predictions.shape or not len(labels) or set(labels) != {0, 1}:
        raise ValueError("binary classification metrics require both classes")
    tp = int(np.sum((labels == 1) & predictions))
    fn = int(np.sum((labels == 1) & ~predictions))
    tn = int(np.sum((labels == 0) & ~predictions))
    fp = int(np.sum((labels == 0) & predictions))
    ratio = lambda num, den: num / den if den else None
    return {
        "n": len(labels),
        "n_pos": tp + fn,
        "n_neg": tn + fp,
        "confusion": {"tp": tp, "fn": fn, "tn": tn, "fp": fp},
        "accuracy": (tp + tn) / len(labels),
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "balanced_accuracy": 0.5 * (tp / (tp + fn) + tn / (tn + fp)),
        "precision": ratio(tp, tp + fp),
        "negative_predictive_value": ratio(tn, tn + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
    }


def source95_threshold(val_records: Sequence[dict]) -> float:
    """Select the operating threshold targeting >=95% specificity on validation negatives."""
    negatives = np.sort([row["score"] for row in val_records if row["label"] == 0])[::-1]
    if not len(negatives) or not np.isfinite(negatives).all():
        raise ValueError("source95 threshold requires finite validation negative scores")
    # Step above the 95th-percentile negative score so >= guarantees >=95% specificity.
    return float(np.nextafter(negatives[int(np.floor(0.05 * len(negatives)))], np.inf))


def _select_accuracy_threshold(records: Sequence[dict]) -> Tuple[float, dict]:
    """Select the threshold maximizing accuracy, breaking ties by specificity and higher threshold."""
    labels = np.asarray([r["label"] for r in records], dtype=int)
    scores = np.asarray([r["score"] for r in records], dtype=float)
    candidates = np.append(np.unique(scores), np.nextafter(np.max(scores), np.inf))
    key = lambda t: (
        int(np.sum((scores >= t) == (labels == 1))),
        int(np.sum((labels == 0) & (scores < t))),
        float(t),
    )
    threshold = float(max(candidates, key=key))
    return threshold, {"candidates": len(candidates), "calibration_metrics": confusion_metrics(labels, scores >= threshold)}


def _external_partitions(records: Sequence[dict]) -> List[dict]:
    """Build five-fold splits without patient overlap for external threshold calibration."""
    by_person = {}
    for row in records:
        by_person.setdefault(row["person_id"], {})[row["exam_id"]] = row["label"]
    persons = sorted(by_person)
    labels = np.asarray([next(iter(by_person[p].values())) for p in persons])
    out = []
    skf = StratifiedKFold(5, shuffle=True, random_state=CALIBRATION_SEED)
    for fold, (cal_idx, eval_idx) in enumerate(skf.split(persons, labels)):
        cp = [persons[i] for i in cal_idx]
        ep = [persons[i] for i in eval_idx]
        out.append(
            {
                "fold": fold,
                "calibration_exam_ids": [eid for p in cp for eid in by_person[p]],
                "evaluation_exam_ids": [eid for p in ep for eid in by_person[p]],
            }
        )
    return out


def _calibrated_accuracy(records: Sequence[dict], validation=None, partitions=None) -> dict:
    """Evaluate accuracy using a validation threshold or out-of-fold external calibration."""
    by_exam = {r["exam_id"]: r for r in records}
    decisions, thresholds = {}, []
    if validation is not None:
        threshold, fit = _select_accuracy_threshold(validation)
        thresholds.append({"partition": "PUTH_validation", "threshold": threshold, **fit})
        decisions = {eid: {"prediction": row["score"] >= threshold, "threshold": threshold} for eid, row in by_exam.items()}
    else:
        parts = partitions if partitions is not None else _external_partitions(records)
        for part in parts:
            cal = [by_exam[eid] for eid in part["calibration_exam_ids"]]
            test = [by_exam[eid] for eid in part["evaluation_exam_ids"]]
            threshold, fit = _select_accuracy_threshold(cal)
            thresholds.append({"partition": part["fold"], "threshold": threshold, **fit})
            for row in test:
                decisions[row["exam_id"]] = {"prediction": row["score"] >= threshold, "threshold": threshold}
    labels = np.asarray([r["label"] for r in records], dtype=int)
    scores = np.asarray([r["score"] for r in records], dtype=float)
    metrics = confusion_metrics(labels, [decisions[r["exam_id"]]["prediction"] for r in records])
    metrics["auc"] = float(roc_auc_score(labels, scores))
    return {"metrics": metrics, "thresholds": thresholds}


def evaluate_classification(rows_by_role: Dict[str, List[dict]], predictions_by_role: Dict[str, dict], partitions: Optional[dict] = None) -> dict:
    """Evaluate AUC, 95% specificity operating metrics, and calibrated accuracy across cohorts."""
    scores = {}
    for role, entries in rows_by_role.items():
        if role == "train" or role not in predictions_by_role:
            continue
        pred = predictions_by_role[role]
        if pred["sid"] != [r["sid"] for r in entries]:
            raise ValueError(f"prediction sequence order mismatch for role '{role}'")
        scores[role] = center_auc(entries, pred["prob"])[1]
    # Fix the 95% specificity operating threshold on internal validation negatives.
    threshold = source95_threshold(scores["val"]["preds"]) if "val" in scores else None
    result = {"source95_threshold": threshold, "centers": {}}
    for role, center in SCREENING_COHORTS.items():
        if role not in scores:
            continue
        records = scores[role]["preds"]
        center_out = {
            "auc": scores[role]["auc"],
            "n_exams": scores[role]["n_exams"],
            "n_persons": scores[role]["n_persons"],
            "n_sequences": scores[role]["n_bags"],
            "exam_bce": scores[role]["exam_bce"],
            "brier": scores[role]["brier"],
            "ece_10_equal_freq": scores[role]["ece_10_equal_freq"],
        }
        if threshold is not None and scores[role]["auc"] is not None:
            labels = np.asarray([r["label"] for r in records], dtype=int)
            vals = np.asarray([r["score"] for r in records], dtype=float)
            s95 = confusion_metrics(labels, vals >= threshold)
            s95["auc"] = scores[role]["auc"]
            center_out["source95"] = s95
            # Calibrate internal test on validation; calibrate external cohorts out-of-fold.
            if role == "test" and "val" in scores:
                center_out["calibrated"] = _calibrated_accuracy(records, validation=scores["val"]["preds"])
            elif role != "test":
                part = (partitions or {}).get(center)
                center_out["calibrated"] = _calibrated_accuracy(records, partitions=part)
        center_out["examinations"] = records
        result["centers"][center] = center_out
    for role, center in CONFIRMED_COHORTS.items():
        if role not in scores:
            continue
        records = scores[role]["preds"]
        detected = sum(r["score"] >= threshold for r in records) if threshold is not None else None
        result["centers"][center] = {
            "positive_only": True,
            "n_cases": len(records),
            "n_sequences": scores[role]["n_bags"],
            "detected": detected,
            "detection": detected / len(records) if detected is not None and records else None,
            "examinations": records,
        }
    return result


def localization_metrics(maps: Dict[str, dict], lesion: dict, geometry_cache, expected_sids, key: str = "evidence") -> List[dict]:
    """Compute top-1 localization Hit@10 (within 10 mm of tumor) over candidate support."""
    index = {sid: i for i, sid in enumerate(lesion["sids"].tolist())}
    records = []
    for sid in sorted(expected_sids):
        if sid not in maps or key not in maps[sid]:
            raise ValueError(f"missing {key} map for annotated series: {sid}")
        i, m = index[sid], maps[sid]
        frac = lesion["frac"][i].astype(np.float32)
        dist = lesion["dist"][i].astype(np.float32)
        g = geometry_cache.get(sid)
        # Tumor patches with >=25% lesion overlap on valid tissue slices.
        tumour = g["interior"] & g["tissue"] & g["frame_valid"][:, None] & (frac >= 0.25)
        sup = np.asarray(m["support"], dtype=bool)
        if not sup.any():
            raise ValueError(f"empty support for annotated series: {sid}")
        # Mask inactive patches to -inf so argmax selects the top-1 candidate.
        e = np.where(sup, np.asarray(m[key], dtype=np.float32), -np.inf)
        top = np.unravel_index(int(np.argmax(e)), e.shape)
        top3 = np.argsort(-e.max(1))[:3]
        records.append(
            {
                "sid": sid,
                "set": str(lesion["sets"][i]),
                "covered": bool((frac > 0).any()),
                "cand_hit": bool((sup & (frac >= 0.25)).any()),
                "n_support": int(sup.sum()),
                "retention": float((sup & tumour).sum() / tumour.sum()) if tumour.any() else None,
                "hit10": bool(dist[top] <= 10.0),
                "dist": float(dist[top]),
                "top3_frames_tumour": bool((frac[top3] > 0).any()),
                "random10": float((dist[sup] <= 10.0).mean()),
                "top1_frame": int(top[0]),
                "top1_patch": int(top[1]),
            }
        )
    return records


def evaluate_localization_maps(maps: Dict[str, dict], mapping_rows: Sequence[dict], arrays: Dict[str, dict], expected_sids, geometry_cache) -> List[dict]:
    """Validate candidate support maps against input masks and compute localization metrics."""
    by_sid = {row["sid"]: row for row in mapping_rows}
    sids = sorted(expected_sids)
    lesion = {
        "sids": np.asarray(sids),
        "sets": np.asarray([by_sid[sid]["set"] for sid in sids]),
        "frac": np.stack([arrays[sid]["frac"] for sid in sids]),
        "dist": np.stack([arrays[sid]["dist"] for sid in sids]),
    }
    adapted = {}
    for sid in sids:
        ev = np.asarray(maps[sid]["evidence"], dtype=np.float32)
        sup = np.asarray(maps[sid]["support"], dtype=bool)
        if ev.shape != (48, 576) or sup.shape != (48, 576) or not sup.any():
            raise ValueError(f"invalid localization map for {sid}")
        if np.any(sup & ~arrays[sid]["input_support"]) or not np.isfinite(ev[sup]).all():
            raise ValueError(f"support outside input mask or nonfinite evidence for {sid}")
        adapted[sid] = {"evidence": ev, "support": sup}
    records = localization_metrics(adapted, lesion, geometry_cache, sids)
    for rec in records:
        row = by_sid[rec["sid"]]
        for field in ("case", "exam_id", "person_id", "analysis_group", "target"):
            if field in row:
                rec[field] = row[field]
    return records


def localization_summaries(records: Sequence[dict]) -> dict:
    """Summarize Hit@10 per cohort (PUTH, RT, MSD) and analysis stratum."""
    def _summarize(chosen):
        return {
            "n_series": len(chosen),
            "n_exams": len({r.get("exam_id", r["sid"]) for r in chosen}),
            "hits": int(sum(r["hit10"] for r in chosen)),
            "hit10": float(np.mean([r["hit10"] for r in chosen])) if chosen else None,
            "mean_dist_mm": float(np.mean([r["dist"] for r in chosen])) if chosen else None,
            "top3_frames_tumour": float(np.mean([r["top3_frames_tumour"] for r in chosen])) if chosen else None,
        }

    centers = {
        name: _summarize([r for r in records if str(r["set"]).upper() == name])
        for name in ("PUTH", "RT", "MSD")
    }
    strata = {
        name: _summarize([r for r in records if r.get("analysis_group") == name])
        for name in sorted({r["analysis_group"] for r in records if "analysis_group" in r})
    }
    return {"centers": centers, "strata": strata}
