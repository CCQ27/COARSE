"""Dataset configuration and paths for COARSE."""

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Optional

THICK_MM = 4.0  # interslice spacing threshold (mm) for thick-slice scans

SPLIT_FILES = {
    "val": "folds/fold{f}_val.json",
    "test": "folds/fold{f}_test.json",
    "cch": "cch.json",
    "zju": "zju.json",
    "rt": "rt.json",
    "msd": "msd.json",
}


@dataclass(frozen=True)
class DataPaths:
    """Directory paths for manifests, inputs, reference bank, and evaluation files."""

    data_root: Path
    manifests_dir: Path
    inputs_dir: Path
    reference_dir: Path
    reports_path: Path
    support_manifest: Path
    calibration_partitions: Path
    localization_mapping: Path
    input_version: str = "DG48_v1"

    @classmethod
    def from_root(
        cls,
        data_root: Optional[str] = None,
        *,
        input_version: str = "DG48_v1",
        manifests_dir: Optional[str] = None,
        inputs_dir: Optional[str] = None,
        reference_dir: Optional[str] = None,
        reports_path: Optional[str] = None,
        support_manifest: Optional[str] = None,
        calibration_partitions: Optional[str] = None,
        localization_mapping: Optional[str] = None,
    ) -> "DataPaths":
        """Resolve dataset paths from a root directory with optional overrides."""
        root = Path(data_root or os.environ.get("COARSE_DATA_ROOT", "./data")).expanduser()
        ref_root = Path(reference_dir) if reference_dir else root / "reference"
        return cls(
            data_root=root,
            manifests_dir=Path(manifests_dir) if manifests_dir else root / "manifests",
            inputs_dir=Path(inputs_dir) if inputs_dir else root / "inputs",
            reference_dir=ref_root,
            reports_path=Path(reports_path) if reports_path else root / "reports" / "case_targets.json",
            support_manifest=Path(support_manifest) if support_manifest else ref_root / "support_geometry.json",
            calibration_partitions=(
                Path(calibration_partitions)
                if calibration_partitions
                else ref_root / "calibration_partitions.json"
            ),
            localization_mapping=(
                Path(localization_mapping)
                if localization_mapping
                else ref_root / "localization_mapping.json"
            ),
            input_version=input_version,
        )

    def feature_path(self, sid: str, rendition: str, kind: str, input_root: Optional[Path] = None) -> Path:
        """Return the precomputed patch or CLS feature path for a series."""
        if rendition not in ("thin", "slab") or kind not in ("patch", "cls"):
            raise ValueError(f"Invalid feature specification: rendition={rendition}, kind={kind}")
        folder = "block05_patch_fp16" if kind == "patch" else "final_cls_fp16"
        base = Path(input_root) if input_root is not None else self.inputs_dir
        return base / "feat" / rendition / folder / f"{sid}.npy"

    def knn_dir(self, fold: int) -> Path:
        if fold not in range(5):
            raise ValueError(f"fold must be in 0..4, got {fold}")
        return self.reference_dir / f"knn_f{fold}"

    def memory_path(self, fold: int, rendition: str) -> Path:
        return self.reference_dir / f"memory_f{fold}_{rendition}.npz"
