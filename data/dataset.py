"""Dataset and data loading utilities for COARSE."""

from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from config import DataPaths, SPLIT_FILES, THICK_MM
from utils.runtime import read_json, seed_for


def load_features(paths: DataPaths, sid: str, rendition: str = "thin", need_patch: bool = True, input_root: Optional[Path] = None):
    """Load precomputed float16 patch (48, 576, 384) and CLS (48, 384) features for a series."""
    p_path = paths.feature_path(sid, rendition, "patch", input_root=input_root)
    c_path = paths.feature_path(sid, rendition, "cls", input_root=input_root)
    cls = np.load(c_path)
    patch = np.load(p_path) if need_patch else None
    if cls.shape != (48, 384) or cls.dtype != np.float16 or not np.isfinite(cls).all():
        raise ValueError(f"invalid CLS feature array: {c_path}")
    if need_patch and (patch.shape != (48, 576, 384) or patch.dtype != np.float16 or not np.isfinite(patch).all()):
        raise ValueError(f"invalid patch feature array: {p_path}")
    return patch, cls


def has_slab(paths: DataPaths, sid: str, input_root: Optional[Path] = None) -> bool:
    """Check whether a simulated thick-slice rendition is available for a series."""
    base = Path(input_root) if input_root is not None else paths.inputs_dir
    meta = read_json(base / "meta" / f"{sid}.json")
    return bool(meta.get("slab", False))


class GeometryCache:
    """Load per-series slice geometry and patch coordinates in LPS millimeters."""

    def __init__(self, inputs_dir: Path, input_version: str = "DG48_v1"):
        self.inputs_dir = Path(inputs_dir)
        self.root = self.inputs_dir / "geometry"
        self.input_version = input_version

    def get(self, sid: str) -> dict:
        path = self.root / f"{sid}.npz"
        with np.load(path, allow_pickle=False) as z:
            g = {
                key: np.array(z[key])
                for key in (
                    "frame_valid",
                    "view_type",
                    "interior",
                    "tissue",
                    "band",
                    "bpr",
                    "uv",
                    "xyz_lps_mm",
                    "range_mm",
                    "spacing_lps_mm",
                )
            }
        zref = np.float32(g["range_mm"][0])
        xyz = g.pop("xyz_lps_mm").astype(np.float32)
        if self.input_version == "DG48_v1":
            # Shift z relative to scan start and match fp16 storage precision.
            xyz[..., 2] -= float(g["range_mm"][0])
            xyz = xyz.astype(np.float16).astype(np.float32)
            for key in ("bpr", "uv"):
                g[key] = g[key].astype(np.float16).astype(np.float32)
        else:
            xyz[..., 2] -= zref
        # Flag scans with interslice spacing >= THICK_MM as native thick-slice.
        g.update(xyz=xyz, zref=zref, thick=bool(g["spacing_lps_mm"][2] >= THICK_MM))
        return g


class SupportGeometryLoader:
    """Load per-series sampling footprint covariance and offset tensors."""

    def __init__(self, manifest_path: Path):
        self.manifest_path = Path(manifest_path)
        data = read_json(self.manifest_path)
        self._by_root_sid: Dict[Tuple[str, str], Path] = {}
        self._by_sid: Dict[str, Path] = {}
        # Resolve manifest paths relative to the manifest directory.
        for row in data["artifacts"]:
            art_path = Path(row["artifact"]["path"])
            if not art_path.is_absolute():
                art_path = self.manifest_path.parent / art_path
            raw_root = Path(row["input_root"])
            if not raw_root.is_absolute():
                raw_root = self.manifest_path.parent / raw_root
            root = str(raw_root.resolve())
            sid = row["sid"]
            self._by_root_sid[(root, sid)] = art_path
            self._by_sid.setdefault(sid, art_path)

    @lru_cache(maxsize=256)
    def load(self, input_root: str, sid: str) -> dict:
        key = (str(Path(input_root).resolve()), sid)
        path = self._by_root_sid.get(key) or self._by_sid.get(sid)
        if path is None:
            raise KeyError(f"support geometry absent from manifest for sid='{sid}'")
        with np.load(path, allow_pickle=False) as archive:
            return {
                k: archive[k].copy()
                for k in ("covariance", "offset", "frame_identity", "spacing", "simulated_slab", "native_thick")
            }


def _normalize_entries(entries: Sequence[dict], role: str) -> List[dict]:
    """Standardize manifest keys (exam_id, person_id, case_id, group, site)."""
    rows = []
    for entry in entries:
        group = entry.get("group")
        if group is None:
            group = (
                f"{entry.get('kernel')}|{entry.get('center')}"
                if ("kernel" in entry or "center" in entry)
                else role
            )
        eid = entry.get("exam_id", entry.get("pid", entry["sid"]))
        cid = entry.get("case_id", entry.get("case", eid))
        pid = entry.get("person_id", eid)
        rows.append(
            {
                **entry,
                "exam_id": eid,
                "case_id": cid,
                "person_id": pid,
                "pid": eid,
                "case": cid,
                "group": group,
                "site": role,
            }
        )
    return rows


def load_split(fold: int, paths: DataPaths, roles: Optional[Sequence[str]] = None) -> Dict[str, List[dict]]:
    """Load validation, test, and external cohort manifests for a fold."""
    if fold not in range(5):
        raise ValueError(f"fold must be in 0..4, got {fold}")
    selected_roles = tuple(roles) if roles is not None else tuple(SPLIT_FILES.keys())
    out = {}
    for role in selected_roles:
        if role not in SPLIT_FILES:
            raise ValueError(f"unknown split role '{role}'; expected one of {tuple(SPLIT_FILES)}")
        path = paths.manifests_dir / SPLIT_FILES[role].format(f=fold)
        if not path.is_file():
            continue
        raw = read_json(path)
        entries = raw.get("entries", raw) if isinstance(raw, dict) else raw
        out[role] = _normalize_entries(entries, role)
    return out


def load_custom_manifest(manifest_path: Path, role: str = "custom") -> List[dict]:
    """Load a JSON manifest formatted as a list or an {'entries': [...]} dictionary."""
    raw = read_json(manifest_path)
    entries = raw.get("entries", raw) if isinstance(raw, dict) else raw
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"manifest must contain a nonempty list of entries: {manifest_path}")
    return _normalize_entries(entries, role)


def load_localization_mapping(mapping_path: Path) -> Tuple[dict, Dict[str, dict]]:
    """Load localization annotation mapping and per-series tumor distance and mask arrays."""
    mapping = read_json(mapping_path)
    arrays = {}
    for row in mapping["rows"]:
        if not row.get("eligible"):
            continue
        map_path = Path(row["mapping"]["map"]["path"])
        if not map_path.is_absolute():
            map_path = mapping_path.parent / map_path
        with np.load(map_path, allow_pickle=False) as archive:
            arrays[row["sid"]] = {
                key: np.array(archive[key])
                for key in ("frac", "dist", "input_support", "frame_valid", "nvox")
            }
    return mapping, arrays


def select_localization_rows(mapping_rows: Sequence[dict], rows_by_role: Dict[str, List[dict]], fold: int, cohorts: Optional[Sequence[str]] = None) -> List[dict]:
    """Select eligible localization series for a fold across PUTH test, RT, and MSD."""
    cohort_filter = {c.upper() for c in cohorts} if cohorts else None
    selected = []
    for row in mapping_rows:
        if not row.get("eligible"):
            continue
        cohort = str(row["set"]).upper()
        if cohort_filter is not None and cohort not in cohort_filter:
            continue
        is_puth = cohort == "PUTH"
        if is_puth and row["eval_fold_roles"].get(str(fold)) != "test":
            continue
        role = "test" if is_puth else cohort.lower()
        if role not in rows_by_role:
            continue
        matches = [v for v in rows_by_role[role] if v["sid"] == row["sid"]]
        if len(matches) != 1:
            raise ValueError(f"expected unique manifest row for localization sid '{row['sid']}', found {len(matches)}")
        selected.append(matches[0])
    return selected


class CoarseSeriesDataset(Dataset):
    """Multiplanar CT series dataset loading precomputed features, reference neighbors, and geometry."""

    def __init__(
        self,
        paths: DataPaths,
        rows: Sequence[dict],
        *,
        knn_dir: Optional[Path] = None,
        need_patch: bool = True,
        need_geometry: bool = True,
        p_slab: float = 0.0,
        force_slab: bool = False,
        aug_key: Optional[Tuple[int, int]] = None,
        text_targets=None,
        support_loader: Optional[SupportGeometryLoader] = None,
    ):
        if p_slab > 0 and aug_key is None:
            raise ValueError("slab augmentation requires aug_key=(seed, fold)")
        self.paths = paths
        self.rows = list(rows)
        self.knn_dir = Path(knn_dir) if knn_dir is not None else None
        self.need_patch = need_patch
        self.need_geometry = need_geometry
        self.p_slab = float(p_slab)
        self.force_slab = bool(force_slab)
        self.aug_key = aug_key
        self.epoch = 0
        self.text_targets = text_targets
        self.support_loader = support_loader if (support_loader is not None or not need_geometry) else SupportGeometryLoader(paths.support_manifest)

        self.input_roots: Dict[str, Path] = {}
        self.geometries: Dict[Path, GeometryCache] = {}
        for row in self.rows:
            raw_root = row.get("input_root")
            if raw_root is None:
                root = paths.inputs_dir
            else:
                root = Path(raw_root)
                if not root.is_absolute():
                    root = paths.data_root / root
            self.input_roots[row["sid"]] = root
            if root not in self.geometries:
                self.geometries[root] = GeometryCache(root, input_version=paths.input_version)

    def __len__(self) -> int:
        return len(self.rows)

    def rendition(self, sid: str, thick: bool) -> str:
        """Select native thin-slice or simulated thick-slice rendition for a series."""
        if thick or not (self.force_slab or self.p_slab > 0):
            return "thin"
        if not has_slab(self.paths, sid, input_root=self.input_roots[sid]):
            raise ValueError(f"thin series lacks required slab augmentation: {sid}")
        if self.force_slab:
            return "slab"
        draw = seed_for(*self.aug_key, self.epoch, sid, "rendition") / float(2 ** 63 - 1)
        return "slab" if draw < self.p_slab else "thin"

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        sid = row["sid"]
        root = self.input_roots[sid]
        g = self.geometries[root].get(sid)
        ren = self.rendition(sid, g["thick"])
        patch, cls = load_features(self.paths, sid, ren, need_patch=self.need_patch, input_root=root)

        item = {
            "cls": torch.from_numpy(cls),
            "frame_valid": torch.from_numpy(g["frame_valid"]),
            "view_type": torch.from_numpy(g["view_type"].astype(np.int64)),
            "interior": torch.from_numpy(g["interior"] & g["frame_valid"][:, None]),  # valid slices only
            "tissue": torch.from_numpy(g["tissue"]),
            "band": torch.from_numpy(g["band"].astype(np.int64)),
            "bpr": torch.from_numpy(g["bpr"].astype(np.float32)),
            "uv": torch.from_numpy(g["uv"].astype(np.float32)),
            "xyz": torch.from_numpy(g["xyz"].astype(np.float32)),
            "label": float(row.get("label", 0)),
            "index": index,
            "slab": torch.tensor(int(ren == "slab" or g["thick"])),
        }
        if self.need_patch:
            item["patch"] = torch.from_numpy(patch)
        if self.knn_dir is not None:
            kind = "slab" if (ren == "slab" or g["thick"]) else "thin"
            # Scatter valid-patch KNN indices and similarities into (48, 576, 16) grids.
            with np.load(self.knn_dir / kind / f"{sid}.npz", allow_pickle=False) as k:
                idx = np.zeros((48, 576, 16), np.int32)
                sim = np.zeros((48, 576, 16), np.float16)
                mask = g["interior"] & g["frame_valid"][:, None]
                idx[mask], sim[mask] = k["idx"], k["sim"]
            item["knn_idx"] = torch.from_numpy(idx)
            item["knn_sim"] = torch.from_numpy(sim)
        if self.text_targets is not None:
            cancer, abn = self.text_targets(row)
        else:
            # Fill unknown segment targets with -1 when clinical text labels are absent.
            cancer = np.full(6, -1.0, dtype=np.float32)
            abn = np.full(6, -1.0, dtype=np.float32)
        item["seg_cancer"] = torch.from_numpy(cancer)
        item["seg_abn"] = torch.from_numpy(abn)
        if self.need_geometry:
            sg = self.support_loader.load(str(root), sid)
            simulated = bool(item["slab"]) and not bool(sg["native_thick"])
            if simulated and not bool(sg["simulated_slab"]):
                raise ValueError(f"simulated slab support geometry absent for {sid}")
            # Index 0: native spacing footprint; index 1: simulated thick-slice footprint.
            kind = int(simulated)
            item.update(
                support_cov=torch.from_numpy(sg["covariance"][kind].copy()),
                support_offset=torch.from_numpy(sg["offset"][kind].copy()),
                frame_identity=torch.from_numpy(sg["frame_identity"].copy()),
                native_spacing=torch.from_numpy(sg["spacing"].copy()),
            )
        return item


def collate_series(items: Sequence[dict]) -> dict:
    """Collate series samples into a batch while keeping dataset indices as a list."""
    out = {k: torch.stack([item[k] for item in items]) for k in items[0] if k not in ("label", "index")}
    out["label"] = torch.tensor([item["label"] for item in items], dtype=torch.float32)
    out["index"] = [item["index"] for item in items]
    return out
