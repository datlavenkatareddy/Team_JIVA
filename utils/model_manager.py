"""
JIVA Unified Model Acquisition, Local Cache, and Readiness Manager.

Separates:
1. Model registry metadata (repo IDs, task, size, license, local vs hosted status)
2. Local cache discovery (checks both standard Hugging Face Hub cache & JIVA local artifacts)
3. Safe resumable downloads via huggingface_hub.snapshot_download (never commits secrets or large weights)
4. Model readiness inspection for Dashboard, Offline diagnostics, and Modalities
5. Support for CLI pre-download (`python -m utils.model_manager --download-all`)
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
LOCAL_MODELS_DIR = BASE_DIR / "models"
HF_LOCAL_CACHE_DIR = BASE_DIR / ".model_cache"


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    modality: str
    repo_or_path: str
    source_type: str  # "bundled", "hf_local", "hf_cached_agent", "hosted_dedicated"
    approx_size_mb: float
    license_name: str
    required_files: Tuple[str, ...]
    offline_capable: bool
    requires_token: bool
    notes: str


MODEL_REGISTRY: Dict[str, ModelSpec] = {
    "voc_classifier": ModelSpec(
        key="voc_classifier",
        display_name="VOC Breath Classifier & CH2O Regressor",
        modality="VOC",
        repo_or_path="models/best_classifier.pkl",
        source_type="bundled",
        approx_size_mb=0.9,
        license_name="Project Artifact (scikit-learn)",
        required_files=("best_classifier.pkl", "best_regressor.pkl", "preprocessing_pipeline.pkl", "label_encoder.pkl"),
        offline_capable=True,
        requires_token=False,
        notes="Bundled 27-biomarker classifier, CH2O MLP regressor, and SHAP explainability.",
    ),
    "video_physformer": ModelSpec(
        key="video_physformer",
        display_name="PhysFormer ViT-ST (VIPL-HR Fold 1)",
        modality="Video rPPG",
        repo_or_path="models/Physformer_VIPL_fold1.pkl",
        source_type="bundled",
        approx_size_mb=28.4,
        license_name="Research Checkpoint",
        required_files=("Physformer_VIPL_fold1.pkl",),
        offline_capable=True,
        requires_token=False,
        notes="Bundled Spatio-Temporal Vision Transformer for facial video rPPG heart-rate estimation.",
    ),
    "xray_convnext": ModelSpec(
        key="xray_convnext",
        display_name="Chest X-ray ConvNeXt-V2 Classifier",
        modality="X-ray",
        repo_or_path="kiselyovd/chest-xray-classifier",
        source_type="hf_local",
        approx_size_mb=106.3,
        license_name="MIT",
        required_files=("config.json", "preprocessor_config.json", "model.safetensors"),
        offline_capable=True,
        requires_token=False,
        notes="ConvNeXt-V2-Tiny trained on pediatric radiographs (normal, bacterial_pneumonia, viral_pneumonia).",
    ),
    "audio_respiratory_events": ModelSpec(
        key="audio_respiratory_events",
        display_name="AST Respiratory Event Classifier (AudioSet)",
        modality="Respiratory Audio",
        repo_or_path="MIT/ast-finetuned-audioset-10-10-0.4593",
        source_type="hf_local",
        approx_size_mb=330.4,
        license_name="BSD-3-Clause",
        required_files=("config.json", "preprocessor_config.json", "model.safetensors"),
        offline_capable=True,
        requires_token=False,
        notes="MIT Audio Spectrogram Transformer detecting Cough, Breathing, Wheeze, Gasp, Heart sounds, and Murmur.",
    ),
    "audio_icbhi": ModelSpec(
        key="audio_icbhi",
        display_name="ICBHI 2017 Crackle/Wheeze AST Classifier",
        modality="Respiratory Audio",
        repo_or_path="fabiocat/icbhi_classification",
        source_type="hf_local",
        approx_size_mb=327.2,
        license_name="MIT AST-14-14 Encoder + Research Head",
        required_files=("config.json", "model.safetensors"),
        offline_capable=True,
        requires_token=False,
        notes="Multi-label AST classifier on ICBHI 2017 lung auscultation challenge (Crackle & Wheeze detection).",
    ),
    "laya_agent": ModelSpec(
        key="laya_agent",
        display_name="Laya Orchestrator LLM (Qwen3.5-0.8B)",
        modality="JIVA Agent",
        repo_or_path="Qwen/Qwen3.5-0.8B",
        source_type="hf_cached_agent",
        approx_size_mb=1500.0,
        license_name="Apache-2.0",
        required_files=("config.json",),
        offline_capable=True,
        requires_token=False,
        notes="Used internally by existing Laya VegaAgent (with deterministic router fallback).",
    ),
    "medgemma_2_e4b": ModelSpec(
        key="medgemma_2_e4b",
        display_name="Google MedGemma 2 E4B IT (Optional Dedicated Hosted)",
        modality="X-ray / Audio / VLM (Hosted)",
        repo_or_path="google/medgemma-2-E4B-it",
        source_type="hosted_dedicated",
        approx_size_mb=15282.5,
        license_name="HAI-DEF (Gated)",
        required_files=(),
        offline_capable=False,
        requires_token=True,
        notes="Gated 15.3 GB any-to-any model; no free HF serverless provider. Requires JIVA_MEDGEMMA_ENDPOINT_URL + HF_TOKEN.",
    ),
}


def get_free_disk_gb(path: Path = BASE_DIR) -> float:
    try:
        return round(shutil.disk_usage(str(path)).free / (1024 ** 3), 2)
    except Exception:
        return 0.0


def _locate_hf_snapshot(repo_id: str, required_files: Tuple[str, ...]) -> Optional[Path]:
    """
    Searches JIVA/.model_cache first and then the default Hugging Face Hub cache (~/.cache/huggingface/hub)
    without performing any network request. Returns validated local snapshot directory or None.
    """
    candidates: List[Path] = []
    safe_dir_name = "models--" + repo_id.replace("/", "--")

    local_custom = HF_LOCAL_CACHE_DIR / safe_dir_name / "snapshots"
    candidates.append(local_custom)

    hf_home = Path(os.getenv("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    candidates.append(hf_home / "hub" / safe_dir_name / "snapshots")

    for snap_root in candidates:
        if not snap_root.exists():
            continue
        for snap in sorted(snap_root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not snap.is_dir():
                continue
            all_ok = True
            for fname in required_files:
                fpath = snap / fname
                if not fpath.exists():
                    all_ok = False
                    break
                if fname.endswith((".safetensors", ".bin", ".pkl", ".pt")) and fpath.stat().st_size < 1024:
                    all_ok = False
                    break
            if all_ok:
                return snap
    return None


def check_model_status(key: str) -> Dict[str, object]:
    """
    Inspects local availability and readiness for a single registered model without downloading.
    Returns explicit status dictionary for UI dashboards and runtime routing.
    """
    spec = MODEL_REGISTRY[key]

    if spec.source_type == "bundled":
        missing = [f for f in spec.required_files if not (LOCAL_MODELS_DIR / f).exists()]
        ready = len(missing) == 0
        return {
            "key": key,
            "display_name": spec.display_name,
            "modality": spec.modality,
            "repo_or_path": spec.repo_or_path,
            "status": "ready" if ready else "missing",
            "status_label": "Ready (Bundled Locally)" if ready else f"Missing ({', '.join(missing)})",
            "local_path": str(LOCAL_MODELS_DIR) if ready else None,
            "approx_size_mb": spec.approx_size_mb,
            "offline_available": ready,
            "license": spec.license_name,
            "notes": spec.notes,
        }

    if spec.source_type == "hosted_dedicated":
        from utils.hf_client import get_endpoint_config, has_hf_token

        ep = get_endpoint_config("JIVA_MEDGEMMA_ENDPOINT_URL")
        tok = has_hf_token()
        configured = bool(ep and tok)
        return {
            "key": key,
            "display_name": spec.display_name,
            "modality": spec.modality,
            "repo_or_path": spec.repo_or_path,
            "status": "ready_hosted" if configured else "unconfigured_hosted",
            "status_label": "Configured (Hosted Endpoint)" if configured else "Hosted Only (Requires Dedicated Endpoint + HF_TOKEN)",
            "local_path": None,
            "approx_size_mb": spec.approx_size_mb,
            "offline_available": False,
            "license": spec.license_name,
            "notes": spec.notes,
        }

    # hf_local or hf_cached_agent
    snap = _locate_hf_snapshot(spec.repo_or_path, spec.required_files)
    ready = snap is not None
    return {
        "key": key,
        "display_name": spec.display_name,
        "modality": spec.modality,
        "repo_or_path": spec.repo_or_path,
        "status": "ready" if ready else "missing",
        "status_label": "Ready (Cached Locally)" if ready else "Missing (Initial Download Needed)",
        "local_path": str(snap) if ready else None,
        "approx_size_mb": spec.approx_size_mb,
        "offline_available": ready,
        "license": spec.license_name,
        "notes": spec.notes,
    }


def get_all_model_statuses() -> List[Dict[str, object]]:
    """Returns readiness summary for every model in MODEL_REGISTRY."""
    return [check_model_status(k) for k in MODEL_REGISTRY]


def ensure_hf_model_cached(
    key: str,
    allow_download: bool = True,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Tuple[Optional[Path], Optional[str]]:
    """
    Ensures a local Hugging Face model (`hf_local`) is cached and validated on disk.
    1. Checks existing JIVA/.model_cache & ~/.cache/huggingface/hub first (no token, no internet).
    2. If missing and allow_download=True and internet is reachable, downloads required files safely.
    3. Validates required files exist with non-zero weight sizes before returning snapshot Path.
    Returns (snapshot_path, error_message).
    """
    if key not in MODEL_REGISTRY:
        return None, f"Unknown model registry key: {key}"

    spec = MODEL_REGISTRY[key]
    existing = _locate_hf_snapshot(spec.repo_or_path, spec.required_files)
    if existing is not None:
        return existing, None

    if not allow_download:
        return None, f"Model '{spec.repo_or_path}' is not cached locally and downloads are disabled (offline mode)."

    if os.getenv("HF_HUB_OFFLINE", "").strip() == "1":
        return None, f"Model '{spec.repo_or_path}' is not cached locally (HF_HUB_OFFLINE=1)."

    free_gb = get_free_disk_gb()
    needed_gb = max(0.5, (spec.approx_size_mb / 1024.0) * 1.5)
    if free_gb > 0 and free_gb < needed_gb:
        return None, f"Insufficient disk space ({free_gb:.2f} GB free; need ~{needed_gb:.2f} GB) to download {spec.repo_or_path}."

    from utils.helpers import check_connectivity

    if not check_connectivity():
        return None, f"No internet connection detected to download missing model '{spec.repo_or_path}' (~{spec.approx_size_mb:.0f} MB)."

    try:
        from huggingface_hub import snapshot_download

        HF_LOCAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        if progress_cb:
            progress_cb(f"Downloading {spec.display_name} ({spec.repo_or_path}, ~{spec.approx_size_mb:.0f} MB)...")

        from utils.hf_client import get_hf_token

        token = get_hf_token() if spec.requires_token else None
        allow_patterns = list(spec.required_files)
        if "preprocessor_config.json" not in allow_patterns and spec.key != "audio_icbhi":
            allow_patterns.append("preprocessor_config.json")

        snap_dir = snapshot_download(
            repo_id=spec.repo_or_path,
            cache_dir=str(HF_LOCAL_CACHE_DIR),
            allow_patterns=allow_patterns,
            token=token,
        )
        snap_path = Path(snap_dir)
        # Validate integrity after download
        verified = _locate_hf_snapshot(spec.repo_or_path, spec.required_files)
        if verified is None:
            return None, f"Downloaded snapshot for '{spec.repo_or_path}' failed file integrity verification."
        return snap_path, None
    except Exception as exc:
        return None, f"Failed to acquire '{spec.repo_or_path}': {exc}"


def download_all_local_models(progress_cb: Optional[Callable[[str], None]] = None) -> Dict[str, Tuple[bool, str]]:
    """Pre-fetches all CPU-compatible local HF models (`xray_convnext`, `audio_respiratory_events`, `audio_icbhi`)."""
    results: Dict[str, Tuple[bool, str]] = {}
    for key, spec in MODEL_REGISTRY.items():
        if spec.source_type != "hf_local":
            continue
        path, err = ensure_hf_model_cached(key, allow_download=True, progress_cb=progress_cb)
        if path is not None:
            results[key] = (True, str(path))
        else:
            results[key] = (False, err or "Unknown error")
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="JIVA Local Model Cache & Readiness Manager")
    parser.add_argument("--status", action="store_true", help="Print local model readiness table")
    parser.add_argument("--download-all", action="store_true", help="Download all CPU-compatible local HF models")
    args = parser.parse_args()

    if args.download_all:
        res = download_all_local_models(progress_cb=lambda msg: print("[DOWNLOAD]", msg))
        for k, (ok, info) in res.items():
            print(f"{k}: {'OK' if ok else 'FAIL'} -> {info}")

    if args.status or not args.download_all:
        for st_info in get_all_model_statuses():
            print(f"{st_info['key']:25s} | {st_info['modality']:22s} | {st_info['status_label']} | {st_info['repo_or_path']}")
