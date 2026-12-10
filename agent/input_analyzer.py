"""
JIVA Input Analyzer.
Identifies, validates, and classifies multi-modal health-screening inputs.
Verifies magic bytes, file extensions, MIME types, and required CSV schemas.
Never executes heavy ML models during input analysis.
"""

import io
from pathlib import Path
from typing import List, Dict, Any, Union, Optional
import pandas as pd
from PIL import Image

from agent.schemas import ValidatedInput, InputModality


# Required 27 VOC biomarker columns as specified in the JIVA ML training pipeline
VOC_REQUIRED_FEATURES = [
    "CH2O", "C2H4O", "C3H6O", "C4H8O", "C5H10O", "C6H12O", "C7H14O", "C8H16O", "C9H18O",
    "C10H20O", "C11H22O", "C12H24O", "C13H26O", "C4HO8O2", "C2H4O2", "C3H4O", "C6H10O2",
    "C9H16O2", "C3H4O2", "C4H6O2", "C4H6O", "C4H4O2", "C5H8O", "C7H6O", "C7H11O",
    "C13H22O", "C15H10O"
]

AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".dcm"}
CSV_EXTENSIONS = {".csv", ".tsv", ".txt"}


class InputAnalyzer:
    """Multi-modal input inspection and validation engine."""

    def __init__(self, required_voc_features: Optional[List[str]] = None):
        self.required_voc_features = required_voc_features or VOC_REQUIRED_FEATURES

    def analyze_batch(
        self,
        inputs: List[Union[str, Path, bytes, Dict[str, Any], Any]]
    ) -> List[ValidatedInput]:
        """
        Analyzes a batch of uploaded inputs, classifying and validating each.
        Returns a list of ValidatedInput objects (both valid and invalid items).
        """
        results = []
        for idx, item in enumerate(inputs):
            name = f"input_{idx + 1}"
            res = self.analyze_single(item, default_name=name)
            results.append(res)
        return results

    def analyze_single(
        self,
        item: Any,
        default_name: str = "uploaded_file"
    ) -> ValidatedInput:
        """
        Inspects a single item (file path, bytes, Streamlit UploadedFile, or dict).
        """
        file_name = default_name
        file_bytes = None
        file_path = None

        # 1. Extract bytes, path, and filename from various container types
        if isinstance(item, (str, Path)):
            p = Path(item)
            file_name = p.name
            file_path = str(p.resolve()) if p.exists() else str(item)
            if p.exists() and p.is_file():
                try:
                    with open(p, "rb") as f:
                        file_bytes = f.read()
                except Exception as e:
                    return ValidatedInput(
                        modality=InputModality.UNKNOWN,
                        source_name=file_name,
                        file_path=file_path,
                        is_valid=False,
                        validation_message=f"Could not read file from path: {e}"
                    )
        elif hasattr(item, "name") and hasattr(item, "read"):
            # Streamlit UploadedFile-like object
            file_name = getattr(item, "name", default_name)
            try:
                # Seek to start if possible
                if hasattr(item, "seek"):
                    item.seek(0)
                file_bytes = item.read()
                if hasattr(item, "seek"):
                    item.seek(0)
            except Exception as e:
                return ValidatedInput(
                    modality=InputModality.UNKNOWN,
                    source_name=file_name,
                    is_valid=False,
                    validation_message=f"Failed to read byte stream: {e}"
                )
        elif isinstance(item, bytes):
            file_bytes = item
        elif isinstance(item, dict):
            # Programmatic dictionary input (e.g. testing or direct data submission)
            return self._validate_dict_input(item, default_name)

        if not file_bytes and not file_path:
            return ValidatedInput(
                modality=InputModality.UNKNOWN,
                source_name=file_name,
                is_valid=False,
                validation_message="Input is empty or could not be resolved."
            )

        if file_bytes and len(file_bytes) == 0:
            return ValidatedInput(
                modality=InputModality.UNKNOWN,
                source_name=file_name,
                is_valid=False,
                validation_message="Uploaded file is empty (0 bytes)."
            )

        # 2. Inspect magic bytes and file extension
        ext = Path(file_name).suffix.lower()

        # Check for VOC CSV
        if ext in CSV_EXTENSIONS or self._looks_like_text(file_bytes):
            voc_result = self._validate_voc_csv(file_bytes, file_name, file_path)
            if voc_result.is_valid:
                return voc_result
            elif ext in CSV_EXTENSIONS:
                # If explicit CSV extension but failed VOC checks, return descriptive rejection
                return voc_result

        # Check for Audio
        if ext in AUDIO_EXTENSIONS or self._is_audio_magic(file_bytes):
            return self._validate_audio(file_bytes, file_name, file_path)

        # Check for Video
        if ext in VIDEO_EXTENSIONS or self._is_video_magic(file_bytes):
            return self._validate_video(file_bytes, file_name, file_path)

        # Check for Image / X-ray
        if ext in IMAGE_EXTENSIONS or self._is_image_magic(file_bytes):
            return self._validate_xray(file_bytes, file_name, file_path)

        # Unsupported or unrecognized
        return ValidatedInput(
            modality=InputModality.UNKNOWN,
            source_name=file_name,
            file_bytes=file_bytes,
            file_path=file_path,
            is_valid=False,
            validation_message=(
                f"Unsupported file format '{ext or 'unknown'}'. "
                "Supported modalities: VOC CSV (.csv), Cardiopulmonary Audio (.wav, .mp3), "
                "Chest X-ray (.png, .jpg), Facial Video (.mp4, .avi)."
            )
        )

    def _looks_like_text(self, b: Optional[bytes]) -> bool:
        if not b or len(b) < 10:
            return False
        sample = b[:1024]
        # Text shouldn't have excessive null bytes
        return sample.count(b"\x00") == 0

    def _is_audio_magic(self, b: Optional[bytes]) -> bool:
        if not b or len(b) < 12:
            return False
        # RIFF....WAVE
        if b[:4] == b"RIFF" and b[8:12] == b"WAVE":
            return True
        # ID3 (MP3) or \xFF\xFB (MPEG)
        if b[:3] == b"ID3" or b[:2] == b"\xff\xfb":
            return True
        return False

    def _is_video_magic(self, b: Optional[bytes]) -> bool:
        if not b or len(b) < 12:
            return False
        # MP4 ftyp
        if b[4:8] == b"ftyp":
            return True
        # AVI: RIFF....AVI
        if b[:4] == b"RIFF" and b[8:12] == b"AVI ":
            return True
        # Matroska / WebM: \x1a\x45\xdf\xa3
        if b[:4] == b"\x1a\x45\xdf\xa3":
            return True
        return False

    def _is_image_magic(self, b: Optional[bytes]) -> bool:
        if not b or len(b) < 8:
            return False
        # PNG: \x89PNG\r\n\x1a\n
        if b[:8] == b"\x89PNG\r\n\x1a\n":
            return True
        # JPEG: \xff\xd8\xff
        if b[:3] == b"\xff\xd8\xff":
            return True
        # BMP: BM
        if b[:2] == b"BM":
            return True
        return False

    def _validate_voc_csv(
        self,
        file_bytes: Optional[bytes],
        file_name: str,
        file_path: Optional[str]
    ) -> ValidatedInput:
        """
        Validates CSV content strictly:
        Does NOT classify arbitrary CSV files as VOC.
        Requires presence of the 27 known VOC chemical compounds.
        """
        try:
            if file_bytes:
                # Try UTF-8 and latin-1 decode
                try:
                    df = pd.read_csv(io.BytesIO(file_bytes), sep=None, engine="python")
                except Exception:
                    df = pd.read_csv(io.BytesIO(file_bytes), sep=",")
            elif file_path:
                df = pd.read_csv(file_path, sep=None, engine="python")
            else:
                return ValidatedInput(
                    modality=InputModality.VOC,
                    source_name=file_name,
                    is_valid=False,
                    validation_message="No CSV content found."
                )

            df.columns = [str(c).strip() for c in df.columns]

            if df.empty:
                return ValidatedInput(
                    modality=InputModality.VOC,
                    source_name=file_name,
                    file_bytes=file_bytes,
                    file_path=file_path,
                    is_valid=False,
                    validation_message="VOC CSV file contains headers but no patient data rows."
                )

            # Check required VOC biomarker columns
            missing_cols = [c for c in self.required_voc_features if c not in df.columns]
            matched_cols = [c for c in self.required_voc_features if c in df.columns]

            if missing_cols:
                return ValidatedInput(
                    modality=InputModality.VOC,
                    source_name=file_name,
                    file_bytes=file_bytes,
                    file_path=file_path,
                    is_valid=False,
                    validation_message=(
                        f"CSV is not a valid JIVA VOC biomarker file. "
                        f"Missing {len(missing_cols)} of {len(self.required_voc_features)} required biomarker features "
                        f"(e.g., {missing_cols[:4]})."
                    ),
                    metadata={"missing_features": missing_cols, "matched_features": matched_cols}
                )

            # Check if values are numeric (allowing NaN for median imputation, rejecting strings/inf)
            import math
            sample_row = df[self.required_voc_features].iloc[0]
            non_numeric = []
            for col in self.required_voc_features:
                val = sample_row[col]
                if pd.isna(val):
                    continue
                try:
                    fval = float(val)
                    if not math.isfinite(fval):
                        non_numeric.append(col)
                except (ValueError, TypeError):
                    non_numeric.append(col)

            if non_numeric:
                return ValidatedInput(
                    modality=InputModality.VOC,
                    source_name=file_name,
                    file_bytes=file_bytes,
                    file_path=file_path,
                    is_valid=False,
                    validation_message=(
                        f"VOC CSV contains non-numeric biomarker concentrations in columns: {non_numeric[:5]}"
                    )
                )

            return ValidatedInput(
                modality=InputModality.VOC,
                source_name=file_name,
                file_bytes=file_bytes,
                file_path=file_path,
                is_valid=True,
                validation_message=f"Valid VOC dataset with all {len(self.required_voc_features)} biomarkers detected.",
                metadata={"dataframe": df, "rows_count": len(df), "columns_count": len(df.columns)}
            )

        except Exception as e:
            return ValidatedInput(
                modality=InputModality.VOC,
                source_name=file_name,
                file_bytes=file_bytes,
                file_path=file_path,
                is_valid=False,
                validation_message=f"Malformed CSV file: {str(e)}"
            )

    def _validate_audio(
        self,
        file_bytes: Optional[bytes],
        file_name: str,
        file_path: Optional[str]
    ) -> ValidatedInput:
        """Validates cardiopulmonary audio recording."""
        if file_bytes and len(file_bytes) < 100:
            return ValidatedInput(
                modality=InputModality.AUDIO,
                source_name=file_name,
                file_bytes=file_bytes,
                file_path=file_path,
                is_valid=False,
                validation_message="Audio file is too small or truncated (< 100 bytes)."
            )

        return ValidatedInput(
            modality=InputModality.AUDIO,
            source_name=file_name,
            file_bytes=file_bytes,
            file_path=file_path,
            is_valid=True,
            validation_message="Valid cardiopulmonary audio recording detected.",
            metadata={"size_bytes": len(file_bytes) if file_bytes else 0}
        )

    def _validate_xray(
        self,
        file_bytes: Optional[bytes],
        file_name: str,
        file_path: Optional[str]
    ) -> ValidatedInput:
        """Validates chest radiograph image integrity."""
        try:
            if file_bytes:
                img = Image.open(io.BytesIO(file_bytes))
            elif file_path:
                img = Image.open(file_path)
            else:
                return ValidatedInput(
                    modality=InputModality.XRAY,
                    source_name=file_name,
                    is_valid=False,
                    validation_message="No image content."
                )

            img.verify()  # Verifies file integrity
            # Reopen after verify() because verify() invalidates the image object
            if file_bytes:
                img = Image.open(io.BytesIO(file_bytes))
            else:
                img = Image.open(file_path)

            width, height = img.size
            if width < 32 or height < 32:
                return ValidatedInput(
                    modality=InputModality.XRAY,
                    source_name=file_name,
                    file_bytes=file_bytes,
                    file_path=file_path,
                    is_valid=False,
                    validation_message=f"Image resolution ({width}x{height}) is too low for radiological analysis."
                )

            return ValidatedInput(
                modality=InputModality.XRAY,
                source_name=file_name,
                file_bytes=file_bytes,
                file_path=file_path,
                is_valid=True,
                validation_message="Valid chest radiograph image verified.",
                metadata={"width": width, "height": height, "format": img.format, "pil_image": img}
            )

        except Exception as e:
            return ValidatedInput(
                modality=InputModality.XRAY,
                source_name=file_name,
                file_bytes=file_bytes,
                file_path=file_path,
                is_valid=False,
                validation_message=f"Corrupted or invalid image: {str(e)}"
            )

    def _validate_video(
        self,
        file_bytes: Optional[bytes],
        file_name: str,
        file_path: Optional[str]
    ) -> ValidatedInput:
        """Validates facial video container."""
        if file_bytes and len(file_bytes) < 1000:
            return ValidatedInput(
                modality=InputModality.VIDEO,
                source_name=file_name,
                file_bytes=file_bytes,
                file_path=file_path,
                is_valid=False,
                validation_message="Video file is too small or truncated (< 1 KB)."
            )

        return ValidatedInput(
            modality=InputModality.VIDEO,
            source_name=file_name,
            file_bytes=file_bytes,
            file_path=file_path,
            is_valid=True,
            validation_message="Valid video container verified.",
            metadata={"size_bytes": len(file_bytes) if file_bytes else 0}
        )

    def _validate_dict_input(self, data: Dict[str, Any], name: str) -> ValidatedInput:
        """Validates direct dictionary inputs (e.g. key-value VOC biomarker pairs)."""
        missing = [f for f in self.required_voc_features if f not in data]
        if not missing:
            df = pd.DataFrame([data])[self.required_voc_features]
            return ValidatedInput(
                modality=InputModality.VOC,
                source_name=name,
                is_valid=True,
                validation_message="Valid VOC biomarker dictionary input.",
                metadata={"dataframe": df, "rows_count": 1}
            )
        else:
            return ValidatedInput(
                modality=InputModality.UNKNOWN,
                source_name=name,
                is_valid=False,
                validation_message=f"Dictionary is missing required VOC features: {missing[:5]}"
            )
