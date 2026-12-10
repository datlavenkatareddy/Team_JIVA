"""
Chest X-ray Analysis Adapter.
Executes radiological radiograph inspection and feature classification.
"""

import io
import time
from pathlib import Path
from PIL import Image
from typing import Dict, Any, Optional

from agent.schemas import ValidatedInput, ModuleOutput, ModuleStatus, InputModality
from agent.adapters.base_adapter import BaseModuleAdapter
from pages.xray_analysis import load_xray_vision_model, run_xray_analysis


class XrayAdapter(BaseModuleAdapter):
    """Adapter for Chest Radiograph (X-ray) Neural Inference & Inspection."""

    @property
    def name(self) -> str:
        return "xray"

    @property
    def supported_modality(self) -> InputModality:
        return InputModality.XRAY

    def is_available(self) -> bool:
        """X-ray engine supports local ConvNeXt-V2 inference when cached, with explicit heuristic fallback."""
        return True

    def execute(self, validated_input: ValidatedInput, context: Optional[Dict[str, Any]] = None) -> ModuleOutput:
        start_time = time.time()

        try:
            # 1. Retrieve PIL Image
            pil_img = None
            if "pil_image" in validated_input.metadata and isinstance(validated_input.metadata["pil_image"], Image.Image):
                pil_img = validated_input.metadata["pil_image"]
            elif validated_input.file_bytes:
                pil_img = Image.open(io.BytesIO(validated_input.file_bytes))
            elif validated_input.file_path and Path(validated_input.file_path).exists():
                pil_img = Image.open(validated_input.file_path)

            if pil_img is None:
                return ModuleOutput(
                    module=self.name,
                    status=ModuleStatus.FAILED,
                    error="X-ray image could not be loaded or is corrupt.",
                    execution_time_sec=time.time() - start_time
                )

            # 2. Load local ConvNeXt-V2 radiograph model (uses cache without internet/token once fetched)
            model_dict = load_xray_vision_model()
            allow_medgemma = bool((context or {}).get("allow_external_medgemma", False))

            prompt_text = "Analyze this chest radiograph for lung abnormalities, infiltrates, or pneumonia patterns."

            # 3. Execute analysis
            findings = run_xray_analysis(
                model_dict=model_dict,
                pil_image=pil_img,
                filename=validated_input.source_name,
                prompt_text=prompt_text,
                allow_external_medgemma=allow_medgemma,
            )

            cls_info = findings.get("classification", {})
            metrics = findings.get("radiological_metrics", {})
            primary_finding = findings.get("primary_diagnostic_finding", "Unremarkable")
            risk_level = cls_info.get("risk_assessment", "Unspecified")
            confidence = float(cls_info.get("confidence_score", 0.0))
            is_real_ai = bool(findings.get("is_validated_clinical_model", False))
            model_id = str(findings.get("model_id", "unknown"))
            inference_source = str(findings.get("inference_source", "fallback_heuristic"))

            summary = (
                f"X-ray evaluation ({model_id}, {inference_source}): {primary_finding}. "
                f"Risk category: {risk_level} ({confidence * 100:.1f}% {'probability' if is_real_ai else 'heuristic score'})."
            )

            data = {
                "primary_finding": primary_finding,
                "risk_assessment": risk_level,
                "predicted_class": findings.get("predicted_class"),
                "class_probabilities": findings.get("class_probabilities", {}),
                "confidence_score": confidence,
                "confidence_pct": round(confidence * 100, 2),
                "is_clinical_confidence": is_real_ai,
                "is_validated_clinical_model": is_real_ai,
                "model_id": model_id,
                "inference_source": inference_source,
                "analysis_mode": findings.get("analysis_mode", ""),
                "limitations": findings.get("limitations", ""),
                "detailed_observations": findings.get("detailed_observations", []),
                "clinical_impression": findings.get("clinical_impression", ""),
                "recommended_followup": findings.get("recommended_followup", ""),
                "radiological_metrics": metrics,
                "resolution": findings.get("resolution", f"{pil_img.width} x {pil_img.height} px")
            }

            metadata = {
                "source_file": Path(validated_input.source_name).name,
                "width": pil_img.width,
                "height": pil_img.height,
                "mode": pil_img.mode,
                "modality": "Chest X-ray",
                "model_id": model_id,
                "inference_source": inference_source,
                "is_validated_clinical_model": is_real_ai,
            }

            return ModuleOutput(
                module=self.name,
                status=ModuleStatus.SUCCESS,
                data=data,
                summary=summary,
                metadata=metadata,
                execution_time_sec=time.time() - start_time
            )

        except Exception as e:
            return ModuleOutput(
                module=self.name,
                status=ModuleStatus.FAILED,
                error=f"X-ray analysis failed: {str(e)}",
                execution_time_sec=time.time() - start_time
            )
