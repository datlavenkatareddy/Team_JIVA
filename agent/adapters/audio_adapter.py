"""
Cardiopulmonary Audio Analysis Adapter.
Executes acoustic signal processing heuristics (RMS energy and spectral estimation)
for respiratory sound assessment.
"""

import time
from pathlib import Path
from typing import Dict, Any, Optional

from agent.schemas import ValidatedInput, ModuleOutput, ModuleStatus, InputModality
from agent.adapters.base_adapter import BaseModuleAdapter
from pages.audio_analysis import load_stetholm_model, run_audio_analysis


class AudioAdapter(BaseModuleAdapter):
    """Adapter for Respiratory & Cardiopulmonary Auscultation Audio Analysis via AST / ICBHI Neural Inference."""

    @property
    def name(self) -> str:
        return "audio"

    @property
    def supported_modality(self) -> InputModality:
        return InputModality.AUDIO

    def is_available(self) -> bool:
        """Respiratory audio engine uses local AST + ICBHI neural inference when cached, with DSP fallback."""
        return True

    def execute(self, validated_input: ValidatedInput, context: Optional[Dict[str, Any]] = None) -> ModuleOutput:
        start_time = time.time()

        try:
            # 1. Retrieve audio bytes
            audio_bytes = None
            if validated_input.file_bytes:
                audio_bytes = validated_input.file_bytes
            elif validated_input.file_path and Path(validated_input.file_path).exists():
                with open(validated_input.file_path, "rb") as f:
                    audio_bytes = f.read()

            if not audio_bytes or len(audio_bytes) == 0:
                return ModuleOutput(
                    module=self.name,
                    status=ModuleStatus.FAILED,
                    error="Audio input is empty or inaccessible.",
                    execution_time_sec=time.time() - start_time
                )

            # 2. Load local cached AST + ICBHI models (no internet/token needed once cached)
            model_dict = load_stetholm_model()

            prompt_text = "Analyze this respiratory audio recording for breathing, lung sounds (wheeze/crackle), or cough patterns."

            # 3. Execute analysis
            findings = run_audio_analysis(
                model_dict=model_dict,
                audio_bytes=audio_bytes,
                filename=validated_input.source_name,
                prompt_text=prompt_text
            )

            diag = findings.get("diagnostic_classification", {})
            acoustic = findings.get("acoustic_features", {})
            is_real_ai = bool(findings.get("is_validated_clinical_model", False))
            model_id = str(findings.get("model_id", "none"))
            inference_source = str(findings.get("inference_source", "fallback_heuristic"))

            sound_type = diag.get("sound_type", "Unknown")
            anomaly = diag.get("anomaly_status", "Not evaluated")
            confidence = float(diag.get("confidence_score", 0.0))
            severity = diag.get("severity_level", "Unknown")
            source_filename = Path(validated_input.source_name).name

            summary = (
                f"Respiratory audio ({model_id}, {inference_source}; "
                f"RMS={acoustic.get('relative_rms_amplitude', 0.0):.1f}, Peak={acoustic.get('estimated_frequency_hz', 0.0):.1f} Hz): "
                f"{sound_type} ({confidence * 100:.1f}% {'probability' if is_real_ai else 'heuristic score'})."
            )

            data = {
                "sound_type": sound_type,
                "audio_category": findings.get("audio_category", "Respiratory Audio"),
                "anomaly_status": anomaly,
                "confidence_score": confidence,
                "confidence_pct": round(confidence * 100, 2),
                "icbhi_probabilities": findings.get("icbhi_probabilities", {}),
                "audioset_respiratory_scores": findings.get("audioset_respiratory_scores", {}),
                "score_type": "Model Probability" if is_real_ai else "Experimental Acoustic Heuristic Metric (Non-Probabilistic)",
                "is_clinical_confidence": is_real_ai,
                "is_validated_clinical_model": is_real_ai,
                "model_id": model_id,
                "inference_source": inference_source,
                "limitations": findings.get("limitations", ""),
                "severity_level": severity,
                "acoustic_features": acoustic,
                "clinical_impression": findings.get("clinical_impression", ""),
                "recommended_action": findings.get("recommended_action", ""),
                "audio_file": source_filename,
                "analysis_method": inference_source,
            }

            metadata = {
                "source_file": source_filename,
                "duration_seconds": acoustic.get("estimated_duration_sec", 0.0),
                "modality": "Respiratory Audio",
                "model_id": model_id,
                "inference_source": inference_source,
                "analysis_method": findings.get("analysis_mode", inference_source),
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
                error=f"Audio analysis failed: {str(e)}",
                execution_time_sec=time.time() - start_time
            )
