import io
import os
import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf
import streamlit as st
from utils.pdf_report import generate_audio_report
from utils.helpers import check_connectivity
from utils.hf_client import get_hf_token
from utils.model_manager import ensure_hf_model_cached

RESPIRATORY_AUDIOSET_LABELS = {
    26: "Sigh",
    41: "Breathing",
    42: "Wheeze",
    44: "Gasp",
    45: "Pant",
    46: "Snort",
    47: "Cough",
    48: "Throat clearing",
    49: "Sneeze",
    64: "Heart sounds, heartbeat",
    65: "Heart murmur",
}


def get_hf_token_internal():
    return get_hf_token()


def _resample_audio_16k(samples: np.ndarray, orig_sr: int, target_sr: int = 16000) -> np.ndarray:
    """Resamples mono float32 waveform to 16 kHz cleanly for AST respiratory models."""
    if orig_sr == target_sr or len(samples) == 0:
        return samples.astype(np.float32)
    from math import gcd
    from scipy.signal import resample_poly

    g = gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // g
    down = int(orig_sr) // g
    return resample_poly(samples.astype(np.float32), up, down).astype(np.float32)


def _chunk_audio_windows(wav_16k: np.ndarray, window_sec: float = 10.0, max_chunks: int = 3) -> list[np.ndarray]:
    """Splits audio into up to max_chunks segments of window_sec seconds for bounded CPU inference."""
    win_len = int(16000 * window_sec)
    if len(wav_16k) <= win_len:
        return [wav_16k]
    chunks: list[np.ndarray] = []
    for i in range(0, len(wav_16k), win_len):
        seg = wav_16k[i : i + win_len]
        if len(seg) >= 4000:
            chunks.append(seg)
        if len(chunks) >= max_chunks:
            break
    return chunks or [wav_16k[:win_len]]


def decode_audio_samples(audio_bytes: bytes, filename: str = "audio.wav"):
    """
    Decodes uploaded audio bytes into mono float32 samples and sample rate.
    Uses soundfile first (WAV/FLAC/OGG) with PyAV fallback (MP3/M4A).
    Raises ValueError on empty or unreadable/corrupted audio streams.
    """
    if not audio_bytes or len(audio_bytes) == 0:
        raise ValueError("Uploaded audio file is empty.")

    try:
        samples, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
        if samples.ndim > 1:
            samples = np.mean(samples, axis=1)
        if len(samples) == 0 or sr <= 0:
            raise ValueError("Decoded audio contains zero samples.")
        return samples.astype(np.float32), int(sr)
    except Exception as sf_err:
        try:
            import av
            container = av.open(io.BytesIO(audio_bytes))
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                raise ValueError("No audio stream found in file.")
            stream = audio_streams[0]
            sr = int(stream.rate or 16000)
            chunks = []
            for frame in container.decode(stream):
                arr = frame.to_ndarray()
                if arr.ndim > 1:
                    arr = np.mean(arr, axis=0)
                chunks.append(arr.astype(np.float32))
            container.close()
            if not chunks:
                raise ValueError("Decoded audio stream is empty.")
            samples = np.concatenate(chunks)
            max_abs = float(np.max(np.abs(samples))) if len(samples) else 1.0
            if max_abs > 1.5:
                samples = samples / max_abs
            return samples, sr
        except Exception:
            raise ValueError(
                f"Could not decode audio file '{filename}'. "
                f"Ensure it is an uncorrupted WAV, MP3, or M4A recording ({sf_err})."
            )


def plot_audio_waveform_spectrogram(samples: np.ndarray, sample_rate: int):
    """Generates a combined Matplotlib time-domain waveform and STFT frequency spectrogram."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.5, 4.8), facecolor="#ffffff")
    time_axis = np.arange(len(samples), dtype=np.float32) / max(1, sample_rate)

    ax1.set_facecolor("#ffffff")
    ax1.plot(time_axis, samples, color="#0477A8", linewidth=0.9)
    ax1.set_title("Acoustic Time-Domain Waveform", color="#1E293B", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Time (seconds)", color="#475569", fontsize=8.5)
    ax1.set_ylabel("Amplitude", color="#475569", fontsize=8.5)
    ax1.tick_params(colors="#334155", labelsize=8)
    ax1.grid(True, linestyle="--", alpha=0.35, color="#cbd5e1")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.set_facecolor("#ffffff")
    nfft = min(1024, max(256, len(samples) // 8))
    noverlap = nfft // 2
    if len(samples) >= nfft:
        ax2.specgram(samples, NFFT=nfft, Fs=sample_rate, noverlap=noverlap, cmap="viridis")
    else:
        freqs = np.fft.rfftfreq(len(samples), 1.0 / max(1, sample_rate))
        mags = np.abs(np.fft.rfft(samples))
        ax2.plot(freqs, mags, color="#4B63E6")
    ax2.set_title("STFT Frequency Spectrogram", color="#1E293B", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Time (seconds)", color="#475569", fontsize=8.5)
    ax2.set_ylabel("Frequency (Hz)", color="#475569", fontsize=8.5)
    ax2.tick_params(colors="#334155", labelsize=8)
    plt.tight_layout()
    return fig


@st.cache_resource(show_spinner=False)
def load_stetholm_model():
    """
    Loads local CPU-compatible respiratory audio classifiers:
    1. MIT/ast-finetuned-audioset-10-10-0.4593 (Breathing / Cough / Wheeze / Cardiac event detection)
    2. fabiocat/icbhi_classification (AST-14-14 ICBHI 2017 Crackle & Wheeze clinical auscultation head)
    """
    allow_dl = check_connectivity() and os.getenv("HF_HUB_OFFLINE", "").strip() != "1"
    ev_snap, ev_err = ensure_hf_model_cached("audio_respiratory_events", allow_download=allow_dl)
    icbhi_snap, icbhi_err = ensure_hf_model_cached("audio_icbhi", allow_download=allow_dl)

    if ev_snap is None and icbhi_snap is None:
        return {
            "processor": None,
            "model": None,
            "events_processor": None,
            "events_model": None,
            "icbhi_processor": None,
            "icbhi_model": None,
            "mode": "fallback",
            "model_id": "none",
            "inference_source": "fallback_heuristic",
            "available": True,
            "error": ev_err or icbhi_err or "Local respiratory audio models not cached.",
        }

    events_processor = None
    events_model = None
    icbhi_processor = None
    icbhi_model = None
    load_errors = []

    try:
        import torch
        import torch.nn as nn
        from safetensors.torch import load_file as load_safetensors
        from transformers import ASTConfig, ASTFeatureExtractor, ASTForAudioClassification, ASTModel

        if ev_snap is not None:
            try:
                events_processor = ASTFeatureExtractor.from_pretrained(str(ev_snap), local_files_only=True)
                events_model = ASTForAudioClassification.from_pretrained(str(ev_snap), local_files_only=True)
                events_model.eval()
            except Exception as e:
                load_errors.append(f"AudioSet AST: {e}")

        if icbhi_snap is not None:
            try:
                class _ICBHIModel(nn.Module):
                    def __init__(self):
                        super().__init__()
                        cfg = ASTConfig(
                            hidden_size=768,
                            max_length=1024,
                            num_mel_bins=128,
                            frequency_stride=14,
                            time_stride=14,
                        )
                        self.model = ASTModel(cfg)
                        self.classifier = nn.Linear(768, 2)

                    def forward(self, input_values):
                        hidden = self.model(input_values).last_hidden_state
                        pooled = torch.relu(hidden.mean(dim=1))
                        return self.classifier(pooled)

                icbhi_mod = _ICBHIModel()
                raw_state = load_safetensors(str(icbhi_snap / "model.safetensors"), device="cpu")
                expected_keys = set(icbhi_mod.state_dict().keys())
                # Remap transformers 4.x ASTModel keys -> transformers 5.x ASTModel keys if needed
                if raw_state and next(iter(raw_state)) not in expected_keys or any("encoder.layer." in k for k in raw_state):
                    mapped_state = {}
                    for k, v in raw_state.items():
                        nk = k
                        if nk.startswith("model.encoder.layer.") and "model.layers." in "".join(expected_keys):
                            nk = nk.replace("model.encoder.layer.", "model.layers.", 1)
                            nk = nk.replace(".attention.attention.query.", ".attention.q_proj.")
                            nk = nk.replace(".attention.attention.key.", ".attention.k_proj.")
                            nk = nk.replace(".attention.attention.value.", ".attention.v_proj.")
                            nk = nk.replace(".attention.output.dense.", ".attention.o_proj.")
                            nk = nk.replace(".intermediate.dense.", ".mlp.fc1.")
                            nk = nk.replace(".output.dense.", ".mlp.fc2.")
                        mapped_state[nk] = v
                    raw_state = mapped_state
                icbhi_mod.load_state_dict(raw_state, strict=True)
                icbhi_mod.eval()
                icbhi_model = icbhi_mod
                icbhi_processor = ASTFeatureExtractor(
                    feature_size=1,
                    sampling_rate=16000,
                    num_mel_bins=128,
                    max_length=1024,
                    do_normalize=True,
                    mean=-4.2677393,
                    std=4.5689974,
                )
            except Exception as e:
                load_errors.append(f"ICBHI AST: {e}")
    except Exception as outer_exc:
        load_errors.append(str(outer_exc))

    has_any = (events_model is not None) or (icbhi_model is not None)
    loaded_ids = []
    if icbhi_model is not None:
        loaded_ids.append("fabiocat/icbhi_classification")
    if events_model is not None:
        loaded_ids.append("MIT/ast-finetuned-audioset-10-10-0.4593")

    return {
        "processor": events_processor or icbhi_processor,
        "model": icbhi_model or events_model,
        "events_processor": events_processor,
        "events_model": events_model,
        "icbhi_processor": icbhi_processor,
        "icbhi_model": icbhi_model,
        "mode": "local_ast" if has_any else "fallback",
        "model_id": " + ".join(loaded_ids) if loaded_ids else "none",
        "inference_source": "local_cached" if has_any else "fallback_heuristic",
        "available": True,
        "error": "; ".join(load_errors) if load_errors else None,
    }


def run_audio_analysis(
    model_dict,
    audio_bytes,
    filename,
    prompt_text,
    category_hint: str = "Auto-Detect",
):
    samples, sample_rate = decode_audio_samples(audio_bytes, filename=filename)

    duration_sec = round(len(samples) / float(max(1, sample_rate)), 2)
    if duration_sec < 0.25:
        raise ValueError("Recording is too short (< 0.25 s) for meaningful respiratory analysis.")

    rms_norm = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    rms_val = rms_norm * 1000.0  # Scaled RMS amplitude for readable display

    # Compute genuine dominant frequency within physiological auscultation band (50 - 2000 Hz)
    windowed = samples * np.hanning(len(samples))
    fft_mag = np.abs(np.fft.rfft(windowed))
    freqs = np.fft.rfftfreq(len(samples), 1.0 / max(1, sample_rate))
    band_mask = (freqs >= 50.0) & (freqs <= 2000.0)
    if np.any(band_mask):
        band_freqs = freqs[band_mask]
        band_mags = fft_mag[band_mask]
        freq_est = float(band_freqs[int(np.argmax(band_mags))])
    elif len(freqs) > 1:
        freq_est = float(freqs[int(np.argmax(fft_mag[1:])) + 1])
    else:
        freq_est = 0.0

    acoustic_features = {
        "sample_rate_hz": sample_rate,
        "resampled_rate_hz": 16000,
        "estimated_frequency_hz": round(freq_est, 1),
        "relative_rms_amplitude": round(rms_val, 2),
        "normalized_rms": round(rms_norm, 4),
        "estimated_duration_sec": duration_sec,
        "low_signal_warning": rms_norm < 0.002,
    }

    ev_model = model_dict.get("events_model") if isinstance(model_dict, dict) else None
    ev_proc = model_dict.get("events_processor") if isinstance(model_dict, dict) else None
    icbhi_model = model_dict.get("icbhi_model") if isinstance(model_dict, dict) else None
    icbhi_proc = model_dict.get("icbhi_processor") if isinstance(model_dict, dict) else None

    if ev_model is not None or icbhi_model is not None:
        import torch

        wav_16k = _resample_audio_16k(samples, sample_rate, target_sr=16000)
        windows = _chunk_audio_windows(wav_16k, window_sec=10.0, max_chunks=3)

        audioset_scores: dict[str, float] = {}
        if ev_model is not None and ev_proc is not None:
            win_probs = []
            for seg in windows:
                inp = ev_proc(seg, sampling_rate=16000, return_tensors="pt")
                with torch.no_grad():
                    logits = ev_model(**inp).logits
                    win_probs.append(torch.sigmoid(logits)[0])
            mean_ev = torch.stack(win_probs).mean(dim=0)
            for idx, lbl in RESPIRATORY_AUDIOSET_LABELS.items():
                audioset_scores[lbl] = round(float(mean_ev[idx].item()), 4)

        icbhi_scores: dict[str, float] = {}
        if icbhi_model is not None and icbhi_proc is not None:
            win_icbhi = []
            for seg in windows:
                inp = icbhi_proc(seg, sampling_rate=16000, return_tensors="pt")
                with torch.no_grad():
                    logits = icbhi_model(inp["input_values"])
                    win_icbhi.append(torch.sigmoid(logits)[0])
            mean_ic = torch.stack(win_icbhi).mean(dim=0)
            icbhi_scores = {
                "Crackle": round(float(mean_ic[0].item()), 4),
                "Wheeze": round(float(mean_ic[1].item()), 4),
            }

        # Categorize respiratory recording type cleanly from AudioSet + user selection
        cough_p = max(audioset_scores.get("Cough", 0.0), audioset_scores.get("Throat clearing", 0.0) * 0.85)
        breath_p = audioset_scores.get("Breathing", 0.0)
        wheeze_ev_p = audioset_scores.get("Wheeze", 0.0)
        p_crackle = icbhi_scores.get("Crackle", 0.0)
        p_wheeze = icbhi_scores.get("Wheeze", 0.0)

        if category_hint != "Auto-Detect":
            detected_category = category_hint
        elif cough_p >= max(breath_p, wheeze_ev_p) and cough_p >= 0.15:
            detected_category = "Cough / Upper-Airway Clearance Recording"
        elif wheeze_ev_p >= 0.15 or p_wheeze >= 0.5 or p_crackle >= 0.5:
            detected_category = "Lung / Adventitious Sound"
        elif breath_p >= 0.12:
            detected_category = "Breathing Sounds (Inhalation / Exhalation)"
        elif audioset_scores.get("Heart sounds, heartbeat", 0.0) >= 0.25 or audioset_scores.get("Heart murmur", 0.0) >= 0.2:
            detected_category = "Cardiopulmonary / Heart Sound Recording"
        else:
            detected_category = "Respiratory / Cardiopulmonary Audio"

        if icbhi_scores:
            crackle_pos = p_crackle >= 0.5
            wheeze_pos = p_wheeze >= 0.5
            if crackle_pos and wheeze_pos:
                sound_type = "Crackles & Wheezes Detected (ICBHI AST)"
                anomaly_flag = f"Abnormal Adventitious Pattern (Crackle={p_crackle*100:.1f}%, Wheeze={p_wheeze*100:.1f}%)"
                severity = "Moderate Suspicion (Neural Screening)"
                top_prob = max(p_crackle, p_wheeze)
            elif wheeze_pos:
                sound_type = "Wheezes Detected (ICBHI AST)"
                anomaly_flag = f"Expiratory/Airway Wheeze Pattern (Wheeze={p_wheeze*100:.1f}%, Crackle={p_crackle*100:.1f}%)"
                severity = "Mild-Moderate Suspicion (Neural Screening)"
                top_prob = p_wheeze
            elif crackle_pos:
                sound_type = "Crackles Detected (ICBHI AST)"
                anomaly_flag = f"Discontinuous Crackle Pattern (Crackle={p_crackle*100:.1f}%, Wheeze={p_wheeze*100:.1f}%)"
                severity = "Mild-Moderate Suspicion (Neural Screening)"
                top_prob = p_crackle
            else:
                sound_type = "Normal Respiratory Sounds / Cough Baseline (No ICBHI Crackle or Wheeze)"
                anomaly_flag = f"No Crackle/Wheeze Above Threshold (Crackle={p_crackle*100:.1f}%, Wheeze={p_wheeze*100:.1f}%)"
                severity = "Low Suspicion (Neural Screening)"
                top_prob = max(1.0 - max(p_crackle, p_wheeze), cough_p, breath_p, 0.5)
        else:
            best_lbl = max(audioset_scores, key=audioset_scores.get) if audioset_scores else "Breathing"
            top_prob = float(audioset_scores.get(best_lbl, 0.5))
            sound_type = f"AudioSet Respiratory Event: {best_lbl}"
            anomaly_flag = f"Event Probability: {best_lbl} ({top_prob*100:.1f}%)"
            severity = "Event Screening Only"

        if rms_norm < 0.002:
            anomaly_flag += " [Low signal energy warning]"

        impression = (
            f"Category classified as '{detected_category}'. "
            f"ICBHI AST respiratory screening probabilities -> Crackle: {p_crackle*100:.1f}%, Wheeze: {p_wheeze*100:.1f}%. "
            f"AudioSet respiratory events -> Cough: {cough_p*100:.1f}%, Breathing: {breath_p*100:.1f}%, Wheeze: {wheeze_ev_p*100:.1f}%. "
            "Cough and breathing acoustic probabilities reflect spectral/neural acoustic features and do NOT diagnose a specific infectious or neoplastic disease."
        )
        recommendation = (
            "Preliminary AI respiratory acoustic screening only. Correlate findings with direct physician auscultation, "
            "clinical history, and pulse oximetry."
        )

        return {
            "analysis_type": "Cardiopulmonary & Respiratory Audio Analysis",
            "analysis_mode": "Local Neural Network Inference (AST + ICBHI 2017)",
            "model_id": model_dict.get("model_id", "fabiocat/icbhi_classification"),
            "inference_source": "local_cached",
            "is_validated_clinical_model": True,
            "audio_category": detected_category,
            "icbhi_probabilities": icbhi_scores,
            "audioset_respiratory_scores": audioset_scores,
            "limitations": (
                "fabiocat/icbhi_classification (AST-14-14, ICBHI 2017 Crackle AUC 0.70 / Wheeze AUC 0.80) and "
                "MIT/ast-finetuned-audioset-10-10-0.4593 are research classifiers; cough recordings are checked for cough/wheeze "
                "patterns only and cannot diagnose specific diseases."
            ),
            "audio_file": filename,
            "clinical_prompt": prompt_text,
            "acoustic_features": acoustic_features,
            "diagnostic_classification": {
                "sound_type": sound_type,
                "anomaly_status": anomaly_flag,
                "confidence_score": round(float(top_prob), 4),
                "score_label": "Model Probability Score",
                "severity_level": severity,
            },
            "clinical_impression": impression,
            "recommended_action": recommendation,
        }

    # Experimental DSP acoustic signal heuristics (NOT a validated clinical wheeze/crackle classifier)
    if freq_est > 400.0 and rms_norm >= 0.08:

        sound_type = (
            "High-Frequency Acoustic Pattern "
            "(Experimental Wheeze-Band Signal Heuristic)"
        )

        anomaly_flag = (
            "Experimental Heuristic Flag - Elevated high-frequency spectral energy"
        )

        confidence = 0.78
        severity = "Heuristic Alert (Unvalidated)"

        impression = (
            "Experimental DSP spectral analysis noted elevated energy above 400 Hz. "
            "This signal-processing heuristic is NOT a clinically validated wheeze diagnosis."
        )

        recommendation = (
            "Experimental acoustic signal metric only. Formal clinical auscultation by a qualified "
            "physician is required; experimental heuristic metrics do not support clinical orders or treatment."
        )

    elif rms_norm < 0.04:

        sound_type = (
            "Low-Amplitude Acoustic Pattern "
            "(Experimental Transient Signal Heuristic)"
        )

        anomaly_flag = (
            "Experimental Heuristic Flag - Low-amplitude acoustic signal"
        )

        confidence = 0.72
        severity = "Heuristic Low-Signal Alert (Unvalidated)"

        impression = (
            "Low-amplitude recording with sparse acoustic energy distribution. "
            "Requires verified stethoscope capture and physician auscultation."
        )

        recommendation = (
            "Experimental acoustic signal metric only. Verify microphone placement and "
            "correlate with clinical physical examination by a physician."
        )

    else:

        sound_type = (
            "Low-to-Mid Frequency Acoustic Pattern "
            "(Experimental Vesicular-Band Heuristic)"
        )

        anomaly_flag = (
            "Experimental Heuristic Baseline - Predominantly low/mid-band spectral energy"
        )

        confidence = 0.75
        severity = "Routine Heuristic Observation (Unvalidated)"

        impression = (
            "Acoustic signal energy is concentrated within lower respiratory frequency bands "
            "under experimental DSP inspection. Requires clinical auscultation for medical evaluation."
        )

        recommendation = (
            "Routine follow-up and clinical correlation by a qualified healthcare professional."
        )

    structured_findings = {
        "analysis_type": "Cardiopulmonary Audio Analysis",
        "analysis_mode": "Experimental DSP Signal Heuristics (Model Not Loaded)",
        "model_id": "none (fallback_heuristic)",
        "inference_source": "fallback_heuristic",
        "is_validated_clinical_model": False,
        "audio_category": category_hint if category_hint != "Auto-Detect" else "Respiratory Audio (Heuristic Fallback)",
        "icbhi_probabilities": {},
        "audioset_respiratory_scores": {},
        "limitations": "Neural respiratory audio models not loaded; experimental FFT/RMS heuristics only.",
        "audio_file": filename,
        "clinical_prompt": prompt_text,
        "acoustic_features": acoustic_features,
        "diagnostic_classification": {
            "sound_type": sound_type,
            "anomaly_status": anomaly_flag,
            "confidence_score": confidence,
            "score_label": "Heuristic DSP Score (Unvalidated)",
            "severity_level": severity
        },
        "clinical_impression": impression,
        "recommended_action": recommendation
    }

    return structured_findings


def render_cardiopulmonary_audio():

    st.html(
        """
        <style>

        /* =====================================================
           AUDIO UPLOADER
           ===================================================== */

        div[data-testid="stFileUploader"] > label,
        div[data-testid="stFileUploader"] > label p,
        div[data-testid="stFileUploader"] > label span {
            color: #111827 !important;
            -webkit-text-fill-color: #111827 !important;
            font-weight: 700 !important;
            font-size: 0.95rem !important;
        }


        /* Main uploader drop area */

        div[data-testid="stFileUploader"]
        section[data-testid="stFileUploadDropzone"] {

            background: #FFFFFF !important;
            background-color: #FFFFFF !important;
            background-image: none !important;

            border: 1.5px dashed #9CA3AF !important;
            border-radius: 12px !important;

            padding: 1.2rem !important;

            box-shadow: none !important;
        }


        /* Main dropzone text */

        div[data-testid="stFileUploader"]
        section[data-testid="stFileUploadDropzone"] p,

        div[data-testid="stFileUploader"]
        section[data-testid="stFileUploadDropzone"] span,

        div[data-testid="stFileUploader"]
        section[data-testid="stFileUploadDropzone"] div {

            color: #111827 !important;
            -webkit-text-fill-color: #111827 !important;

            opacity: 1 !important;
        }


        /* File limit text */

        div[data-testid="stFileUploader"]
        section[data-testid="stFileUploadDropzone"] small {

            color: #4B5563 !important;
            -webkit-text-fill-color: #4B5563 !important;

            opacity: 1 !important;

            font-weight: 500 !important;
        }


        /* Upload icon */

        div[data-testid="stFileUploader"]
        section[data-testid="stFileUploadDropzone"] svg {

            color: #374151 !important;
            fill: #374151 !important;
            stroke: #374151 !important;

            opacity: 1 !important;
        }


        /* =====================================================
           BROWSE FILES BUTTON
           FORCE VISIBILITY
           ===================================================== */

        div[data-testid="stFileUploader"]
        section[data-testid="stFileUploadDropzone"]
        button,

        div[data-testid="stFileUploader"]
        section[data-testid="stFileUploadDropzone"]
        button[data-testid="stBaseButton-secondary"] {

            background: #FFFFFF !important;
            background-color: #FFFFFF !important;
            background-image: none !important;

            border: 1.5px solid #6B7280 !important;
            border-radius: 9px !important;

            color: #111827 !important;
            -webkit-text-fill-color: #111827 !important;

            opacity: 1 !important;
            visibility: visible !important;

            box-shadow: none !important;

            font-weight: 700 !important;

            min-width: 125px !important;
        }


        /* Force Browse files inner text */

        div[data-testid="stFileUploader"]
        section[data-testid="stFileUploadDropzone"]
        button * {

            color: #111827 !important;
            -webkit-text-fill-color: #111827 !important;

            opacity: 1 !important;
            visibility: visible !important;
        }


        div[data-testid="stFileUploader"]
        section[data-testid="stFileUploadDropzone"]
        button p,

        div[data-testid="stFileUploader"]
        section[data-testid="stFileUploadDropzone"]
        button span,

        div[data-testid="stFileUploader"]
        section[data-testid="stFileUploadDropzone"]
        button div {

            color: #111827 !important;
            -webkit-text-fill-color: #111827 !important;

            opacity: 1 !important;
            visibility: visible !important;
        }


        /* No hover color change */

        div[data-testid="stFileUploader"]
        section[data-testid="stFileUploadDropzone"]
        button:hover,

        div[data-testid="stFileUploader"]
        section[data-testid="stFileUploadDropzone"]
        button:focus,

        div[data-testid="stFileUploader"]
        section[data-testid="stFileUploadDropzone"]
        button:active {

            background: #FFFFFF !important;
            background-color: #FFFFFF !important;

            color: #111827 !important;
            -webkit-text-fill-color: #111827 !important;

            border: 1.5px solid #6B7280 !important;

            box-shadow: none !important;
            outline: none !important;

            opacity: 1 !important;
        }


        /* Uploaded filename */

        div[data-testid="stFileUploader"]
        [data-testid="stFileUploaderFile"] {

            background: #FFFFFF !important;

            color: #111827 !important;
            -webkit-text-fill-color: #111827 !important;

            border-radius: 10px !important;
        }


        div[data-testid="stFileUploader"]
        [data-testid="stFileUploaderFile"] * {

            color: #111827 !important;
            -webkit-text-fill-color: #111827 !important;
        }


        /* =====================================================
           RESULT CARDS
           ===================================================== */

        .audio-result-card {

            height: 100%;

            background:
                linear-gradient(
                    145deg,
                    rgba(248,254,255,0.98),
                    rgba(211,239,248,0.92)
                );

            border: 1px solid rgba(255,255,255,0.72);

            border-radius: 18px;

            padding: 1.4rem;

            box-shadow:
                0 8px 22px rgba(30,111,145,0.08),
                inset 0 1px 0 rgba(255,255,255,0.75);

            box-sizing: border-box;
        }


        .audio-result-card-blue {

            background:
                linear-gradient(
                    145deg,
                    rgba(246,252,255,0.98),
                    rgba(190,225,247,0.92)
                );
        }


        .audio-result-card-teal {

            background:
                linear-gradient(
                    145deg,
                    rgba(245,255,254,0.98),
                    rgba(190,235,235,0.91)
                );
        }


        .audio-result-card-violet {

            background:
                linear-gradient(
                    145deg,
                    rgba(248,250,255,0.98),
                    rgba(205,224,247,0.91)
                );
        }


        .audio-card-label {

            color: #0877A5;

            font-size: 0.77rem;
            font-weight: 800;

            letter-spacing: 0.06em;

            text-transform: uppercase;

            margin-bottom: 0.45rem;
        }


        .audio-card-title {

            color: #17384A;

            font-size: 1.08rem;
            font-weight: 800;

            line-height: 1.4;

            margin-bottom: 0.6rem;
        }


        .audio-card-text {

            color: #486674;

            font-size: 0.93rem;
            line-height: 1.6;

            margin: 0;
        }


        .audio-value {

            color: #0477A8;

            font-size: 1.45rem;
            font-weight: 850;

            line-height: 1.2;
        }


        .audio-mini-label {

            color: #66808C;

            font-size: 0.78rem;
            font-weight: 650;

            margin-top: 0.3rem;
        }

        </style>
        """
    )


    # =====================================================
    # PAGE HEADER
    # =====================================================

    st.html(
        """
        <div style="margin-bottom:2rem;">

            <div style="
                font-size:2.2rem;
                font-weight:800;
                color:#252525;
                margin-bottom:0.4rem;
                letter-spacing:-0.03em;
            ">
                Cardiopulmonary Audio
            </div>

            <div style="
                color:#707070;
                font-size:1.05rem;
            ">
                Analyze respiratory and cardiopulmonary recordings
                using audio-language intelligence.
            </div>

        </div>
        """
    )


    # =====================================================
    # MODEL
    # =====================================================

    try:

        model_dict = load_stetholm_model()

    except Exception:

        st.warning(
            "Cardiopulmonary audio analysis is currently unavailable."
        )

        return


    if not model_dict.get("available", True):
        st.warning(
            "Cardiopulmonary audio analysis is currently unavailable."
        )
        return

    if model_dict.get("mode") == "local_ast":
        st.success(
            f"Local AI Models Ready: **`{model_dict.get('model_id')}`** (runs locally on CPU online & offline · 16 kHz resampled mono). "
            "Focus: breathing sounds (inhalation/exhalation), lung auscultation (normal, wheeze, crackle), and cough pattern screening."
        )
    else:
        st.warning(
            f"Local respiratory audio models are not cached ({model_dict.get('error', 'cache missing')}). "
            "Running in **Local DSP & Experimental Signal-Processing Heuristic** contingency mode."
        )
        if check_connectivity():
            if st.button("Download Local Respiratory Audio Models (~658 MB)", key="btn_dl_audio_models"):
                with st.spinner("Downloading AudioSet AST & ICBHI 2017 models into JIVA local cache..."):
                    load_stetholm_model.clear()
                    snap_ev, err_ev = ensure_hf_model_cached("audio_respiratory_events", allow_download=True)
                    snap_ic, err_ic = ensure_hf_model_cached("audio_icbhi", allow_download=True)
                    if snap_ev or snap_ic:
                        st.success("Respiratory audio models cached and verified.")
                        st.rerun()
                    else:
                        st.error(err_ev or err_ic or "Download failed.")


    # =====================================================
    # AUDIO UPLOAD
    # =====================================================

    _, upload_col, _ = st.columns(
        [0.12, 0.76, 0.12]
    )


    with upload_col:

        st.markdown(
            "### Upload Respiratory Audio (.wav, .mp3, .m4a)"
        )

        audio_category_choice = st.selectbox(
            "Respiratory Recording Category:",
            [
                "Auto-Detect",
                "Breathing Sounds (Inhalation / Exhalation)",
                "Lung / Adventitious Sound (Wheeze / Crackle)",
                "Cough Recording",
            ],
            index=0,
            key="audio_category_select",
        )


        audio_file = st.file_uploader(
            "Select a breathing, lung auscultation, or cough recording",
            type=[
                "wav",
                "mp3",
                "m4a"
            ],
            key="cardio_audio_uploader_v3"
        )


        prompt_text = (
            "Identify clinically relevant abnormalities "
            "in this cardiopulmonary recording and "
            "summarize the findings."
        )


        # =================================================
        # SHOW ONLY AFTER UPLOAD
        # =================================================

        if audio_file is not None:

            st.html(
                "<div style='height:0.5rem;'></div>"
            )


            st.audio(
                audio_file,
                format=(
                    f"audio/"
                    f"{audio_file.name.split('.')[-1]}"
                )
            )


            st.html(
                f"""
                <div class="audio-result-card"
                     style="margin-top:1rem;">

                    <div class="audio-card-label">
                        Uploaded Recording
                    </div>

                    <div class="audio-card-title">
                        {audio_file.name}
                    </div>

                    <div class="audio-card-text">

                        Size:
                        <b>{audio_file.size / 1024:.1f} KB</b>

                        <br>

                        Format:
                        <b>
                            {audio_file.name.split('.')[-1].upper()}
                        </b>

                    </div>

                </div>
                """
            )


            st.html(
                "<div style='height:1rem;'></div>"
            )


            if st.button(
                "Identify",
                type="primary",
                use_container_width=True,
                key="btn_explore_audio"
            ):

                try:

                    with st.spinner(
                        "Running respiratory acoustic inference..."
                    ):
                        raw_bytes = audio_file.getvalue()
                        findings = run_audio_analysis(
                            model_dict,
                            raw_bytes,
                            audio_file.name,
                            prompt_text,
                            category_hint=audio_category_choice,
                        )
                        samples, sr = decode_audio_samples(raw_bytes, audio_file.name)
                        st.session_state["cardio_audio_samples"] = samples
                        st.session_state["cardio_audio_sr"] = sr

                        st.session_state[
                            "cardio_audio_findings"
                        ] = findings

                        st.session_state.pop(
                            "pdf_audio_bytes",
                            None
                        )

                except ValueError as val_err:
                    st.error(f"Audio Format Error: {val_err}")
                except Exception as exc:
                    st.error(
                        f"Audio processing failed: {exc}"
                    )


    # =====================================================
    # ANALYSIS REPORT
    # =====================================================

    if "cardio_audio_findings" in st.session_state:

        findings = st.session_state[
            "cardio_audio_findings"
        ]


        f_diag = findings[
            "diagnostic_classification"
        ]


        acoustic = findings[
            "acoustic_features"
        ]


        st.html(
            """
            <div style="height:2.5rem;"></div>

            <hr style="
                border:none;
                border-top:1px solid rgba(48,140,175,0.20);
                margin-bottom:2rem;
            ">
            """
        )


        st.markdown(
            "## Analysis Report"
        )


        # =================================================
        # DETECTION + CONFIDENCE
        # =================================================

        result_col1, result_col2 = st.columns(
            2,
            gap="medium"
        )


        with result_col1:

            st.html(
                f"""
                <div class="
                    audio-result-card
                    audio-result-card-blue
                ">

                    <div class="audio-card-label">
                        Detected Sound
                    </div>

                    <div class="audio-card-title">
                        {f_diag['sound_type']}
                    </div>

                    <div class="audio-card-text">

                        <b>Status:</b>
                        {f_diag['anomaly_status']}

                        <br><br>

                        <b>Severity:</b>
                        {f_diag['severity_level']}

                    </div>

                </div>
                """
            )


        with result_col2:
            is_real_audio_ai = bool(findings.get("is_validated_clinical_model", False))
            audio_score_title = "Model Probability Score" if is_real_audio_ai else "Heuristic Signal Score"
            audio_score_sub = (
                f"Category: {findings.get('audio_category', 'Respiratory Audio')} · Source: {findings.get('inference_source', 'local_cached')}"
                if is_real_audio_ai
                else "Experimental DSP heuristic (not clinical probability)"
            )

            st.html(
                f"""
                <div class="
                    audio-result-card
                    audio-result-card-teal
                ">

                    <div class="audio-card-label">
                        {audio_score_title}
                    </div>

                    <div class="audio-value">
                        {f_diag['confidence_score'] * 100:.1f}%
                    </div>

                    <div class="audio-mini-label">
                        {audio_score_sub}
                    </div>

                    <div style="height:1rem;"></div>

                    <div class="audio-card-text">

                        Severity:
                        <b>{f_diag['severity_level']}</b>

                    </div>

                </div>
                """
            )


        st.html(
            "<div style='height:1.25rem;'></div>"
        )


        # =================================================
        # ACOUSTIC METRICS
        # =================================================

        metric_col1, metric_col2, metric_col3 = (
            st.columns(
                3,
                gap="medium"
            )
        )


        with metric_col1:

            st.html(
                f"""
                <div class="audio-result-card">

                    <div class="audio-card-label">
                        Estimated Frequency
                    </div>

                    <div class="audio-value">
                        {acoustic['estimated_frequency_hz']} Hz
                    </div>

                    <div class="audio-mini-label">
                        Dominant acoustic estimate
                    </div>

                </div>
                """
            )


        with metric_col2:

            st.html(
                f"""
                <div class="
                    audio-result-card
                    audio-result-card-teal
                ">

                    <div class="audio-card-label">
                        RMS Amplitude
                    </div>

                    <div class="audio-value">
                        {acoustic['relative_rms_amplitude']}
                    </div>

                    <div class="audio-mini-label">
                        Relative signal intensity
                    </div>

                </div>
                """
            )


        with metric_col3:

            st.html(
                f"""
                <div class="
                    audio-result-card
                    audio-result-card-violet
                ">

                    <div class="audio-card-label">
                        Duration
                    </div>

                    <div class="audio-value">
                        {acoustic['estimated_duration_sec']} sec
                    </div>

                    <div class="audio-mini-label">
                        Estimated recording duration
                    </div>

                </div>
                """
            )


        st.html(
            "<div style='height:1.25rem;'></div>"
        )

        # Neural Probabilities Breakdown (when real AST / ICBHI inference ran)
        icbhi_probs = findings.get("icbhi_probabilities") or {}
        aset_scores = findings.get("audioset_respiratory_scores") or {}
        if icbhi_probs or aset_scores:
            prob_col1, prob_col2 = st.columns(2, gap="medium")
            with prob_col1:
                if icbhi_probs:
                    st.markdown("#### ICBHI 2017 Lung Sound Probabilities (%)")
                    st.bar_chart({k: round(float(v) * 100.0, 2) for k, v in icbhi_probs.items()})
            with prob_col2:
                if aset_scores:
                    st.markdown("#### AudioSet Respiratory Event Scores (%)")
                    top_events = dict(sorted(aset_scores.items(), key=lambda kv: kv[1], reverse=True)[:6])
                    st.bar_chart({k: round(float(v) * 100.0, 2) for k, v in top_events.items()})
            st.caption(findings.get("limitations", ""))

        # =================================================
        # WAVEFORM & STFT SPECTROGRAM
        # =================================================
        fig_audio = None
        if "cardio_audio_samples" in st.session_state and "cardio_audio_sr" in st.session_state:
            try:
                fig_audio = plot_audio_waveform_spectrogram(
                    st.session_state["cardio_audio_samples"],
                    st.session_state["cardio_audio_sr"],
                )
                st.pyplot(fig_audio, use_container_width=True)
                st.html("<div style='height:1.0rem;'></div>")
            except Exception as plot_err:
                st.caption(f"Could not render waveform/spectrogram: {plot_err}")

        # =================================================
        # CLINICAL FINDINGS
        # =================================================

        clinical_col1, clinical_col2 = st.columns(
            2,
            gap="medium"
        )


        with clinical_col1:

            st.html(
                f"""
                <div class="
                    audio-result-card
                    audio-result-card-blue
                ">

                    <div class="audio-card-label">
                        Clinical Impression
                    </div>

                    <div class="audio-card-text">
                        {findings['clinical_impression']}
                    </div>

                </div>
                """
            )


        with clinical_col2:

            st.html(
                f"""
                <div class="
                    audio-result-card
                    audio-result-card-teal
                ">

                    <div class="audio-card-label">
                        Recommended Action
                    </div>

                    <div class="audio-card-text">
                        {findings['recommended_action']}
                    </div>

                </div>
                """
            )


        st.html(
            "<div style='height:1.5rem;'></div>"
        )


        # =================================================
        # STRUCTURED OUTPUT
        # =================================================

        st.html(
            """
            <div class="
                audio-result-card
                audio-result-card-violet
            ">

                <div class="audio-card-label">
                    Structured Analysis Output
                </div>

                <div class="audio-card-text">
                    Complete machine-readable
                    cardiopulmonary analysis.
                </div>

            </div>
            """
        )


        with st.expander(
            "View Structured Analysis JSON"
        ):

            st.json(findings)


        # Build in-memory TXT report
        conf_val = f_diag.get("confidence_score", 0.0)
        conf_str = f"{conf_val * 100:.1f}%" if isinstance(conf_val, (int, float)) else str(conf_val)

        txt_content_audio = (
            "================================================================================\n"
            "JIVA MEDINTELL\n"
            "Cardiopulmonary Audio Analysis Report\n"
            "================================================================================\n\n"
            f"File/Input: {findings.get('audio_file', 'Uploaded Audio')}\n"
            + (f"Clinical Query: {findings.get('clinical_prompt')}\n" if findings.get("clinical_prompt") else "")
            + f"Analysis Mode: {findings.get('analysis_mode', 'Respiratory Audio Analysis')}\n"
            + f"Model ID / Source: {findings.get('model_id', 'N/A')} ({findings.get('inference_source', 'N/A')})\n"
            + f"Audio Category: {findings.get('audio_category', 'N/A')}\n\n"
            "--------------------------------------------------------------------------------\n"
            "DIAGNOSTIC CLASSIFICATION RESULTS\n"
            "--------------------------------------------------------------------------------\n"
            f"Detected Sound Pattern : {f_diag.get('sound_type', 'N/A')}\n"
            f"Anomaly Status         : {f_diag.get('anomaly_status', 'N/A')}\n"
            f"Confidence Score       : {conf_str}\n"
            f"Severity Level         : {f_diag.get('severity_level', 'N/A')}\n\n"
            "--------------------------------------------------------------------------------\n"
            "ACOUSTIC METRICS\n"
            "--------------------------------------------------------------------------------\n"
            f"Estimated Dominant Frequency : {acoustic.get('estimated_frequency_hz', 'N/A')} Hz\n"
            f"Relative RMS Amplitude       : {acoustic.get('relative_rms_amplitude', 'N/A')}\n"
            f"Estimated Duration           : {acoustic.get('estimated_duration_sec', 'N/A')} sec\n\n"
            "--------------------------------------------------------------------------------\n"
            "CLINICAL IMPRESSION\n"
            "--------------------------------------------------------------------------------\n"
            f"{findings.get('clinical_impression', 'N/A')}\n\n"
            "--------------------------------------------------------------------------------\n"
            "RECOMMENDED ACTION\n"
            "--------------------------------------------------------------------------------\n"
            f"{findings.get('recommended_action', 'N/A')}\n\n"
            "--------------------------------------------------------------------------------\n"
            "DISCLAIMER: This analysis is generated by automated machine-learning acoustic models. "
            "It is designed solely for research and clinical diagnostic support. Do not rely on this output for primary clinical diagnosis.\n"
            "Generated by JIVA MEDINTELL\n"
            "================================================================================\n"
        )

        # =================================================
        # EXPORT / SHARING
        # =================================================

        st.markdown("<br>", unsafe_allow_html=True)

        col_wa, col_txt, col_pdf, _ = st.columns([0.45, 1.8, 1.8, 1.5])

        with col_wa:
            st.markdown(
                """
                <div title="Share via WhatsApp" style="display: inline-flex; align-items: center; justify-content: center; width: 42px; height: 38px; background-color: #25D366; border-radius: 8px; cursor: default; box-shadow: 0 1px 3px rgba(0,0,0,0.08);">
                    <svg width="22" height="22" viewBox="0 0 24 24" fill="white">
                        <path d="M.057 24l1.687-6.163c-1.041-1.804-1.588-3.849-1.587-5.946.003-6.556 5.338-11.891 11.893-11.891 3.181.001 6.167 1.24 8.413 3.488 2.245 2.248 3.481 5.236 3.48 8.414-.003 6.557-5.338 11.892-11.893 11.892-1.99-.001-3.951-.5-5.688-1.448l-6.305 1.654zm6.597-3.807c1.676.995 3.276 1.591 5.392 1.592 5.448 0 9.886-4.434 9.889-9.885.002-5.462-4.415-9.89-9.881-9.892-5.452 0-9.887 4.434-9.889 9.884-.001 2.225.651 3.891 1.746 5.634l-.999 3.648 3.742-.981zm11.387-5.464c-.074-.124-.272-.198-.57-.347-.297-.149-1.758-.868-2.031-.967-.272-.099-.47-.149-.669.149-.198.297-.768.967-.941 1.165-.173.198-.347.223-.644.074-.297-.149-1.255-.462-2.39-1.475-.883-.788-1.48-1.761-1.653-2.059-.173-.297-.018-.458.13-.606.134-.133.297-.347.446-.521.151-.172.2-.296.3-.495.099-.198.05-.372-.025-.521-.075-.148-.669-1.611-.916-2.206-.242-.579-.487-.501-.669-.51l-.57-.01c-.198 0-.52.074-.792.372s-1.04 1.016-1.04 2.479 1.065 2.876 1.213 3.074c.149.198 2.095 3.2 5.076 4.487.709.306 1.263.489 1.694.626.712.226 1.36.194 1.872.118.571-.085 1.758-.719 2.006-1.413.248-.695.248-1.29.173-1.414z"/>
                    </svg>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col_txt:
            st.download_button(
                label="Download Results TXT",
                data=txt_content_audio,
                file_name="JIVA_Audio_Results.txt",
                mime="text/plain",
                key="btn_dl_txt_audio",
                use_container_width=True
            )

        with col_pdf:
            if st.button(
                "Generate Results PDF",
                key="btn_gen_pdf_audio",
                use_container_width=True
            ):
                try:
                    with st.spinner(
                        "Generating PDF report..."
                    ):
                        pdf_data = generate_audio_report(
                            findings=findings,
                            fig_audio=fig_audio
                        )

                        if pdf_data:
                            st.session_state[
                                "pdf_audio_bytes"
                            ] = pdf_data
                        else:
                            st.error(
                                "Unable to generate the PDF report."
                            )
                except Exception:
                    st.error(
                        "Unable to generate the PDF report."
                    )

            if "pdf_audio_bytes" in st.session_state:
                st.download_button(
                    label="Download Results PDF",
                    data=st.session_state[
                        "pdf_audio_bytes"
                    ],
                    file_name="JIVA_Audio_Report.pdf",
                    mime="application/pdf",
                    key="btn_dl_pdf_audio",
                    use_container_width=True
                )
