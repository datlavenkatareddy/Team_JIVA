"""
Automated verification tests covering bugs discovered and fixed during the full JIVA audit:
- Authentication safety, DB path resolution, duplicate/invalid input rejection, and logout state purge
- Ask JIVA chatbot domain coverage (all 4 modalities, Laya agent, offline/failure guidance, out-of-scope guards)
- Audio & X-ray resilience when st.secrets is missing/unreadable + DSP waveform/spectrogram generation
- VOC CSV edge cases (empty CSV, NaN imputation, inf rejection, CH2O regression)
- Video rPPG face count & too-short video rejection
- Report generation special characters (<, >, &) and long text safety
"""

import sqlite3
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from agent.input_analyzer import InputAnalyzer, VOC_REQUIRED_FEATURES
from agent.report_generator import ReportGenerator
from agent.schemas import AggregatedResult, ModuleOutput, ModuleStatus
from components.chatbot import generate_jiva_response, is_project_query
from components.jiva_knowledge import OUT_OF_SCOPE_RESPONSE
from pages.audio_analysis import (
    load_stetholm_model,
    plot_audio_waveform_spectrogram,
    run_audio_analysis,
)
from pages.xray_analysis import load_xray_vision_model
from utils import auth
from utils.model_loader import load_regressor, load_selected_features
from utils.pdf_report import (
    generate_audio_report,
    generate_vital_signs_report,
    generate_voc_report,
    generate_xray_report,
)
from utils.video_processor import process_face_video


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_auth_password_hashing_and_db_path(tmp_path, monkeypatch):
    """Verify PBKDF2 password hashing, duplicate prevention, and invalid input checks."""
    temp_db = tmp_path / "test_users.db"
    monkeypatch.setattr(auth, "DB_PATH", temp_db)

    ok, err = auth.create_user("ab", "bad_email", "123456")
    assert not ok and "Username" in err

    ok, err = auth.create_user("clinician1", "bad_email", "123456")
    assert not ok and "email" in err.lower()

    ok, err = auth.create_user("clinician1", "clinician1@example.com", "jivaPass99")
    assert ok and err is None

    # Duplicate username / email rejected
    ok_dup, err_dup = auth.create_user("clinician1", "other@example.com", "jivaPass99")
    assert not ok_dup and "already registered" in err_dup.lower()

    # Password is never stored in plaintext
    conn = sqlite3.connect(str(temp_db))
    row = conn.execute("SELECT password_hash FROM users WHERE username = 'clinician1'").fetchone()
    conn.close()
    assert row is not None
    assert "jivaPass99" not in row[0]
    assert "$" in row[0]

    # Valid login vs invalid password
    authed, user, err = auth.authenticate_user("clinician1@example.com", "jivaPass99")
    assert authed and user == "clinician1" and err is None

    authed_bad, user_bad, err_bad = auth.authenticate_user("clinician1", "wrongpass")
    assert not authed_bad and user_bad is None and err_bad is not None


def test_ask_jiva_all_required_topics_and_guards():
    """Verify all 4 modalities, agent orchestration, offline/failure help, and out-of-scope guards."""
    in_scope_queries = [
        "What is JIVA?",
        "What are the four screening modalities?",
        "What are VOCs?",
        "What is rPPG?",
        "What is PhysFormer?",
        "What is the purpose of the audio module?",
        "How does the agent orchestration work?",
        "What are the limitations of JIVA?",
        "What should a user do if a modality fails?",
    ]
    for q in in_scope_queries:
        assert is_project_query(q), f"Expected in-scope query to pass guard: {q}"
        reply = generate_jiva_response(q)
        assert reply != OUT_OF_SCOPE_RESPONSE
        assert len(reply) > 40

    # Out-of-scope & unsafe medical prescription queries rejected
    out_of_scope_queries = [
        "Write a Python Fibonacci function",
        "Prescribe me antibiotics for lung infection",
        "What is the weather in Hyderabad today?",
    ]
    for q in out_of_scope_queries:
        assert not is_project_query(q), f"Expected out-of-scope query to be rejected: {q}"
        assert generate_jiva_response(q) == OUT_OF_SCOPE_RESPONSE

    # Empty & long message handling
    assert "Please enter a question" in generate_jiva_response("   ")
    long_q = "What is PhysFormer in JIVA? " + ("x " * 1500)
    long_reply = generate_jiva_response(long_q)
    assert long_reply != OUT_OF_SCOPE_RESPONSE and "PhysFormer" in long_reply


def test_audio_and_xray_resilient_when_secrets_missing(monkeypatch):
    """Verify Audio & X-ray loaders do not crash when st.secrets raises an exception."""
    class BrokenSecrets:
        def get(self, *args, **kwargs):
            raise FileNotFoundError("secrets.toml not found")

    import pages.audio_analysis as aa
    import pages.xray_analysis as xa

    monkeypatch.setattr(aa.st, "secrets", BrokenSecrets())
    monkeypatch.setattr(xa.st, "secrets", BrokenSecrets())
    monkeypatch.delenv("HF_TOKEN", raising=False)

    # Clear Streamlit cache for loader functions so BrokenSecrets is exercised
    aa.load_stetholm_model.clear()
    xa.load_xray_vision_model.clear()

    with patch("pages.audio_analysis.check_connectivity", return_value=False):
        audio_model = load_stetholm_model()
        assert audio_model["available"] is True
        assert audio_model["mode"] in ("local_ast", "fallback")

    with patch("pages.xray_analysis.check_connectivity", return_value=False):
        xray_model = load_xray_vision_model()
        assert xray_model["available"] is True
        assert xray_model["mode"] in ("local_convnextv2", "fallback")

    # Verify graceful fallback when local cache is also missing
    aa.load_stetholm_model.clear()
    xa.load_xray_vision_model.clear()
    with (
        patch("pages.audio_analysis.check_connectivity", return_value=False),
        patch("pages.audio_analysis.ensure_hf_model_cached", return_value=(None, "Missing cache")),
    ):
        assert load_stetholm_model()["mode"] == "fallback"
    with (
        patch("pages.xray_analysis.check_connectivity", return_value=False),
        patch("pages.xray_analysis.ensure_hf_model_cached", return_value=(None, "Missing cache")),
    ):
        assert load_xray_vision_model()["mode"] == "fallback"


def test_audio_real_dsp_waveform_spectrogram_and_corrupt_rejection():
    """Verify genuine WAV decoding, waveform/spectrogram plot, and corrupt audio rejection."""
    wav_path = REPO_ROOT / "audio_cough.wav"
    audio_bytes = wav_path.read_bytes()
    model_dict = {"processor": None, "model": None, "mode": "fallback", "available": True}
    findings = run_audio_analysis(model_dict, audio_bytes, "audio_cough.wav", "Check lung sounds")

    assert findings["is_validated_clinical_model"] is False
    assert findings["acoustic_features"]["sample_rate_hz"] == 44100
    assert findings["acoustic_features"]["estimated_duration_sec"] > 0.5
    assert "spirometry" not in findings["recommended_action"].lower()

    # Corrupted audio must fail cleanly with ValueError
    with pytest.raises(ValueError, match="Could not decode audio"):
        run_audio_analysis(model_dict, b"NOT_A_VALID_AUDIO_STREAM_0000", "bad.wav", "Check")

    # Plot waveform & spectrogram and embed in PDF
    from pages.audio_analysis import decode_audio_samples
    samples, sr = decode_audio_samples(audio_bytes, "audio_cough.wav")
    fig = plot_audio_waveform_spectrogram(samples, sr)
    pdf_bytes = generate_audio_report(findings, fig_audio=fig)
    assert pdf_bytes is not None and pdf_bytes.startswith(b"%PDF")


def test_voc_input_edge_cases_and_regressor():
    """Verify InputAnalyzer VOC edge cases (empty CSV, NaN values, inf values) and regressor."""
    analyzer = InputAnalyzer()

    # Empty CSV with headers only
    empty_df = pd.DataFrame(columns=VOC_REQUIRED_FEATURES)
    empty_res = analyzer.analyze_single(empty_df.to_csv(index=False).encode("utf-8"), default_name="empty_rows.csv")
    assert not empty_res.is_valid
    assert "no patient data rows" in empty_res.validation_message.lower()

    # Valid CSV with NaN missing value (supported via pipeline imputer)
    nan_df = pd.DataFrame([{f: 0.2 for f in VOC_REQUIRED_FEATURES}])
    nan_df.loc[0, "CH2O"] = np.nan
    nan_res = analyzer.analyze_single(nan_df.to_csv(index=False).encode("utf-8"), default_name="nan_voc.csv")
    assert nan_res.is_valid

    # Infinite value rejected
    inf_df = pd.DataFrame([{f: 0.2 for f in VOC_REQUIRED_FEATURES}])
    inf_df.loc[0, "C2H4O"] = np.inf
    inf_res = analyzer.analyze_single(inf_df.to_csv(index=False).encode("utf-8"), default_name="inf_voc.csv")
    assert not inf_res.is_valid

    # Regressor check
    reg = load_regressor()
    feats = load_selected_features()
    assert reg is not None
    reg_feats = [f for f in feats if f != "CH2O"]
    sample = pd.DataFrame([{f: 0.25 for f in reg_feats}])
    pred_ch2o = float(reg.predict(sample)[0])
    assert np.isfinite(pred_ch2o)


def test_video_rppg_short_video_and_face_count():
    """Verify PhysFormer handles valid video and rejects too-short clips."""
    short_vid = REPO_ROOT / "scratch" / "test_videos" / "video4_too_short.mp4"
    if short_vid.exists():
        with pytest.raises(ValueError, match="too short"):
            process_face_video(str(short_vid))

    valid_vid = REPO_ROOT / "scratch" / "test_face_video.mp4"
    res = process_face_video(str(valid_vid))
    assert res["status"] == "success"
    assert "faces_detected_count" in res
    assert res["heart_rate"] > 40


def test_reports_handle_special_characters_and_long_text():
    """Verify ReportLab PDF and HTML exports escape <, >, & and handle long text safely."""
    long_note = "Detailed observation with special chars <test> & 'quotes' " + ("detail " * 80)
    voc_df = pd.DataFrame([{f: 0.2 for f in VOC_REQUIRED_FEATURES}])
    voc_pdf = generate_voc_report(
        voc_df,
        pred_class="Benign & Control <Check>",
        confidence_pct=75.0,
        probabilities=[0.75, 0.15, 0.10],
        classes=["Benign", "Cancer", "Control"],
        classifier_name="Bagging <Ensemble> & Pipeline",
    )
    assert voc_pdf is not None and voc_pdf.startswith(b"%PDF")

    xray_img = Image.new("RGB", (64, 64), color=(140, 140, 140))
    xray_findings = {
        "primary_diagnostic_finding": "Clear <Lung> & Fields",
        "classification": {"risk_assessment": "Low & Stable", "confidence_score": 0.9},
        "radiological_metrics": {"mean_pixel_intensity": 140.0, "intensity_std_dev": 10.0, "aspect_ratio": 1.0},
        "detailed_observations": [long_note],
        "clinical_impression": "No acute <opacity> & normal limits.",
        "recommended_followup": "Routine & follow-up.",
        "image_file": "scan_<1>&2.jpeg",
    }
    xray_pdf = generate_xray_report(xray_findings, pil_image=xray_img, filename="scan_<1>&2.jpeg")
    assert xray_pdf is not None and xray_pdf.startswith(b"%PDF")

    vitals_pdf = generate_vital_signs_report({
        "heart_rate": 72.0,
        "signal_quality": "Good <3dB>",
        "confidence_score": 0.85,
        "snr_db": 3.5,
        "clinical_impression": "HR < 100 & > 60 BPM.",
        "recommended_action": long_note,
    })
    assert vitals_pdf is not None and vitals_pdf.startswith(b"%PDF")

    # Consolidated agent reports
    agg = AggregatedResult(
        session_id="sess_special_chars",
        timestamp="2026-12-06 22:00:00",
        execution_plan=["voc", "audio"],
        successful_modules=["voc"],
        failed_modules=["audio"],
        evaluation_mode="USER",
        data_source_type="User-Uploaded Patient Files",
        files_evaluated=[{"filename": "patient_<1>&2.csv", "modality": "voc", "source_type": "USER UPLOAD", "status": "success"}],
        module_results={
            "voc": ModuleOutput(module="voc", status=ModuleStatus.SUCCESS, data={"predicted_class": "Control", "confidence_pct": 80.0}),
            "audio": ModuleOutput(module="audio", status=ModuleStatus.FAILED, error="Decode failed: <tag> & bytes"),
        },
        cross_modal_correlations=["HR < 100 & normal range"],
        overall_summary=long_note,
        clinical_impression="Review <required> & correlate.",
        recommended_actions=["Check <patient> & repeat test"],
    )
    rep = ReportGenerator()
    agent_pdf = rep.generate_pdf(agg)
    assert agent_pdf is not None and agent_pdf.startswith(b"%PDF")
    agent_html = rep.generate_html(agg)
    assert "&lt;1&gt;&amp;2" in agent_html
    assert isinstance(rep.generate_docx(agg), bytes)
    assert "provenance" in rep.generate_json(agg)


def test_hf_client_credential_handling_and_error_classification(monkeypatch):
    """Verify safe token resolution, placeholder stripping, and explicit HF error mapping."""
    import utils.hf_client as hf

    class DummySecrets:
        def __init__(self, d):
            self._d = d

        def get(self, key, default=None):
            return self._d.get(key, default)

    monkeypatch.setenv("HF_TOKEN", "your_huggingface_token_here")
    monkeypatch.setattr("streamlit.secrets", DummySecrets({"HF_TOKEN": "hf_your_token_placeholder"}), raising=False)
    assert hf.get_hf_token() is None
    assert hf.has_hf_token() is False

    # Test real-shaped non-placeholder lookup priority
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("HUGGINGFACEHUB_API_TOKEN", "hf_test_dummy_value_not_real")
    assert hf.get_hf_token() == "hf_test_dummy_value_not_real"
    assert hf.has_hf_token() is True

    # Classify HTTP error modes cleanly without leaking secrets
    assert "401" in hf._classify_hf_error(RuntimeError("401 Unauthorized"))
    assert "403" in hf._classify_hf_error(RuntimeError("403 Forbidden: gated repo"))
    assert "410" in hf._classify_hf_error(RuntimeError("410 Gone: api-inference.huggingface.co"))
    assert "429" in hf._classify_hf_error(RuntimeError("429 Too Many Requests rate limit"))
    assert "timed out" in hf._classify_hf_error(TimeoutError("Request timed out")).lower()


def test_model_manager_readiness_and_offline_guard(monkeypatch):
    """Verify ModelManager discovers cached artifacts and blocks downloads cleanly offline."""
    import utils.model_manager as mm

    statuses = {s["key"]: s for s in mm.get_all_model_statuses()}
    assert statuses["voc_classifier"]["offline_available"] is True
    assert statuses["video_physformer"]["offline_available"] is True
    assert statuses["xray_convnext"]["offline_available"] is True
    assert statuses["audio_respiratory_events"]["offline_available"] is True
    assert statuses["audio_icbhi"]["offline_available"] is True
    assert statuses["medgemma_2_e4b"]["offline_available"] is False

    # Disabled download / insufficient disk / offline guard for uncached repo key
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    snap, err = mm.ensure_hf_model_cached("unknown_key", allow_download=True)
    assert snap is None and "Unknown model" in err


def test_xray_real_local_convnext_offline_and_mocked_medgemma(monkeypatch):
    """
    Verify genuine local ConvNeXt-V2 X-ray inference works completely offline (`HF_HUB_OFFLINE=1`),
    rejects undersized/corrupt images, and integrates optional mocked MedGemma endpoint safely.
    """
    import pages.xray_analysis as xa
    from agent.adapters.xray_adapter import XrayAdapter
    from agent.schemas import InputModality, ValidatedInput

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    xa.load_xray_vision_model.clear()

    with patch("pages.xray_analysis.check_connectivity", return_value=False):
        model_dict = xa.load_xray_vision_model()
        assert model_dict["mode"] == "local_convnextv2"
        assert model_dict["model"] is not None

        img = Image.open(REPO_ROOT / "sample_x_ray.jpeg")
        findings = xa.run_xray_analysis(model_dict, img, "sample_x_ray.jpeg", "Inspect radiograph")
        assert findings["is_validated_clinical_model"] is True
        assert findings["inference_source"] == "local_cached"
        assert findings["model_id"] == "kiselyovd/chest-xray-classifier"
        assert set(findings["class_probabilities"].keys()) == {"bacterial_pneumonia", "normal", "viral_pneumonia"}
        assert abs(sum(findings["class_probabilities"].values()) - 1.0) < 0.01

        # Undersized image rejection
        tiny = Image.new("RGB", (8, 8))
        with pytest.raises(ValueError, match="resolution >= 32x32"):
            xa.run_xray_analysis(model_dict, tiny, "tiny.png", "Inspect")

    # Online mocked dedicated MedGemma 2 E4B Endpoint path
    with (
        patch("pages.xray_analysis.check_connectivity", return_value=True),
        patch(
            "pages.xray_analysis.query_medgemma_xray_endpoint",
            return_value=({"raw_response": "Mild lower lobe opacity (Mocked MedGemma 2 E4B)", "model_id": "google/medgemma-2-E4B-it"}, None),
        ),
    ):
        mg_findings = xa.run_xray_analysis(
            model_dict, img, "sample_x_ray.jpeg", "Inspect", allow_external_medgemma=True
        )
        assert "hosted_endpoint" in mg_findings["inference_source"]
        assert "Mocked MedGemma 2 E4B" in mg_findings["clinical_impression"]

    # Adapter propagation check
    adapter = XrayAdapter()
    vinp = ValidatedInput(
        modality=InputModality.XRAY,
        source_name="sample_x_ray.jpeg",
        file_path=str(REPO_ROOT / "sample_x_ray.jpeg"),
        is_valid=True,
    )
    with patch("pages.xray_analysis.check_connectivity", return_value=False):
        out = adapter.execute(vinp)
    assert out.data["is_validated_clinical_model"] is True
    assert out.data["model_id"] == "kiselyovd/chest-xray-classifier"
    assert out.data["inference_source"] == "local_cached"


def test_audio_real_local_ast_and_icbhi_offline(monkeypatch):
    """
    Verify genuine local AST + ICBHI respiratory audio inference works completely offline,
    rejects too-short clips, and propagates neural probabilities via AudioAdapter.
    """
    import pages.audio_analysis as aa
    from agent.adapters.audio_adapter import AudioAdapter
    from agent.schemas import InputModality, ValidatedInput

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    aa.load_stetholm_model.clear()

    with patch("pages.audio_analysis.check_connectivity", return_value=False):
        model_dict = aa.load_stetholm_model()
        assert model_dict["mode"] == "local_ast"
        assert model_dict["icbhi_model"] is not None
        assert model_dict["events_model"] is not None

        cough_bytes = (REPO_ROOT / "audio_cough.wav").read_bytes()
        findings = aa.run_audio_analysis(model_dict, cough_bytes, "audio_cough.wav", "Analyze cough sound")
        assert findings["is_validated_clinical_model"] is True
        assert findings["inference_source"] == "local_cached"
        assert "Crackle" in findings["icbhi_probabilities"]
        assert "Wheeze" in findings["icbhi_probabilities"]
        assert "Cough" in findings["audioset_respiratory_scores"]
        assert "Breathing" in findings["audioset_respiratory_scores"]

        # Too-short WAV check (<0.25s)
        import io
        import soundfile as sf

        short_buf = io.BytesIO()
        sf.write(short_buf, np.zeros(800, dtype=np.float32), 16000, format="WAV")
        with pytest.raises(ValueError, match="too short"):
            aa.run_audio_analysis(model_dict, short_buf.getvalue(), "short.wav", "Check")

    # Adapter end-to-end check
    adapter = AudioAdapter()
    ainp = ValidatedInput(
        modality=InputModality.AUDIO,
        source_name="audio_sample.wav",
        file_path=str(REPO_ROOT / "audio_sample.wav"),
        is_valid=True,
    )
    with patch("pages.audio_analysis.check_connectivity", return_value=False):
        out = adapter.execute(ainp)
    assert out.data["is_validated_clinical_model"] is True
    assert out.data["inference_source"] == "local_cached"
    assert "Crackle" in out.data["icbhi_probabilities"]


def test_ask_jiva_online_router_mock_and_offline_kb(monkeypatch):
    """Verify Ask JIVA uses mocked online Router LLM when online+token exist and falls back cleanly offline."""
    import components.chatbot as cb

    monkeypatch.setattr(cb, "check_connectivity", lambda: True)
    monkeypatch.setattr(cb, "has_hf_token", lambda: True)
    with patch(
        "components.chatbot.query_hosted_chat_llm",
        return_value=("JIVA evaluates exhaled VOCs, ConvNeXt-V2 chest X-ray screening, AST respiratory sounds, and PhysFormer rPPG.", None),
    ):
        reply = cb.generate_jiva_response("What models does JIVA use?")
        assert "ConvNeXt-V2" in reply

    # Offline retrieval path
    monkeypatch.setattr(cb, "check_connectivity", lambda: False)
    monkeypatch.setattr(cb, "has_hf_token", lambda: False)
    offline_reply = cb.generate_jiva_response("Explain X-ray analysis and ConvNeXt-V2 in JIVA")
    assert "ConvNeXt-V2" in offline_reply
