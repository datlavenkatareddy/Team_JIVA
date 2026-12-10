# JIVA - Multimodal Intelligence for Lung Health Analysis

<p align="center">
  <img src="assets/jiva_hero_readme.png" alt="JIVA hero" width="500">
</p>

**JIVA** is a multimodal AI platform for non-invasive pulmonary health screening. It brings together breath VOC gas-chromatography analysis, cardiopulmonary audio auscultation, chest radiograph inspection, facial-video rPPG vital signs, model explainability, model benchmarking, downloadable PDF reports, and a domain-restricted conversational assistant into a single Streamlit application.

🔗 **Live demo:** https://jiva-demonstration.streamlit.app

> ⚠️ Research prototype, not a certified medical device — outputs are for research and screening support only, not diagnosis.

---

## Why Multimodal

Pulmonary disease rarely announces itself through a single signal. JIVA screens across four complementary biological axes at once:

| Axis | Signal | Modality in JIVA |
|---|---|---|
| Metabolic | Altered volatile organic metabolites in exhaled breath | Breath VOC analysis |
| Acoustic | Wheezes, crackles, adventitious sounds | Cardiopulmonary audio |
| Radiological | Opacities, consolidations, structural changes | Chest X-ray |
| Hemodynamic | Autonomic / cardiopulmonary stress in blood-volume pulsations | Facial video rPPG |

## Modules

- **Breath VOC Analysis** - 27 GC-MS biomarkers → Bagging ensemble classifier (`Benign` / `Cancer` / `Control`) + MLP regressor (`CH2O`), with SHAP explainability and PDF export.
- **Respiratory Audio Analysis** - Upload `.wav`, `.mp3`, or `.m4a` breathing, lung auscultation, or cough recordings (16 kHz resampled mono) for genuine local AST neural classification (`fabiocat/icbhi_classification` ICBHI 2017 Crackle/Wheeze + `MIT/ast-finetuned-audioset-10-10-0.4593` respiratory events), waveform + STFT spectrogram plots, and PDF export.
- **Chest X-ray Analysis** - Upload `.png`/`.jpg` chest radiographs for genuine local ConvNeXt-V2 inference (`kiselyovd/chest-xray-classifier`, `normal` / `bacterial_pneumonia` / `viral_pneumonia`) with optional user-configured dedicated `google/medgemma-2-E4B-it` endpoint support online, pixel telemetry, and PDF export.
- **Video / Vital Signs (rPPG)** - Upload a video or record 160 frames live; a Haar-cascade face tracker feeds a PhysFormer Spatio-Temporal Vision Transformer (`models/Physformer_VIPL_fold1.pkl`) to estimate heart rate (BPM) and signal quality (SNR) via Welch PSD.
- **JIVA Agent (Laya)** - Preserved `laya` + `VegaAgent` (`Qwen/Qwen3.5-0.8B`) typed decision routing with validation gate, fault-tolerant adapter execution, modality coverage audit, and PDF/DOCX/HTML/JSON reports.
- **Ask JIVA** - Project-grounded multi-lingual assistant on Home and dedicated `?page=ask` route: uses online Hugging Face Router LLM (`Qwen/Qwen2.5-7B-Instruct`) when `HF_TOKEN` is configured, and falls back deterministically offline to verified local retrieval + active session context.
- **System & Model Readiness Manager** - Inspects local cache status, handles initial resumable downloads into `.model_cache/` (gitignored), and switches cleanly between online and offline modes.

## Tech Stack

| Layer | Technologies |
|---|---|
| App framework | Streamlit, HTML/CSS, vanilla JS |
| Classical ML | scikit-learn, SciPy, NumPy, pandas |
| Deep learning / CV | PyTorch, OpenCV, Pillow |
| Audio | librosa, soundfile |
| Generative AI | Hugging Face `transformers`, `accelerate`, `huggingface_hub` |
| Explainability | SHAP (KernelExplainer) |
| Reports | ReportLab |
| Speech | `SpeechRecognition` |

## Project Structure

```
JIVA/
├── streamlit_app.py        # Entry point, routing, navbar
├── run_pipeline.py         # Offline training/benchmarking pipeline
├── requirements.txt
├── pages/                  # home, voc_analysis, audio_analysis, xray_analysis, video_analysis
├── components/             # chatbot.py (Ask JIVA), jiva_knowledge.py (prompt/knowledge base)
├── models/                 # best_classifier.pkl, best_regressor.pkl, PhysFormer checkpoint, etc.
├── utils/                  # helpers, model_loader, pdf_report, video_processor
├── data/                   # lung_cancer.csv / .json / .txt (427-patient breath dataset)
├── outputs/                # EDA, classification/regression benchmarks, SHAP plots
├── docs/                   # Full technical documentation
└── .streamlit/secrets.toml.example
```

See [`docs/JIVA_COMPLETE_PROJECT_DOCUMENTATION.md`](docs/JIVA_COMPLETE_PROJECT_DOCUMENTATION.md) 

## Getting Started

**Requirements:** Python 3.10–3.11

```bash
# Clone the repository
git clone https://github.com/VHarichandana/JIVA.git
cd JIVA

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

Confirm model artifacts exist under `models/` (`best_classifier.pkl`, `best_regressor.pkl`, `preprocessing_pipeline.pkl`, `label_encoder.pkl`, `selected_features.pkl`, `Physformer_VIPL_fold1.pkl`), then run:

```bash
streamlit run streamlit_app.py
```

Open `http://localhost:8501` in a browser.

### Pre-Download & Offline Execution Setup

Pre-fetch all local CPU-compatible X-ray and Respiratory Audio Hugging Face models (~764 MB total into `.model_cache/`, gitignored) once while connected to the internet:

```bash
python -m utils.model_manager --download-all
python -m utils.model_manager --status
```

Once cached, launch JIVA completely offline (no `HF_TOKEN` needed for cached local models):

```bash
# PowerShell (Windows)
$env:HF_HUB_OFFLINE = "1"
streamlit run streamlit_app.py --server.port 8501
```

### Deployment Distinction (Hosted Web vs Local Offline)
- **Public Streamlit Website (`https://jiva-demonstration.streamlit.app`):** Runs on remote cloud servers; browser visitors always need internet access to reach the hosted server. Note that Streamlit Community Cloud free tier (~1 GB RAM, ephemeral filesystem) cannot hold multiple 100–330 MB transformer models + Laya simultaneously without dedicated hosted endpoints or upgraded RAM.
- **Local / LAN Execution (Recommended for CODS'26 Live Demo):** Caches all models locally in `models/` + `.model_cache/` + `~/.cache/huggingface/hub/` and runs full multimodal screening offline on CPU.

### Optional Online Hosted Credentials (Never Commit Secrets)
Configure `.env` (from `.env.example`) or `.streamlit/secrets.toml` (from `.streamlit/secrets.toml.example`):
- `HF_TOKEN`: Enables optional online Ask JIVA Hugging Face Router chat completions (`router.huggingface.co`) and dedicated Inference Endpoints.
- `JIVA_MEDGEMMA_ENDPOINT_URL`: Optional user-deployed Hugging Face Inference Endpoint URL for `google/medgemma-2-E4B-it` (MedGemma 2 E4B is gated HAI-DEF ~15.3 GB with no free serverless HF Inference Provider).

**Hardware notes**
- **CPU-only Local Mode (Verified):** 8-core CPU, 16 GB RAM, >= 3 GB free disk runs VOC, PhysFormer rPPG, ConvNeXt-V2 X-ray (`106 MB`), AST+ICBHI Respiratory Audio (`658 MB`), and cached Laya Agent locally offline.
- **MedGemma 2 E4B Local GPU:** ~18 GB BF16 weights / 24 GB+ VRAM recommended (or 4–5 GB quantized runtime); therefore integrated as optional dedicated Endpoint in JIVA.

## Model Inventory & Provenance

| Model | Modalities / Task | Source / Size | Offline | Notes |
|---|---|---|---|---|
| Bagging Classifier & MLP Regressor | VOC classification & CH₂O regression | Bundled `models/` (~0.9 MB) | Yes | ~80.2% accuracy, ~90.6% Cancer recall |
| `Physformer_VIPL_fold1.pkl` | Facial-video rPPG heart rate | Bundled `models/` (~28.4 MB) | Yes | CPU inference < 4s |
| `kiselyovd/chest-xray-classifier` (`MIT`) | Chest X-ray 3-class screening (`normal`, `bacterial_pneumonia`, `viral_pneumonia`) | HF Hub -> `.model_cache/` (`106.3 MB`) | Yes | Pediatric pneumonia benchmark (91.35% Acc / 97.53% AUROC); does not screen for nodules/cancer |
| `fabiocat/icbhi_classification` | ICBHI 2017 lung auscultation (`Crackle` / `Wheeze`) | HF Hub -> `.model_cache/` (`327.2 MB`) | Yes | AUC 0.753 macro on ICBHI 2017 |
| `MIT/ast-finetuned-audioset-10-10-0.4593` (`BSD-3-Clause`) | Respiratory acoustic events (`Breathing`, `Cough`, `Wheeze`, `Heart sounds`) | HF Hub -> `.model_cache/` (`330.4 MB`) | Yes | AudioSet multi-label screening |
| `Qwen/Qwen3.5-0.8B` via `laya` | JIVA Agent typed routing | Cached HF Hub | Yes | Preserved Laya + deterministic router fallback |
| `google/medgemma-2-E4B-it` (`HAI-DEF Gated`) | Optional dedicated X-ray/VLM endpoint | Remote HF Endpoint (`15.3 GB`) | No | Requires `HF_TOKEN` + `JIVA_MEDGEMMA_ENDPOINT_URL` |
| Ask JIVA Assistant | Medical/project Q&A | HF Router (`Qwen/Qwen2.5-7B-Instruct`) online / Local KB offline | Yes (KB) | Clearly distinguishes hosted LLM vs offline KB retrieval |

## Testing

```bash
python -m pytest -o pythonpath=. tests/ -v
python -m ruff check agent pages components utils streamlit_app.py tests
python -m compileall -q agent pages utils components streamlit_app.py tests
```

## Datasets

- Breath VOC dataset: 427 patients × 27 GC-MS biomarkers (`data/lung_cancer.csv`, `.json`, `.txt`).
- Sample media for testing other modules: `audio_sample.wav`, `audio_cough.wav`, `sample_x_ray.jpeg`.

## Limitations

- VOC readings are sensitive to environmental contaminants (ambient air, smoking, diet, oral hygiene); external validation is ongoing.
- Audio analysis is sensitive to background noise and microphone contact.
- X-ray analysis currently runs as inspection/triage, not full diagnostic classification.
- rPPG accuracy depends on stable lighting and minimal head motion.
- Ask JIVA is an assistive tool and may oversimplify complex clinical scenarios.

## Roadmap

- Multimodal late-fusion "Pulmonary Health Index" combining all four modalities.
- DenseNet-121 / ViT chest X-ray classifier with Grad-CAM, trained on NIH ChestX-ray14.
- Quantized on-device models (INT4 / GGUF / ONNX) for edge and mobile deployment.
- Continuous streaming rPPG (sliding-window, live monitoring).
- FHIR/EHR export for structured findings.
