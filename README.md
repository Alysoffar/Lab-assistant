# Intelligent Medical Assistant (Educational Multi-Agent Prototype)

> **EDUCATIONAL DISCLAIMER:** This project is an educational preliminary assessment prototype using explicitly labeled synthetic clinical scenarios paired with public medical imaging datasets (**MedMNIST** & **BreakHis**). It is **NOT** a clinical diagnosis tool and must **never** be used for real patient care.

## Architecture Overview

Built with **LangGraph**, **Pydantic v2**, **PyTorch + Grad-CAM**, **Pandas**, **NCBI PubMed E-utilities**, and **Streamlit**:

- `src/med_assistant/domain/` — Typed Pydantic v2 schemas, enums, custom exceptions, and deterministic conflict/abstention policies.
- `src/med_assistant/providers/` — Free-tier hosted adapters (Groq GPT-OSS / Llama-3.3, Gemini Flash) + local Ollama + deterministic offline fallback, with exponential backoff + jitter and SHA-256 disk caching (`data/cache/`).
- `src/med_assistant/tools/` — Four callable tools:
  1. `evaluate_lab_panels`: Deterministic Pandas reference-range flagger (`LOW`, `NORMAL`, `HIGH`, `CRITICAL`, `UNKNOWN_RANGE`).
  2. `extract_clinical_document`: PDF & clinical note extractor (`pypdf` + regex lab parser).
  3. `search_pubmed_evidence`: NCBI PubMed E-utilities (`esearch` + `esummary`) with polite rate limiting and disk caching.
  4. `analyze_medical_image`: Gemini/Ollama VLM or **MedMNIST-trained PyTorch CNN** (`xray_pneumoniamnist.pt`, `histology_pathmnist.pt`) + **Grad-CAM** heatmap overlay.
- `src/med_assistant/agents/` & `src/med_assistant/graph/` — Orchestrator, Image, Clinical, Lab, Research, Verification (with bounded `max_verification_loops=2`), Report, and Single-Agent Baseline.
- `src/med_assistant/eval/` — MedMNIST / BreakHis / synthetic dataset loaders, metric calculators (image F1, lab flag accuracy, citation correctness, abstention accuracy, latency, tokens, tool success rate), and Multi-Agent vs. Baseline benchmark runner.
- `src/med_assistant/ui/app.py` — Thin Streamlit interactive dashboard.

## Datasets & Trained Weights

- **MedMNIST (`PneumoniaMNIST` & `PathMNIST`)**: Real pediatric chest X-rays (`data/models/xray_pneumoniamnist.pt` — **93.0% held-out test Macro-F1**) and real H&E histopathology slides (`data/models/histology_pathmnist.pt` — **84.8% held-out test Macro-F1**).
- **BreakHis**: Real breast cancer histopathology biopsy microscope samples (`data/breakhis/`).
- **Synthetic Clinical & Lab Records**: Explicitly labeled non-paired synthetic scenarios (`data/sample_synthetic_cases.json`).

To re-download datasets and retrain local CNN weights from scratch:
```bash
python scripts/download_medmnist.py
python scripts/train_medmnist_cnn.py
```

## Setup & Running

```bash
pip install -e ".[dev]"

# Run unit & integration tests
pytest

# Launch Streamlit UI
streamlit run src/med_assistant/ui/app.py
```
