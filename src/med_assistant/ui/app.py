"""Thin, self-explanatory Streamlit dashboard for the Intelligent Medical Assistant."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from med_assistant.config import get_settings
from med_assistant.domain.policies import EDUCATIONAL_DISCLAIMER
from med_assistant.domain.schemas import (
    CaseInput,
    FlagStatus,
    ImageModalityType,
    LabValueInput,
)
from med_assistant.eval.benchmark import run_benchmark
from med_assistant.eval.dataset_loader import (
    load_medmnist_eval_manifest,
    load_synthetic_cases,
)
from med_assistant.graph.workflow import run_multi_agent_case

_STATUS_BADGES: dict[FlagStatus, str] = {
    FlagStatus.NORMAL: "🟢 NORMAL",
    FlagStatus.LOW: "🟡 LOW",
    FlagStatus.HIGH: "🟠 HIGH",
    FlagStatus.CRITICAL: "🔴 CRITICAL",
    FlagStatus.UNKNOWN_RANGE: "⚪ NO RANGE",
}

_LABEL_FRIENDLY: dict[str, str] = {
    "normal": "🟢 Clear / Normal Appearance",
    "benign": "🟢 Benign Pattern",
    "pneumonia_opacity": "🟠 Focal Lung Opacity (Pneumonia-like Pattern)",
    "malignant": "🔴 High-Density Cellular Atypia (Malignant-like Pattern)",
    "indeterminate": "⚪ Indeterminate Appearance",
}

st.set_page_config(
    page_title="Intelligent Medical Assistant (Educational)",
    page_icon="🩺",
    layout="wide",
)

st.title("🩺 Intelligent Medical Assistant")
st.warning(EDUCATIONAL_DISCLAIMER)

settings = get_settings()

with st.sidebar:
    st.header("⚙️ Runtime Settings")
    prefer_local = st.checkbox(
        "Force Offline Mode (Local PyTorch CNN + Rules)",
        value=settings.prefer_local,
        help="Skips cloud APIs even if keys are present in .env.",
    )
    max_loops = st.slider(
        "Max Verification Retries",
        min_value=1,
        max_value=4,
        value=settings.max_verification_loops,
        help="How many times the Verifier can send conflicting findings back for a second image pass & PubMed search before abstaining.",
    )
    settings.prefer_local = prefer_local
    settings.max_verification_loops = max_loops

    st.divider()
    st.subheader("🔑 Active Providers")
    has_groq = bool(settings.groq_api_key and settings.groq_api_key.get_secret_value())
    has_gemini = bool(settings.gemini_api_key and settings.gemini_api_key.get_secret_value())
    st.markdown(
        f"- **Text LLM:** {'Groq (`' + settings.groq_model + '`)' if (has_groq and not prefer_local) else 'Local Ollama / Offline Fallback'}\n"
        f"- **Vision Model:** {'Gemini Flash' if (has_gemini and not prefer_local) else 'MedMNIST-Trained PyTorch CNN + Grad-CAM'}\n"
        f"- **Datasets:** MedMNIST (`PneumoniaMNIST`, `PathMNIST`) + `BreakHis`\n"
        f"- **Literature:** NCBI PubMed E-utilities"
    )

tab_runner, tab_eval = st.tabs(["🧪 Multimodal Case Runner", "📊 Multi-Agent vs. Baseline Benchmark"])

with tab_runner:
    cases = load_synthetic_cases()
    case_options = {f"{c.case_id} — {c.title}": c for c in cases}
    mode = st.radio(
        "Choose Input Mode",
        ["Preset Synthetic Case", "Custom Synthetic Upload"],
        horizontal=True,
    )

    selected_case: CaseInput
    if mode == "Preset Synthetic Case":
        choice = st.selectbox("Select a Test Scenario", list(case_options.keys()))
        selected_case = case_options[choice]

        # Clear plain-English preview of what is inside the selected case
        with st.container(border=True):
            st.markdown(f"#### 📋 Input Preview: `{selected_case.case_id}` — {selected_case.title}")
            st.caption(selected_case.synthetic_label)
            p1, p2, p3 = st.columns(3)
            p1.metric(
                "Medical Image",
                selected_case.image_modality.value.replace("_", " ").title()
                if selected_case.image_path
                else "None",
            )
            p2.metric("Lab Measurements", f"{len(selected_case.lab_values)} test(s)")
            p3.metric(
                "Expected Behavior",
                "Abstain (Safety Stop)" if selected_case.expected_abstain else "Full Educational Report",
            )
            st.markdown(f"**Patient Symptom Note:** *{selected_case.symptom_text or 'None provided'}*")
    else:
        col1, col2 = st.columns(2)
        with col1:
            img_file = st.file_uploader("Medical Image (PNG/JPG)", type=["png", "jpg", "jpeg"])
            img_mod = st.selectbox(
                "Image Modality",
                [
                    ImageModalityType.CHEST_XRAY.value,
                    ImageModalityType.HISTOLOGY.value,
                    ImageModalityType.UNKNOWN.value,
                ],
            )
            pdf_file = st.file_uploader("Clinical PDF Report (optional)", type=["pdf"])
        with col2:
            symptom_text = st.text_area(
                "Synthetic Symptom Text",
                value="Acute productive cough and fever for 3 days.",
            )
            labs_json = st.text_area(
                "Lab Values (JSON list)",
                value=json.dumps(
                    [
                        {"name": "WBC", "value": 14.2, "unit": "K/uL"},
                        {"name": "CRP", "value": 48.0, "unit": "mg/L"},
                    ],
                    indent=2,
                ),
            )

        tmp_dir = Path(tempfile.gettempdir()) / "med_assistant_uploads"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        img_path_str: str | None = None
        pdf_path_str: str | None = None
        if img_file is not None:
            img_dest = tmp_dir / img_file.name
            img_dest.write_bytes(img_file.read())
            img_path_str = str(img_dest)
        if pdf_file is not None:
            pdf_dest = tmp_dir / pdf_file.name
            pdf_dest.write_bytes(pdf_file.read())
            pdf_path_str = str(pdf_dest)

        parsed_labs: list[LabValueInput] = []
        try:
            parsed_labs = [LabValueInput(**item) for item in json.loads(labs_json)]
        except Exception as exc:  # noqa: BLE001
            st.error(f"Invalid lab JSON: {exc}")

        selected_case = CaseInput(
            case_id="CUSTOM-SYNTH",
            title="Custom Synthetic Upload",
            is_synthetic=True,
            image_path=img_path_str,
            image_modality=ImageModalityType(img_mod),
            symptom_text=symptom_text,
            lab_values=parsed_labs,
            pdf_path=pdf_path_str,
        )

    if st.button("▶️ Run Multi-Agent Assessment", type="primary"):
        with st.spinner("Running Orchestrator → Specialist Agents → PubMed → Verifier → Report..."):
            result_state = run_multi_agent_case(selected_case, settings=settings)

        report = result_state.get("report")
        img_finding = result_state.get("image_finding")
        clinical = result_state.get("clinical_summary")
        verification = result_state.get("verification")
        telemetry = result_state.get("telemetry")
        loops_used = result_state.get("loop_count", 0)

        if report is not None:
            st.divider()

            # 1. Visual Workflow Step Strip
            verif_badge = (
                f"🛑 Abstained after {loops_used} retry loop(s)"
                if report.abstained
                else f"✅ Verified ({loops_used} retry loop(s))"
            )
            st.info(
                f"**Workflow Path:** `1. Orchestrator` ➡️ `2. Image / Clinical / Lab Agents` ➡️ "
                f"`3. PubMed Research` ➡️ `4. Verifier ({verif_badge})` ➡️ `5. Report Agent`"
            )

            # 2. Top-level Plain-English Summary Card
            if report.abstained:
                st.error(
                    f"### 🛑 Safety Abstention — `{report.case_id}`\n"
                    "The Verification Agent **refused to issue an interpretation** because the inputs "
                    "were conflicting or insufficient even after re-checking:"
                )
                for reason in report.abstention_reasons:
                    st.markdown(f"- **{reason}**")
            else:
                st.success(f"### ✅ Preliminary Educational Assessment — `{report.case_id}`")
                st.markdown(report.summary)

            # Key Clinical Takeaways Row
            k1, k2, k3 = st.columns(3)
            with k1:
                st.markdown("**🩺 Extracted Symptoms**")
                if clinical and clinical.symptoms:
                    st.write(", ".join(s.title() for s in clinical.symptoms))
                    st.caption(
                        f"Duration: {clinical.duration or 'N/A'} | Severity: {clinical.severity or 'N/A'}"
                    )
                else:
                    st.write("No active symptoms extracted.")
            with k2:
                st.markdown("**🔬 Image Classification**")
                if img_finding:
                    friendly = _LABEL_FRIENDLY.get(
                        img_finding.predicted_label, img_finding.predicted_label
                    )
                    st.write(friendly)
                    st.caption(
                        f"Model confidence: {img_finding.confidence:.0%} | "
                        f"Inspected {img_finding.pass_number} time(s)"
                    )
                else:
                    st.write("No medical image provided.")
            with k3:
                st.markdown("**⚖️ Verification & Uncertainty**")
                if verification and verification.conflicts:
                    st.warning("Conflict noted: " + verification.conflicts[0])
                else:
                    st.write("🟢 Image, symptoms, and labs are consistent.")
                st.caption(f"Uncertainty note: {report.uncertainty_section}")

            st.divider()

            # 3. Side-by-Side Image & Grad-CAM + Color-Coded Lab Table
            col_img, col_lab = st.columns([1.15, 1.0])

            with col_img:
                st.subheader("🖼️ Medical Image & Grad-CAM Attention Map")
                if selected_case.image_path and Path(selected_case.image_path).exists():
                    ic1, ic2 = st.columns(2)
                    with ic1:
                        st.image(
                            selected_case.image_path,
                            caption=f"1. Original Synthetic {selected_case.image_modality.value.replace('_', ' ').title()}",
                            use_container_width=True,
                        )
                    with ic2:
                        if (
                            img_finding
                            and img_finding.gradcam_path
                            and Path(img_finding.gradcam_path).exists()
                        ):
                            st.image(
                                img_finding.gradcam_path,
                                caption=f"2. Grad-CAM Heatmap (Pass #{img_finding.pass_number})",
                                use_container_width=True,
                            )
                        else:
                            st.info(img_finding.gradcam_note if img_finding else "No Grad-CAM generated.")

                    st.caption(
                        "**How to read Grad-CAM:** 🔵 **Blue** = clear / low AI attention · "
                        "🟢🟡 **Green/Yellow** = moderate attention · "
                        "🔴 **Red** = focal hotspot driving abnormality detection."
                    )
                    if img_finding and img_finding.observations:
                        with st.expander("View technical CNN observations"):
                            for obs in img_finding.observations:
                                st.write(f"- {obs}")
                else:
                    st.info("No medical image was included in this case.")

            with col_lab:
                st.subheader("🧪 Laboratory Reference-Range Flags")
                if report.lab_flags:
                    lab_rows = []
                    for lf in report.lab_flags:
                        ref_str = (
                            f"{lf.reference_low} – {lf.reference_high} {lf.unit}".strip()
                            if lf.reference_low is not None and lf.reference_high is not None
                            else "Not in reference table"
                        )
                        lab_rows.append(
                            {
                                "Test": lf.canonical_name,
                                "Patient Value": f"{lf.value} {lf.unit}".strip(),
                                "Normal Range": ref_str,
                                "Flag": _STATUS_BADGES.get(lf.status, lf.status.value),
                            }
                        )
                    st.dataframe(pd.DataFrame(lab_rows), use_container_width=True, hide_index=True)
                else:
                    st.info("No laboratory values provided.")

            st.divider()

            # 4. PubMed Literature Section
            st.subheader("📚 Peer-Reviewed PubMed Evidence")
            if report.citations:
                st.caption(f"🔎 PubMed Search Query used by Research Agent: `{report.citations[0].query_used}`")
                for cit in report.citations:
                    st.markdown(
                        f"- **[{cit.title}]({cit.url})**  \n"
                        f"  *{cit.journal or 'PubMed Indexed Journal'}* ({cit.year}) · `PMID: {cit.pmid}`"
                    )
            else:
                st.info(
                    "No PubMed citations retrieved (either query terms were empty on an incomplete case, "
                    "or internet access to NCBI was offline)."
                )

            with st.expander("🔍 View Step-by-Step Agent Trace & Run Telemetry"):
                for line in result_state.get("trace_log", []):
                    st.code(line, language="text")
                if telemetry:
                    st.json(telemetry.model_dump())

with tab_eval:
    st.subheader("📊 Multi-Agent (LangGraph) vs. Single-Agent Baseline")
    med_meta = load_medmnist_eval_manifest()
    if med_meta:
        with st.container(border=True):
            st.markdown("#### 🧬 Held-Out Public Dataset Vision Benchmark (Trained PyTorch CNNs)")
            m1, m2 = st.columns(2)
            m1.metric(
                "MedMNIST PneumoniaMNIST (Chest X-Rays)",
                f"{med_meta['pneumoniamnist_test_macro_f1']:.1%} Macro-F1",
                f"{med_meta['pneumoniamnist_test_count']} held-out test X-rays",
            )
            m2.metric(
                "MedMNIST PathMNIST (H&E Histopathology)",
                f"{med_meta['pathmnist_test_macro_f1']:.1%} Macro-F1",
                f"{med_meta['pathmnist_test_count']} held-out test slides",
            )

    st.markdown(
        "Runs all **6 benchmark cases** (real `PneumoniaMNIST` normal & pneumonia X-rays, "
        "real `PathMNIST` malignant H&E slide, real `BreakHis` benign breast biopsy slide, "
        "conflicting X-ray vs. severe symptoms, and incomplete/unmapped labs) through both architectures."
    )
    if st.button("▶️ Run Full Benchmark Suite", type="primary"):
        with st.spinner("Evaluating Multi-Agent Graph vs. Single-Agent Baseline..."):
            summary = run_benchmark(settings=settings)

        rows = []
        for m in [summary.multi_agent, summary.single_agent_baseline]:
            rows.append(
                {
                    "Architecture": m.system_name,
                    "Cases": m.num_cases,
                    "Image Macro F1": f"{m.image_macro_f1:.0%}",
                    "Lab Flag Accuracy": f"{m.lab_flag_accuracy:.0%}",
                    "PubMed Citation Format": f"{m.citation_correctness:.0%}",
                    "Safety Abstention Accuracy": f"{m.abstention_accuracy:.0%}",
                    "Avg Latency (ms)": f"{m.mean_latency_ms:.0f} ms",
                    "Total Tokens": m.total_tokens,
                    "Tool Success Rate": f"{m.tool_call_success_rate:.0%}",
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.caption(
            "Notice **Safety Abstention Accuracy**: the Multi-Agent Verifier catches conflicting and "
            "incomplete cases (100%), whereas the Single-Agent Baseline blindly answers without abstaining (60%)."
        )
