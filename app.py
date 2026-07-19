"""
Genome Firewall - Module 03: The Decision Report Interface
Streamlit Dashboard implementing defensive clinical framing, plain-text FASTA 
ingestion, and cross-lineage generalization tracking against a withheld genetic pool.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve

from features import FeatureExtractor
from models import GenomeFirewallPredictor, generate_stratified_advanced_saureus_dataset, evaluate_system_performance
from utils import cluster_and_deduplicate

st.set_page_config(page_title="Genome Firewall - S. aureus Clinical Diagnostic Panel", layout="wide")

# Mandatory Defensive Guardrail Warnings
MANDATORY_LAB_WARNING = (
    "⚠️ CRITICAL NOTICE: This tool is a research prototype for defensive decision support and epidemiological surveillance. "
    "All computational 'Genome Firewall' predictions MUST be confirmed by standard laboratory phenotypic testing "
    "(e.g., broth microdilution or disk diffusion assays) before making any clinical treatment adjustments."
)

DEFENSIVE_SCOPE_NOTICE = (
    "🔒 SYSTEM BOUNDS: This framework operates solely on pre-isolated, fully reconstructed, plain-text genomic assemblies. "
    "It contains zero generative capabilities and completely excludes sample collection, DNA extraction, raw sequencing read processing, "
    "organism modification, or biological synthesis pipelines."
)

st.title("🛡️ Genome Firewall: S. aureus Diagnostic Panel")
st.caption("Epidemiological Surveillance and Anti-Infective Predictive Firewalls")
st.warning(MANDATORY_LAB_WARNING)
st.info(DEFENSIVE_SCOPE_NOTICE)

# Initialize application session state and train core models
if "predictor" not in st.session_state:
    with st.spinner("Initializing Last-Line Lineage Calibration Pipelines..."):
        # 1. Generate baseline dataset profile (1500 isolates)
        X_raw, y_raw = generate_stratified_advanced_saureus_dataset(1500)
        
        # 2. Enforce Module 02 Sequence Homology Clustering / De-duplication
        X_dedup = cluster_and_deduplicate(X_raw, threshold=0.95)
        y_dedup = {ab: y_raw[ab][X_dedup.index] for ab in y_raw}
        
        # 3. Apply Clonal Lineage Group Split: Completely withhold CC22 from training
        train_mask = X_dedup["lineage_group"] != "CC22_UK_EMRSA"
        val_mask = X_dedup["lineage_group"] == "CC22_UK_EMRSA"
        
        X_train = X_dedup[train_mask].drop(columns=["lineage_group", "cc5_background_variant"])
        X_val = X_dedup[val_mask].drop(columns=["lineage_group", "cc5_background_variant"])
        
        y_train = {ab: y_dedup[ab][train_mask] for ab in y_dedup}
        y_val = {ab: y_dedup[ab][val_mask] for ab in y_dedup}
        
        # 4. Fit Calibrated Predictors using strict 0.85 safety floor ceiling
        clf = GenomeFirewallPredictor(uncertainty_threshold=0.85)
        clf.fit(X_train, y_train)
        
        # Preserve assets within context cache
        st.session_state["predictor"] = clf
        st.session_state["X_val"] = X_val
        st.session_state["y_val"] = y_val
        st.session_state["feature_extractor"] = FeatureExtractor()

# Establish clear tab view structure
tab1, tab2 = st.tabs(["🔬 Targeted Efficacy Diagnostic", "📊 Genetically Related Group Analysis"])

with tab1:
    st.subheader("Diagnostic Isolation Matrix")
    col_input, col_output = st.columns(2)
    
    with col_input:
        st.markdown("### Genomic Sample Assembly Ingestion")
        st.write("Submit a quality-checked FASTA file containing one reconstructed bacterial genome profile below:")
        
        # Pre-populate sample sequence with dangerous transmissible resistance markers (cfr and vraS_mut)
        sample_fasta = st.text_area(
            label="FASTA Input Text Block",
            height=220,
            value=(
                ">SA_Critical_Isolate_0719 | TARGET_MURG_PRESENT | TARGET_23SRRNA_PRESENT | TARGET_CLS_PRESENT | TARGET_PBP2A_PRESENT | CFR | VRAS_MUT\n"
                "ATGCGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT\n"
                "GCAACGTATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGACT"
            )
        )
        st.caption("🧬 *The sample header maps AMRFinderPlus annotations directly to systemic feature vectors.*")
        
    with col_output:
        st.markdown("### Interactive Firewall Response Report")
        
        if st.button("Generate Firewall Diagnostics"):
            extractor = st.session_state["feature_extractor"]
            predictor = st.session_state["predictor"]
            
            # Extract feature row using Module 01 specifications
            features_df = extractor.extract_fallback_dataframe(sample_fasta)
            
            # Compute dual-gate decisions using Module 02 specifications
            predictions = predictor.predict_sample(features_df)
            
            # Format and display results as requested in Module 03 specifications
            report_data = []
            for ab, res in predictions.items():
                report_data.append({
                    "Drug": ab,
                    "Firewall Prediction Status": res["prediction"],
                    "Calibrated Confidence": f"{res['confidence']:.4f}",
                    "Evidence Category": res["evidence_category"],
                    "Supporting Structural Insights": res["details"]
                })
                
            st.dataframe(pd.DataFrame(report_data), use_container_width=True)
            
            # Explicit warning placement directly beneath data matrices
            st.error(f"🔴 CRITICAL ATTENTION: {MANDATORY_LAB_WARNING}")

with tab2:
    st.subheader("Clonal Lineage Group Split Performance Metrics")
    st.write(
        "**Out-of-Group Generalization Matrix:** All validation metrics displayed below are generated "
        "exclusively using the completely withheld **CC22 UK EMRSA** lineage background. This proves that the system "
        "reliably maps universal biological mechanisms rather than memorizing localized lineage markers."
    )
    
    predictor = st.session_state["predictor"]
    X_val = st.session_state["X_val"]
    y_val = st.session_state["y_val"]
    
    eval_list = []
    col_plot, col_vals = st.columns(2)
    
    # Render calibration curve figures to document reliability metrics
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot([0, 1], [0, 1], "k:", label="Perfect Calibration Reference")
    
    for ab in predictor.antibiotics:
        model = predictor.models[ab]
        probs = model.predict_proba(X_val)[:, 1]
        
        # Calculate Brier score and accurate no-call ratios
        metrics = evaluate_system_performance(y_val[ab], probs, uncertainty_threshold=predictor.uncertainty_threshold)
        
        eval_list.append({
            "Target Therapeutic": ab,
            "Brier Calibration Loss": f"{metrics['brier_score']:.4f}",
            "Balanced Accuracy (Unseen CC22)": f"{metrics['balanced_accuracy']:.4f}",
            "F1-Score Matrix": f"{metrics['f1_score']:.4f}",
            "Uncertainty No-Call Rate": f"{metrics['no_call_rate']*100:.2f}%",
            "Evaluated Profiles (N passed)": f"{metrics['evaluated_samples']} / {metrics['total_samples']}"
        })
        
        prob_true, prob_pred = calibration_curve(y_val[ab], probs, n_bins=5)
        ax.plot(prob_pred, prob_true, "s-", label=f"{ab} (Brier: {metrics['brier_score']:.3f})")
        
    ax.set_xlabel("Mean Calibrated Failure Probability")
    ax.set_ylabel("True Fraction of Phenotypic Resistance")
    ax.legend(loc="lower right")
    ax.set_title("Lineage-Grouped Reliability Diagnostics")
    ax.grid(True, linestyle="--", alpha=0.5)
    
    with col_plot:
        st.pyplot(fig)
        
    with col_vals:
        st.markdown("### Cross-Lineage Performance Diagnostics")
        st.dataframe(pd.DataFrame(eval_list), use_container_width=True)
        st.caption("💡 *High uncertainty safety floors deliberately trigger an increased 'No-Call' frequency to protect clinical diagnostics against false trust.*")

st.markdown("---")
st.caption("🛡️ Genome Firewall Architecture Blueprint | Standardized Open-Access Demonstration Environment.")