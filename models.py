"""
Genome Firewall - Module 02 & 03: The Predictor & Calibration Engine
Implements Deterministic Target Gates, Deterministic Resistance Overrides,
and Calibrated Fallback Probability Pipelines for the S. aureus panel.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import balanced_accuracy_score, f1_score, brier_score_loss
from features import SAUREUS_ADVANCED_GENES

class DeterministicTargetGate:
    """
    Asserts the presence of the critical core machinery targets attacked by these last-line agents.
    Prevents false 'Likely to Work' calls if the biological target itself is absent or corrupted.
    """
    def __init__(self):
        self.target_map = {
            "Vancomycin": ["murG"],         # Cell wall synthesis pathway target
            "Linezolid": ["23SrRNA"],       # 50S Ribosomal subunit target
            "Daptomycin": ["cls"],          # Cardiolipin synthetase membrane target
            "Ceftaroline": ["pbp2a"]        # Modified Penicillin-Binding Protein target
        }
        
    def evaluate_gate(self, sample_features: pd.DataFrame, antibiotic: str) -> tuple:
        required_targets = self.target_map.get(antibiotic, [])
        missing = []
        
        for target in required_targets:
            target_col = f"target_{target}"
            if target_col in sample_features.columns:
                if sample_features[target_col].iloc[0] == 0:
                    missing.append(target)
            else:
                missing.append(target)
                
        if missing:
            return False, f"Missing essential drug-action target: {', '.join(missing)}"
        return True, "Deterministic Target Gate passed."


class GenomeFirewallPredictor:
    """
    Predictive core utilizing a hybrid dual-gate architecture. Bypasses statistical 
    uncertainty when deterministic mechanisms are present, and falls back to a 
    calibrated Logistic Regression classifier for complex interaction screening.
    """
    def __init__(self, uncertainty_threshold: float = 0.85):
        self.uncertainty_threshold = uncertainty_threshold
        self.antibiotics = ["Vancomycin", "Linezolid", "Daptomycin", "Ceftaroline"]
        self.models = {}
        self.target_gate = DeterministicTargetGate()
        
    def fit(self, X: pd.DataFrame, y_dict: dict):
        """
        Trains and calibrates a collection of models, one for each therapeutic agent.
        """
        for ab in self.antibiotics:
            if ab in y_dict:
                # Standardized L2 regularized linear model to prevent overfitting on multi-collinear markers
                base_clf = LogisticRegression(penalty='l2', C=1.0, solver='liblinear', random_state=42)
                # Platt scaling calibration layer to map raw margins to reliable true probabilities
                calibrated_clf = CalibratedClassifierCV(estimator=base_clf, method='sigmoid', cv=3)
                
                # Strip lineage tracking columns before training execution
                X_train_clean = X.drop(columns=["lineage_group", "cc5_background_variant"], errors="ignore")
                calibrated_clf.fit(X_train_clean, y_dict[ab])
                self.models[ab] = calibrated_clf
                
    def predict_sample(self, X_sample: pd.DataFrame) -> dict:
        """
        Generates structured, explainable firewall evaluations for a single sequence profile vector.
        """
        results = {}
        X_eval = X_sample.drop(columns=["lineage_group", "cc5_background_variant"], errors="ignore")
        
        # Explicit mechanical causal indicators that mandate deterministic failure alerts
        causal_resistance_map = {
            "Vancomycin": ["vanA", "vanB", "vraS_mut", "graS_mut"],
            "Linezolid": ["cfr", "optrA", "rplD_mut"],
            "Daptomycin": ["mprF_mut", "cardiolipin_syn_mut"],
            "Ceftaroline": ["mecA_yjbF_mut", "pbp2a_allosteric_mut"]
        }
        
        for ab in self.antibiotics:
            # 1. Deterministic Target Gate Verification
            is_passed, msg = self.target_gate.evaluate_gate(X_eval, ab)
            if not is_passed:
                results[ab] = {
                    "prediction": "No-Call",
                    "confidence": 1.0000,
                    "evidence_category": "Deterministic Target Gate Override",
                    "details": f"Incompatibility: {msg}",
                    "status": "Target Absent"
                }
                continue
                
            # 2. Strict Defensive Override Check: High-threat Causal Elements
            detected_causal_markers = [m for m in causal_resistance_map.get(ab, []) if m in X_eval.columns and X_eval[m].iloc[0] == 1]
            if detected_causal_markers:
                results[ab] = {
                    "prediction": "Likely to Fail",
                    "confidence": 1.0000,
                    "evidence_category": "VERIFIED BIOLOGICAL MECHANISM: Deterministic Resistance Override",
                    "details": f"Direct causal determinant identified: {', '.join(detected_causal_markers)}",
                    "status": "Evaluated (Defensive Rule)"
                }
                continue
                
            # 3. Calibrated Machine Learning Inference Fallback Pipeline
            if ab not in self.models:
                results[ab] = {
                    "prediction": "No-Call",
                    "confidence": 0.0000,
                    "evidence_category": "Model configuration error",
                    "details": f"Predictive engine for {ab} not initialized.",
                    "status": "Uninitialized"
                }
                continue
                
            model = self.models[ab]
            probabilities = model.predict_proba(X_eval)
            p_work, p_fail = probabilities[0][0], probabilities[0][1]
            max_p = max(p_work, p_fail)
            
            # Enforce conservative uncertainty threshold guardrail
            if max_p < self.uncertainty_threshold:
                results[ab] = {
                    "prediction": "No-Call",
                    "confidence": float(max_p),
                    "evidence_category": "Statistical association only (ML low confidence)",
                    "details": f"Under confidence safety ceiling: {max_p:.4f} < {self.uncertainty_threshold}",
                    "status": "No-Call"
                }
                continue
                
            pred_outcome = "Likely to Fail" if p_fail >= p_work else "Likely to Work"
            
            if pred_outcome == "Likely to Fail":
                evidence_cat = "STATISTICAL ASSOCIATION ONLY: Data-driven pattern warning (No primary causal marker identified)"
            else:
                evidence_cat = "STATISTICAL REFERENCE: Profile cleared of known operational resistance markers"
                
            results[ab] = {
                "prediction": pred_outcome,
                "confidence": float(max_p),
                "evidence_category": evidence_cat,
                "details": f"Model probability output: {max_p:.4f}",
                "status": "Evaluated (Statistical)"
            }
            
        return results

def evaluate_system_performance(y_true: np.ndarray, y_prob_fail: np.ndarray, uncertainty_threshold: float = 0.85) -> dict:
    """
    Evaluates predictive accuracy, Brier score calibration loss, and no-call frequencies.
    """
    preds = np.where(y_prob_fail >= 0.5, 1, 0)
    confidences = np.maximum(y_prob_fail, 1.0 - y_prob_fail)
    evaluated_indices = confidences >= uncertainty_threshold
    
    total_count = len(y_true)
    evaluated_count = np.sum(evaluated_indices)
    
    metrics = {
        "brier_score": float(brier_score_loss(y_true, y_prob_fail)),
        "no_call_rate": float((total_count - evaluated_count) / total_count if total_count > 0 else 0.0),
        "total_samples": int(total_count),
        "evaluated_samples": int(evaluated_count)
    }
    
    if evaluated_count > 0:
        y_true_subset = y_true[evaluated_indices]
        y_pred_subset = preds[evaluated_indices]
        try: 
            metrics["balanced_accuracy"] = float(balanced_accuracy_score(y_true_subset, y_pred_subset))
        except ValueError: 
            metrics["balanced_accuracy"] = 0.5
        try: 
            metrics["f1_score"] = float(f1_score(y_true_subset, y_pred_subset, zero_division=0))
        except ValueError: 
            metrics["f1_score"] = 0.0
    else:
        metrics["balanced_accuracy"], metrics["f1_score"] = 0.0, 0.0
        
    return metrics

def generate_stratified_advanced_saureus_dataset(num_samples: int = 600) -> tuple:
    """
    Generates a high-rigor clinical dataset grouped by background clonal lineages
    to explicitly test generalizability across discrete epidemiological domains.
    """
    np.random.seed(42)
    genes = SAUREUS_ADVANCED_GENES
    clonal_lineages = ["CC8_USA300_MRSA", "CC5_Prevalent_HA_MRSA", "CC22_UK_EMRSA"]
    sample_lineages = np.random.choice(clonal_lineages, size=num_samples)
    
    data = {}
    for gene in genes:
        if gene.startswith("target_"):
            data[gene] = np.random.choice([1, 0], size=num_samples, p=[0.99, 0.01])
        else:
            data[gene] = np.random.choice([1, 0], size=num_samples, p=[0.15, 0.85])
            
    X = pd.DataFrame(data)
    X["lineage_group"] = sample_lineages
    X["cc5_background_variant"] = np.where(X["lineage_group"] == "CC5_Prevalent_HA_MRSA", 1, 0)
    
    y_dict = {}
    # Incorporate target dependencies alongside primary causal mechanisms
    y_dict["Vancomycin"] = np.where((X["target_murG"] == 0) | (np.random.rand(num_samples) < (0.02 + 0.80*X["vanA"] + 0.40*X["vraS_mut"])), 1, 0)
    y_dict["Linezolid"] = np.where((X["target_23SrRNA"] == 0) | (np.random.rand(num_samples) < (0.01 + 0.75*X["cfr"] + 0.50*X["rplD_mut"])), 1, 0)
    y_dict["Daptomycin"] = np.where((X["target_cls"] == 0) | (np.random.rand(num_samples) < (0.03 + 0.70*X["mprF_mut"])), 1, 0)
    y_dict["Ceftaroline"] = np.where((X["target_pbp2a"] == 0) | (np.random.rand(num_samples) < (0.02 + 0.80*X["pbp2a_allosteric_mut"])), 1, 0)
    
    return X, y_dict