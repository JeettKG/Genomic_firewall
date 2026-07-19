"""
Genome Firewall - Core Utilities (Module 02 Support)
Implements Sequence Homology Metrics and Clonal De-duplication Clustering 
to maximize training diversity and prevent background lineage memorization.
"""

import numpy as np
import pandas as pd

def calculate_sequence_homology_matrix(X: pd.DataFrame) -> np.ndarray:
    """
    Computes a pairwise Jaccard similarity matrix across the extracted genomic features.
    
    This calculates the intersection over union of present operational resistance 
    markers and drug-target configurations, isolating closely related clonal structures.
    
    Parameters:
        X (pd.DataFrame): The genomic feature matrix (including target gates and AMR markers).
        
    Returns:
        np.ndarray: A symmetric square matrix of pairwise similarity scores bounded between 0.0 and 1.0.
    """
    # Exclude non-feature tracking columns to prevent metadata leakage into homology calculations
    features_only = X.drop(columns=["lineage_group", "cc5_background_variant"], errors="ignore").values
    num_samples = features_only.shape[0]
    similarity_matrix = np.zeros((num_samples, num_samples))
    
    for i in range(num_samples):
        for j in range(i, num_samples):
            intersection = np.logical_and(features_only[i], features_only[j]).sum()
            union = np.logical_or(features_only[i], features_only[j]).sum()
            
            # Handle edge case where a genome profile contains completely empty zero-vectors
            sim = intersection / union if union > 0 else 1.0
            
            similarity_matrix[i, j] = sim
            similarity_matrix[j, i] = sim
            
    return similarity_matrix

def cluster_and_deduplicate(X: pd.DataFrame, threshold: float = 0.95) -> pd.DataFrame:
    """
    Identifies and de-duplicates highly homologous bacterial genomes exceeding a defined threshold.
    
    Enforcing this clustering constraint ensures that identical or near-identical 
    strains do not appear simultaneously within both the training and confidence-calibration 
    pools, effectively neutralizing the "Clonal Trap" data leakage vulnerability.
    
    Parameters:
        X (pd.DataFrame): The incoming input feature dataframe.
        threshold (float): Similarity ceiling above which profiles are considered redundant clones.
        
    Returns:
        pd.DataFrame: A filtered, high-diversity genomic feature subset.
    """
    if X.empty:
        return X.copy()
        
    sim_matrix = calculate_sequence_homology_matrix(X)
    keep_indices = []
    skipped = set()
    
    for i in range(len(X)):
        if i in skipped:
            continue
        keep_indices.append(i)
        
        # Identify all genomes that are functionally identical or near-identical to index i
        matches = np.where(sim_matrix[i] >= threshold)[0]
        for m in matches:
            skipped.add(m)
            
    return X.iloc[keep_indices].copy()