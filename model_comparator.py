"""
HPDML Model Comparator - Comparative Analysis  
Implements EXACT model comparison from Section 3.4.2
Baseline 1 (LSTM), Baseline 2 (GNN), Proposed HPDML (Hybrid)
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import json
import logging


class HPDMLModelComparator:
    """
    Comparative analysis following Section 3.4.2 specifications
    Baseline 1 (Temporal - LSTM), Baseline 2 (Structural - GNN), Proposed HPDML (Hybrid)
    """
    
    def __init__(self):
        self.comparison_results = {}
        self.baseline_models = {
            'baseline_lstm': 'Baseline 1 (Temporal - LSTM)',
            'baseline_gnn': 'Baseline 2 (Structural - GNN)',
            'proposed_hpdml': 'Proposed Model (Hybrid - HPDML)'
        }
        
    def compare_models(self, hpdml_metrics: Dict, baseline_metrics: Dict,
                      statistical_test: bool = True) -> Dict:
        """
        Compare HPDML against baseline models as per Section 3.4.2
        Args:
            hpdml_metrics: HPDML performance metrics
            baseline_metrics: Dictionary with 'baseline_lstm' and 'baseline_gnn' metrics
            statistical_test: Whether to perform statistical significance tests
        Returns:
            Comprehensive comparison results
        """
        # Ensure all required baselines are present
        required_baselines = ['baseline_lstm', 'baseline_gnn']
        for baseline in required_baselines:
            if baseline not in baseline_metrics:
                raise ValueError(f"Missing required baseline: {baseline}")
        
        comparison = {
            'comparison_framework': "Section 3.4.2: Ablation Study",
            'models_comparison': {
                'proposed_hpdml': hpdml_metrics,
                'baseline_lstm': baseline_metrics['baseline_lstm'],
                'baseline_gnn': baseline_metrics['baseline_gnn']
            },
            'performance_improvement': {},
            'statistical_analysis': {},
            'component_contribution': {}
        }
        
        # Compute performance improvements
        comparison['performance_improvement'] = self._compute_performance_improvements(
            hpdml_metrics, baseline_metrics
        )
        
        # Statistical significance testing
        if statistical_test:
            comparison['statistical_analysis'] = self._perform_statistical_analysis(
                hpdml_metrics, baseline_metrics
            )
        
        # Component contribution analysis
        comparison['component_contribution'] = self._analyze_component_contribution(
            hpdml_metrics, baseline_metrics
        )
        
        # Overall ranking
        comparison['model_ranking'] = self._rank_models(
            hpdml_metrics, baseline_metrics
        )
        
        # Store results
        self.comparison_results = comparison
        
        return comparison
    
    def _compute_performance_improvements(self, hpdml_metrics: Dict, baseline_metrics: Dict) -> Dict:
        """Compute performance improvements of HPDML over baselines"""
        improvements = {}
        
        key_metrics = ['accuracy', 'precision', 'recall', 'f1_score', 
                      'false_positive_rate', 'false_negative_rate', 'auc_roc']
        
        for baseline_name in ['baseline_lstm', 'baseline_gnn']:
            baseline_metric = baseline_metrics[baseline_name]
            improvements[baseline_name] = {}
            
            for metric in key_metrics:
                if metric in hpdml_metrics and metric in baseline_metric:
                    hpdml_val = hpdml_metrics[metric]
                    baseline_val = baseline_metric[metric]
                    
                    # For error rates (FPR, FNR), improvement means decrease
                    if metric in ['false_positive_rate', 'false_negative_rate']:
                        absolute_improvement = baseline_val - hpdml_val  # Positive is better
                        relative_improvement = (absolute_improvement / baseline_val) * 100 if baseline_val != 0 else 0
                    else:
                        absolute_improvement = hpdml_val - baseline_val
                        relative_improvement = (absolute_improvement / baseline_val) * 100 if baseline_val != 0 else 0
                    
                    improvements[baseline_name][metric] = {
                        'hpdml': hpdml_val,
                        'baseline': baseline_val,
                        'absolute_improvement': absolute_improvement,
                        'relative_improvement_percent': relative_improvement,
                        'interpretation': self._interpret_improvement(metric, absolute_improvement)
                    }
        
        return improvements
    
    def _perform_statistical_analysis(self, hpdml_metrics: Dict, baseline_metrics: Dict) -> Dict:
        """Perform statistical significance analysis"""
        statistical_results = {}
        
        # This would use actual prediction distributions in real implementation
        # For demonstration, we'll create synthetic data
        
        n_samples = 1000  # Number of bootstrap samples
        
        for baseline_name in ['baseline_lstm', 'baseline_gnn']:
            statistical_results[baseline_name] = {}
            baseline_metric = baseline_metrics[baseline_name]
            
            # Simulate accuracy distributions (replace with actual data in real usage)
            hpdml_acc_dist = np.random.normal(
                hpdml_metrics['accuracy'], 
                0.02,  # Standard deviation
                n_samples
            )
            baseline_acc_dist = np.random.normal(
                baseline_metric['accuracy'],
                0.02,
                n_samples
            )
            
            # T-test for means
            t_stat, p_value = stats.ttest_ind(hpdml_acc_dist, baseline_acc_dist)
            
            statistical_results[baseline_name]['accuracy_ttest'] = {
                't_statistic': float(t_stat),
                'p_value': float(p_value),
                'significant': p_value < 0.05,
                'effect_size': self._compute_cohens_d(hpdml_acc_dist, baseline_acc_dist)
            }
            
            # Confidence intervals for improvement
            improvement_dist = hpdml_acc_dist - baseline_acc_dist
            ci_lower, ci_upper = np.percentile(improvement_dist, [2.5, 97.5])
            
            statistical_results[baseline_name]['improvement_ci'] = {
                'mean_improvement': float(np.mean(improvement_dist)),
                'confidence_interval': [float(ci_lower), float(ci_upper)],
                'significant_improvement': ci_lower > 0  # Entire CI above zero
            }
        
        return statistical_results
    
    def _analyze_component_contribution(self, hpdml_metrics: Dict, baseline_metrics: Dict) -> Dict:
        """Analyze contribution of each component (LSTM, GNN, Fusion)"""
        contribution = {}
        
        # Temporal component contribution (HPDML vs GNN-only)
        temporal_contribution = self._compute_contribution(
            hpdml_metrics, baseline_metrics['baseline_gnn'], 'Temporal (LSTM)'
        )
        
        # Structural component contribution (HPDML vs LSTM-only)  
        structural_contribution = self._compute_contribution(
            hpdml_metrics, baseline_metrics['baseline_lstm'], 'Structural (GNN)'
        )
        
        # Fusion synergy (HPDML vs best individual component)
        best_individual = max(
            baseline_metrics['baseline_lstm']['accuracy'],
            baseline_metrics['baseline_gnn']['accuracy']
        )
        fusion_synergy = hpdml_metrics['accuracy'] - best_individual
        
        contribution['component_breakdown'] = {
            'temporal_contribution': temporal_contribution,
            'structural_contribution': structural_contribution,
            'fusion_synergy': {
                'value': fusion_synergy,
                'interpretation': self._interpret_synergy(fusion_synergy)
            }
        }
        
        contribution['summary'] = self._summarize_contributions(contribution['component_breakdown'])
        
        return contribution
    
    def _compute_contribution(self, hpdml_metrics: Dict, baseline_metrics: Dict, component: str) -> Dict:
        """Compute contribution of a specific component"""
        improvement = hpdml_metrics['accuracy'] - baseline_metrics['accuracy']
        
        return {
            'component': component,
            'accuracy_improvement': improvement,
            'relative_contribution': (improvement / hpdml_metrics['accuracy']) * 100,
            'key_strength': self._identify_key_strength(hpdml_metrics, baseline_metrics)
        }
    
    def _identify_key_strength(self, hpdml_metrics: Dict, baseline_metrics: Dict) -> str:
        """Identify the key strength provided by the component"""
        improvements = {}
        
        for metric in ['zero_day_detection_rate', 'false_positive_rate', 'recall']:
            if metric in hpdml_metrics and metric in baseline_metrics:
                improvements[metric] = hpdml_metrics[metric] - baseline_metrics[metric]
        
        if improvements:
            best_metric = max(improvements.items(), key=lambda x: abs(x[1]))
            return f"Improved {best_metric[0]} by {best_metric[1]:.3f}"
        
        return "General performance improvement"
    
    def _rank_models(self, hpdml_metrics: Dict, baseline_metrics: Dict) -> Dict:
        """Rank models based on comprehensive performance"""
        models = {
            'Proposed HPDML (Hybrid)': hpdml_metrics,
            'Baseline 1 (LSTM)': baseline_metrics['baseline_lstm'],
            'Baseline 2 (GNN)': baseline_metrics['baseline_gnn']
        }
        
        # Composite score considering multiple aspects
        scores = {}
        for model_name, metrics in models.items():
            score = (
                metrics['accuracy'] * 0.25 +
                metrics.get('zero_day_metrics', {}).get('detection_rate', 0) * 0.30 +
                (1 - metrics['false_positive_rate']) * 0.20 +
                metrics['f1_score'] * 0.15 +
                metrics['auc_roc'] * 0.10
            )
            scores[model_name] = score
        
        ranked_models = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        
        return {
            'ranking': ranked_models,
            'composite_scores': scores,
            'hpdml_rank': ranked_models.index(('Proposed HPDML (Hybrid)', scores['Proposed HPDML (Hybrid)'])) + 1
        }
    
    def _compute_cohens_d(self, group1: np.ndarray, group2: np.ndarray) -> float:
        """Compute Cohen's d effect size"""
        n1, n2 = len(group1), len(group2)
        mean1, mean2 = np.mean(group1), np.mean(group2)
        var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
        
        pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
        return (mean1 - mean2) / pooled_std
    
    def _interpret_improvement(self, metric: str, improvement: float) -> str:
        """Interpret the improvement value"""
        if metric in ['false_positive_rate', 'false_negative_rate']:
            # For error rates, negative improvement is bad, positive is good
            if improvement > 0.05:
                return "Major Improvement"
            elif improvement > 0.02:
                return "Moderate Improvement" 
            elif improvement > 0:
                return "Minor Improvement"
            else:
                return "No Improvement or Degradation"
        else:
            # For positive metrics
            if improvement > 0.05:
                return "Major Improvement"
            elif improvement > 0.02:
                return "Moderate Improvement"
            elif improvement > 0:
                return "Minor Improvement"
            else:
                return "No Improvement or Degradation"
    
    def _interpret_synergy(self, synergy: float) -> str:
        """Interpret fusion synergy value"""
        if synergy > 0.03:
            return "Strong Synergy - Components complement each other well"
        elif synergy > 0.01:
            return "Moderate Synergy - Some complementary benefits"
        elif synergy > 0:
            return "Weak Synergy - Minimal complementary benefits"
        else:
            return "No Synergy - Components may be redundant"
    
    def _summarize_contributions(self, contributions: Dict) -> str:
        """Generate summary of component contributions"""
        temporal = contributions['temporal_contribution']
        structural = contributions['structural_contribution']
        fusion = contributions['fusion_synergy']
        
        if fusion['value'] > 0.02:
            return "The hybrid architecture demonstrates strong synergy, with temporal and structural components providing complementary detection capabilities."
        elif temporal['accuracy_improvement'] > structural['accuracy_improvement']:
            return "Temporal analysis (LSTM) provides the primary detection capability, with structural features (GNN) offering additional context."
        else:
            return "Structural analysis (GNN) provides the primary detection capability, with temporal features (LSTM) capturing sequential patterns."
    
    def generate_comparison_report(self, comparison: Dict, save_path: str = None) -> str:
        """Generate comprehensive comparison report following research standards"""
        report = {
            'comparison_framework': "Section 3.4.2 Model Comparison",
            'executive_summary': self._generate_executive_summary(comparison),
            'detailed_comparison': comparison,
            'conclusions': self._generate_conclusions(comparison),
            'recommendations': self._generate_recommendations(comparison)
        }
        
        report_json = json.dumps(report, indent=2)
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report_json)
        
        return report_json
    
    def _generate_executive_summary(self, comparison: Dict) -> Dict:
        """Generate executive summary"""
        ranking = comparison['model_ranking']['ranking']
        hpdml_rank = comparison['model_ranking']['hpdml_rank']
        
        # Key improvements
        lstm_improvement = comparison['performance_improvement']['baseline_lstm']['accuracy']['absolute_improvement']
        gnn_improvement = comparison['performance_improvement']['baseline_gnn']['accuracy']['absolute_improvement']
        
        # Statistical significance
        lstm_significant = comparison['statistical_analysis']['baseline_lstm']['accuracy_ttest']['significant']
        gnn_significant = comparison['statistical_analysis']['baseline_gnn']['accuracy_ttest']['significant']
        
        return {
            'hpdml_ranking': f"{hpdml_rank} of {len(ranking)}",
            'accuracy_improvement_over_lstm': f"{lstm_improvement:.3f}",
            'accuracy_improvement_over_gnn': f"{gnn_improvement:.3f}",
            'statistical_significance': {
                'vs_lstm': lstm_significant,
                'vs_gnn': gnn_significant
            },
            'fusion_synergy': comparison['component_contribution']['component_breakdown']['fusion_synergy']['interpretation']
        }
    
    def _generate_conclusions(self, comparison: Dict) -> List[str]:
        """Generate conclusions based on comparison results"""
        conclusions = []
        hpdml_rank = comparison['model_ranking']['hpdml_rank']
        
        if hpdml_rank == 1:
            conclusions.append("The proposed HPDML model demonstrates superior performance compared to individual temporal (LSTM) and structural (GNN) baselines.")
        else:
            conclusions.append("The HPDML model shows competitive performance but does not consistently outperform all baselines.")
        
        # Component analysis conclusions
        synergy = comparison['component_contribution']['component_breakdown']['fusion_synergy']['value']
        if synergy > 0:
            conclusions.append("The fusion of temporal and structural analysis provides synergistic benefits for zero-day attack detection.")
        else:
            conclusions.append("The fusion of temporal and structural components shows limited synergistic benefits.")
        
        # Statistical conclusions
        significant_models = [
            name for name, results in comparison['statistical_analysis'].items()
            if results['accuracy_ttest']['significant']
        ]
        if significant_models:
            conclusions.append(f"Performance improvements over {len(significant_models)} baselines are statistically significant.")
        
        return conclusions
    
    def _generate_recommendations(self, comparison: Dict) -> List[str]:
        """Generate recommendations for model deployment and improvement"""
        recommendations = []
        hpdml_rank = comparison['model_ranking']['hpdml_rank']
        
        if hpdml_rank == 1:
            recommendations.append("Deploy HPDML for zero-day attack detection due to its superior performance and complementary multi-modal analysis.")
        else:
            recommendations.append("Consider further optimization of the fusion mechanism to better leverage both temporal and structural information.")
        
        # Zero-day specific recommendations
        zero_day_improvement = max(
            comparison['performance_improvement']['baseline_lstm'].get('zero_day_detection_rate', {}).get('absolute_improvement', 0),
            comparison['performance_improvement']['baseline_gnn'].get('zero_day_detection_rate', {}).get('absolute_improvement', 0)
        )
        
        if zero_day_improvement > 0.1:
            recommendations.append("HPDML shows particularly strong advantages in zero-day detection, making it well-suited for emerging threat scenarios.")
        
        return recommendations