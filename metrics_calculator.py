"""
HPDML Metrics Calculator - Performance Evaluation
Implements EXACT evaluation metrics from Section 3.4.1
Equations 15-21: Accuracy, Precision, Recall, F1-Score, FPR, FNR, AUC
"""

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Any
import json
import pandas as pd
from scipy import integrate


class HPDMLMetricsCalculator:
    """
    Comprehensive metrics calculator following Section 3.4.1 specifications
    Implements Equations 15-21 from your research
    """
    
    def __init__(self, label_mapping: Dict, action_names: Dict):
        self.label_mapping = label_mapping
        self.action_names = action_names
        self.metrics_history = []
        
    def compute_comprehensive_metrics(self, predictions: np.ndarray, 
                                    true_labels: np.ndarray,
                                    prediction_probabilities: np.ndarray = None) -> Dict:
        """
        Compute comprehensive evaluation metrics following Section 3.4.1
        Args:
            predictions: Model predictions (action indices)
            true_labels: Ground truth labels  
            prediction_probabilities: Prediction probabilities for AUC calculation
        Returns:
            Comprehensive metrics dictionary with Equations 15-21
        """
        metrics = {}
        
        # Convert to binary classification: Attack (1) vs Normal (0)
        binary_predictions, binary_labels = self._convert_to_binary_classification(predictions, true_labels)
        
        # Compute confusion matrix components
        tn, fp, fn, tp = confusion_matrix(binary_labels, binary_predictions).ravel()
        
        # Equation 15: Accuracy
        metrics['accuracy'] = self._compute_accuracy(tp, tn, fp, fn)
        
        # Equation 16: Precision
        metrics['precision'] = self._compute_precision(tp, fp)
        
        # Equation 17: Recall (Sensitivity/TPR)
        metrics['recall'] = self._compute_recall(tp, fn)
        
        # Equation 18: F1-Score
        metrics['f1_score'] = self._compute_f1_score(metrics['precision'], metrics['recall'])
        
        # Equation 19: False Positive Rate
        metrics['false_positive_rate'] = self._compute_fpr(fp, tn)
        
        # Equation 20: False Negative Rate  
        metrics['false_negative_rate'] = self._compute_fnr(fn, tp)
        
        # Equation 21: AUC-ROC (if probabilities available)
        if prediction_probabilities is not None:
            metrics['auc_roc'] = self._compute_auc_roc(binary_labels, prediction_probabilities)
        else:
            metrics['auc_roc'] = 0.0
        
        # Multi-class metrics for detailed analysis
        metrics.update(self._compute_multi_class_metrics(predictions, true_labels))
        
        # Zero-day specific metrics
        metrics.update(self._compute_zero_day_specific_metrics(predictions, true_labels))
        
        # Store confusion matrix components
        metrics['confusion_matrix_components'] = {
            'true_positives': int(tp),
            'true_negatives': int(tn), 
            'false_positives': int(fp),
            'false_negatives': int(fn)
        }
        
        # Store in history
        self.metrics_history.append(metrics)
        
        return metrics
    
    def _compute_accuracy(self, tp: int, tn: int, fp: int, fn: int) -> float:
        """Equation 15: Accuracy = (TP + TN) / (TP + TN + FP + FN)"""
        denominator = tp + tn + fp + fn
        if denominator == 0:
            return 0.0
        return (tp + tn) / denominator
    
    def _compute_precision(self, tp: int, fp: int) -> float:
        """Equation 16: Precision = TP / (FP + TP)"""
        denominator = fp + tp
        if denominator == 0:
            return 0.0
        return tp / denominator
    
    def _compute_recall(self, tp: int, fn: int) -> float:
        """Equation 17: Recall = TP / (FN + TP)"""
        denominator = fn + tp
        if denominator == 0:
            return 0.0
        return tp / denominator
    
    def _compute_f1_score(self, precision: float, recall: float) -> float:
        """Equation 18: F1-Score = 2 × (Precision × Recall) / (Precision + Recall)"""
        denominator = precision + recall
        if denominator == 0:
            return 0.0
        return 2 * (precision * recall) / denominator
    
    def _compute_fpr(self, fp: int, tn: int) -> float:
        """Equation 19: FPR = FP / (FP + TN)"""
        denominator = fp + tn
        if denominator == 0:
            return 0.0
        return fp / denominator
    
    def _compute_fnr(self, fn: int, tp: int) -> float:
        """Equation 20: FNR = FN / (FN + TP)"""
        denominator = fn + tp
        if denominator == 0:
            return 0.0
        return fn / denominator
    
    def _compute_auc_roc(self, true_labels: np.ndarray, probabilities: np.ndarray) -> float:
        """Equation 21: AUC-ROC = ∫ TPR(FPR) d(FPR)"""
        try:
            # For multi-class, use One-vs-Rest approach
            if len(np.unique(true_labels)) > 2:
                return roc_auc_score(true_labels, probabilities, multi_class='ovr', average='weighted')
            else:
                return roc_auc_score(true_labels, probabilities[:, 1])  # Use positive class
        except:
            return 0.0
    
    def _convert_to_binary_classification(self, predictions: np.ndarray, true_labels: np.ndarray) -> Tuple:
        """Convert to binary classification: Attack (1) vs Normal (0)"""
        # Map: Normal -> 0, Known Attack & Zero-Day -> 1
        binary_predictions = np.where(predictions == 0, 0, 1)  # 0=Normal, 1=Attack
        
        # Convert true labels to binary using label mapping
        binary_labels = np.zeros_like(true_labels)
        for i, label in enumerate(true_labels):
            if self._is_attack_label(label):
                binary_labels[i] = 1
        
        return binary_predictions, binary_labels
    
    def _is_attack_label(self, label: int) -> bool:
        """Check if label corresponds to an attack (known or zero-day)"""
        for category, labels in self.label_mapping.items():
            if label in labels and category in ['known_attack', 'zero_day']:
                return True
        return False
    
    def _compute_multi_class_metrics(self, predictions: np.ndarray, true_labels: np.ndarray) -> Dict:
        """Compute multi-class metrics for detailed analysis"""
        # Per-class precision, recall, f1
        precision, recall, f1, support = precision_recall_fscore_support(
            true_labels, predictions, average=None, labels=[0, 1, 2], zero_division=0
        )
        
        # Weighted averages
        weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
            true_labels, predictions, average='weighted', zero_division=0
        )
        
        # Macro averages  
        macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
            true_labels, predictions, average='macro', zero_division=0
        )
        
        return {
            'multi_class': {
                'per_class': {
                    'normal': {'precision': precision[0], 'recall': recall[0], 'f1': f1[0], 'support': support[0]},
                    'known_attack': {'precision': precision[1], 'recall': recall[1], 'f1': f1[1], 'support': support[1]},
                    'zero_day': {'precision': precision[2], 'recall': recall[2], 'f1': f1[2], 'support': support[2]}
                },
                'weighted_averages': {
                    'precision': weighted_precision,
                    'recall': weighted_recall, 
                    'f1': weighted_f1
                },
                'macro_averages': {
                    'precision': macro_precision,
                    'recall': macro_recall,
                    'f1': macro_f1
                }
            }
        }
    
    def _compute_zero_day_specific_metrics(self, predictions: np.ndarray, true_labels: np.ndarray) -> Dict:
        """Compute zero-day attack specific metrics"""
        # Get zero-day true labels
        zero_day_true_mask = np.zeros_like(true_labels, dtype=bool)
        for i, label in enumerate(true_labels):
            if label in self.label_mapping.get('zero_day', []):
                zero_day_true_mask[i] = True
        
        zero_day_predictions = predictions[zero_day_true_mask]
        zero_day_true = true_labels[zero_day_true_mask]
        
        if len(zero_day_predictions) == 0:
            return {
                'zero_day_metrics': {
                    'detection_rate': 0.0,
                    'false_negative_rate': 0.0,
                    'precision': 0.0,
                    'samples': 0
                }
            }
        
        # Zero-day detection rate (Recall for zero-day class)
        zero_day_detected = zero_day_predictions == 2  # Action 2 = Zero-Day Candidate
        detection_rate = np.mean(zero_day_detected)
        
        # Zero-day precision
        all_zero_day_predictions = predictions == 2
        if np.sum(all_zero_day_predictions) > 0:
            zero_day_precision = np.sum(zero_day_detected) / np.sum(all_zero_day_predictions)
        else:
            zero_day_precision = 0.0
        
        return {
            'zero_day_metrics': {
                'detection_rate': float(detection_rate),
                'false_negative_rate': float(1 - detection_rate),
                'precision': float(zero_day_precision),
                'samples': int(len(zero_day_predictions))
            }
        }
    
    def generate_evaluation_report(self, metrics: Dict, model_name: str = "HPDML") -> str:
        """Generate comprehensive evaluation report following research standards"""
        report = {
            'model_name': model_name,
            'evaluation_timestamp': pd.Timestamp.now().isoformat(),
            'core_metrics': {
                'accuracy': metrics['accuracy'],
                'precision': metrics['precision'], 
                'recall': metrics['recall'],
                'f1_score': metrics['f1_score'],
                'false_positive_rate': metrics['false_positive_rate'],
                'false_negative_rate': metrics['false_negative_rate'],
                'auc_roc': metrics['auc_roc']
            },
            'zero_day_performance': metrics.get('zero_day_metrics', {}),
            'multi_class_breakdown': metrics.get('multi_class', {}),
            'confusion_matrix': metrics.get('confusion_matrix_components', {}),
            'performance_interpretation': self._interpret_performance(metrics)
        }
        
        return json.dumps(report, indent=2)
    
    def _interpret_performance(self, metrics: Dict) -> Dict:
        """Provide performance interpretation based on security context"""
        interpretation = {}
        
        # Overall accuracy interpretation
        acc = metrics['accuracy']
        if acc >= 0.95:
            interpretation['accuracy'] = "Excellent"
        elif acc >= 0.90:
            interpretation['accuracy'] = "Very Good"
        elif acc >= 0.85:
            interpretation['accuracy'] = "Good" 
        elif acc >= 0.80:
            interpretation['accuracy'] = "Acceptable"
        else:
            interpretation['accuracy'] = "Needs Improvement"
        
        # Zero-day detection critical for security
        zero_day_dr = metrics.get('zero_day_metrics', {}).get('detection_rate', 0)
        if zero_day_dr >= 0.90:
            interpretation['zero_day_detection'] = "Highly Effective"
        elif zero_day_dr >= 0.80:
            interpretation['zero_day_detection'] = "Effective"
        elif zero_day_dr >= 0.70:
            interpretation['zero_day_detection'] = "Moderate"
        else:
            interpretation['zero_day_detection'] = "Needs Enhancement"
        
        # False positive rate for operational practicality
        fpr = metrics['false_positive_rate']
        if fpr <= 0.05:
            interpretation['false_positives'] = "Low (Operationally Practical)"
        elif fpr <= 0.10:
            interpretation['false_positives'] = "Moderate (Acceptable)"
        else:
            interpretation['false_positives'] = "High (May Cause Alert Fatigue)"
        
        # AUC interpretation
        auc = metrics['auc_roc']
        if auc >= 0.90:
            interpretation['discrimination'] = "Excellent"
        elif auc >= 0.80:
            interpretation['discrimination'] = "Good"
        elif auc >= 0.70:
            interpretation['discrimination'] = "Fair"
        else:
            interpretation['discrimination'] = "Poor"
        
        return interpretation
    
    def plot_roc_curve(self, true_labels: np.ndarray, probabilities: np.ndarray, 
                      save_path: str = None):
        """Plot ROC curve for AUC visualization"""
        if len(np.unique(true_labels)) <= 2:
            # Binary classification
            fpr, tpr, _ = roc_curve(true_labels, probabilities[:, 1])
            roc_auc = roc_auc_score(true_labels, probabilities[:, 1])
        else:
            # Multi-class - plot each class
            fpr, tpr, roc_auc = {}, {}, {}
            for i, class_name in enumerate(['Normal', 'Known Attack', 'Zero-Day']):
                class_labels = (true_labels == i).astype(int)
                if len(np.unique(class_labels)) > 1:
                    fpr[class_name], tpr[class_name], _ = roc_curve(class_labels, probabilities[:, i])
                    roc_auc[class_name] = roc_auc_score(class_labels, probabilities[:, i])
        
        plt.figure(figsize=(10, 8))
        
        if isinstance(fpr, dict):
            # Multi-class ROC
            for class_name in fpr.keys():
                plt.plot(fpr[class_name], tpr[class_name], 
                        label=f'{class_name} (AUC = {roc_auc[class_name]:.3f})')
        else:
            # Binary ROC
            plt.plot(fpr, tpr, color='darkorange', lw=2, 
                    label=f'ROC curve (AUC = {roc_auc:.3f})')
        
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate (Equation 19)')
        plt.ylabel('True Positive Rate (Recall - Equation 17)')
        plt.title('Receiver Operating Characteristic (ROC) Curve\nEquation 21: AUC = ∫ TPR(FPR) d(FPR)')
        plt.legend(loc="lower right")
        plt.grid(True)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()