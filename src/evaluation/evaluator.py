# save as: src/evaluation/evaluator.py

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, List, Tuple, Optional
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
from dataclasses import dataclass
import json
from pathlib import Path
import time
from tqdm import tqdm

@dataclass
class EvaluationResults:
    """Container for evaluation results."""
    accuracy: float
    precision: float
    recall: float
    f1: float
    auc_roc: float
    confusion_matrix: np.ndarray
    avg_inference_time_ms: float
    total_samples: int
    
    def to_dict(self) -> dict:
        return {
            'accuracy': self.accuracy,
            'precision': self.precision,
            'recall': self.recall,
            'f1': self.f1,
            'auc_roc': self.auc_roc,
            'confusion_matrix': self.confusion_matrix.tolist(),
            'avg_inference_time_ms': self.avg_inference_time_ms,
            'total_samples': self.total_samples
        }
    
    def __str__(self) -> str:
        return f"""
Evaluation Results
{'=' * 40}
Accuracy:  {self.accuracy:.4f} ({self.accuracy*100:.2f}%)
Precision: {self.precision:.4f}
Recall:    {self.recall:.4f}
F1 Score:  {self.f1:.4f}
AUC-ROC:   {self.auc_roc:.4f}

Confusion Matrix:
  Predicted:  Real  Forged
  Actual Real:  {self.confusion_matrix[0][0]:5d}  {self.confusion_matrix[0][1]:5d}
  Actual Forged:{self.confusion_matrix[1][0]:5d}  {self.confusion_matrix[1][1]:5d}

Inference Performance:
  Avg Time: {self.avg_inference_time_ms:.2f} ms/image
  Total Samples: {self.total_samples}
{'=' * 40}
"""


class ModelEvaluator:
    """
    Comprehensive model evaluator for forgery detection.
    """
    
    def __init__(
        self,
        model: nn.Module,
        device: str = 'cpu',
        num_threads: int = 4
    ):
        self.model = model
        self.device = torch.device(device)
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # CPU optimization
        torch.set_num_threads(num_threads)
    
    @torch.no_grad()
    def evaluate(
        self,
        data_loader: DataLoader,
        verbose: bool = True
    ) -> EvaluationResults:
        """
        Evaluate model on a dataset.
        
        Args:
            data_loader: DataLoader with test data
            verbose: Print progress
            
        Returns:
            EvaluationResults with all metrics
        """
        all_predictions = []
        all_labels = []
        all_probabilities = []
        inference_times = []
        
        iterator = tqdm(data_loader, desc="Evaluating") if verbose else data_loader
        
        for images, labels in iterator:
            images = images.to(self.device)
            
            # Time inference
            start_time = time.perf_counter()
            outputs = self.model(images)
            end_time = time.perf_counter()
            
            # Calculate per-image time
            batch_time = (end_time - start_time) * 1000  # ms
            inference_times.extend([batch_time / len(images)] * len(images))
            
            # Get predictions
            probabilities = torch.softmax(outputs, dim=1)
            _, predictions = outputs.max(1)
            
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probabilities.extend(probabilities[:, 1].cpu().numpy())  # Prob of forged
        
        # Convert to numpy
        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)
        all_probabilities = np.array(all_probabilities)
        
        # Calculate metrics
        results = EvaluationResults(
            accuracy=accuracy_score(all_labels, all_predictions),
            precision=precision_score(all_labels, all_predictions, zero_division=0),
            recall=recall_score(all_labels, all_predictions, zero_division=0),
            f1=f1_score(all_labels, all_predictions, zero_division=0),
            auc_roc=roc_auc_score(all_labels, all_probabilities) if len(np.unique(all_labels)) > 1 else 0.0,
            confusion_matrix=confusion_matrix(all_labels, all_predictions),
            avg_inference_time_ms=np.mean(inference_times),
            total_samples=len(all_labels)
        )
        
        return results
    
    @torch.no_grad()
    def predict_single(
        self,
        image: torch.Tensor
    ) -> Tuple[int, float, float]:
        """
        Predict on a single image.
        
        Args:
            image: Preprocessed image tensor (C, H, W)
            
        Returns:
            Tuple of (prediction, confidence, inference_time_ms)
        """
        if image.dim() == 3:
            image = image.unsqueeze(0)
        
        image = image.to(self.device)
        
        start_time = time.perf_counter()
        output = self.model(image)
        end_time = time.perf_counter()
        
        inference_time = (end_time - start_time) * 1000
        
        probabilities = torch.softmax(output, dim=1)
        prediction = output.argmax(dim=1).item()
        confidence = probabilities[0, prediction].item()
        
        return prediction, confidence, inference_time
    
    def get_classification_report(
        self,
        data_loader: DataLoader
    ) -> str:
        """Get detailed classification report."""
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in data_loader:
                images = images.to(self.device)
                outputs = self.model(images)
                _, predictions = outputs.max(1)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.numpy())
        
        return classification_report(
            all_labels,
            all_predictions,
            target_names=['Real', 'Forged']
        )


def evaluate_model(
    model: nn.Module,
    test_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    save_results: bool = True,
    results_path: str = "results/evaluation_results.json"
) -> EvaluationResults:
    """
    Convenience function to evaluate a model.
    """
    from src.preprocessing.train_data_loader import ForgeryTrainingDataset
    from torch.utils.data import DataLoader
    
    # Create test dataset
    test_dataset = ForgeryTrainingDataset(
        data_dir=test_dir,
        augment=False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )
    
    # Evaluate
    evaluator = ModelEvaluator(model)
    results = evaluator.evaluate(test_loader)
    
    # Save results
    if save_results:
        Path(results_path).parent.mkdir(parents=True, exist_ok=True)
        with open(results_path, 'w') as f:
            json.dump(results.to_dict(), f, indent=2)
        print(f"\n📊 Results saved to {results_path}")
    
    return results


if __name__ == "__main__":
    # Test evaluation
    from src.inference.model_factory import create_model
    
    model = create_model(architecture="mobilenetv3_small")
    
    # Create dummy test data
    from src.data.dataset_downloader import DatasetManager
    manager = DatasetManager()
    
    print("Note: Using untrained model - expect ~50% accuracy")