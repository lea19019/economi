"""
Downstream validation tasks for embeddings and sparse features.

Tests if learned representations capture meaningful economic structure:
1. Linear probe: classify MCAP clusters from embeddings

Usage:
    from economi.analyzers import LinearProbe
    
    # test cluster classification
    probe = LinearProbe(embeddings, labels, device)
    accuracy = probe.train_and_evaluate()
    
"""

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from economi.utils import CfgNode as CN


class LinearProbe:
    """
    Linear classifier for cluster classification from embeddings.
    
    Tests if embeddings naturally separate by MCAP cluster (low/medium/high).
    Target: >75% accuracy indicates embeddings capture financial development.
    """
    
    @staticmethod
    def get_default_config():
        C = CN()
        C.n_classes = 3         # low/medium/high MCAP
        C.hidden_dim = 128      # embedding dimension
        C.batch_size = 64
        C.learning_rate = 1e-3
        C.epochs = 100
        C.weight_decay = 1e-4
        return C
    
    def __init__(self, embeddings, labels, device, config=None):
        """
        Args:
            embeddings: (n_samples, hidden_dim) numpy array or tensor
            labels: (n_samples,) cluster labels (0=low, 1=medium, 2=high MCAP)
            device: torch device
            config: optional config
        """
        self.config = config if config else self.get_default_config()
        self.device = device
        
        # convert to tensors if needed
        if isinstance(embeddings, np.ndarray):
            embeddings = torch.from_numpy(embeddings).float()
        if isinstance(labels, np.ndarray):
            labels = torch.from_numpy(labels).long()
        
        # split into train/val/test (70/15/15)
        X_temp, X_test, y_temp, y_test = train_test_split(
            embeddings, labels, test_size=0.15, random_state=42, stratify=labels
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=0.176, random_state=42, stratify=y_temp  # 0.176 * 0.85 ≈ 0.15
        )
        
        self.train_dataset = TensorDataset(X_train, y_train)
        self.val_dataset = TensorDataset(X_val, y_val)
        self.test_dataset = TensorDataset(X_test, y_test)
        
        # create simple linear classifier
        self.model = nn.Linear(self.config.hidden_dim, self.config.n_classes).to(device)
        
        # optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay
        )
        
        # loss function
        self.criterion = nn.CrossEntropyLoss()
        
        print(f"Linear probe initialized:")
        print(f"  Train: {len(self.train_dataset)} samples")
        print(f"  Val:   {len(self.val_dataset)} samples")
        print(f"  Test:  {len(self.test_dataset)} samples")
    
    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        loader = DataLoader(
            self.train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True
        )
        
        total_loss = 0
        correct = 0
        total = 0
        
        for X, y in loader:
            X, y = X.to(self.device), y.to(self.device)
            
            # forward
            logits = self.model(X)
            loss = self.criterion(logits, y)
            
            # backward
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # metrics
            total_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += len(y)
        
        return total_loss / len(loader), correct / total
    
    def evaluate(self, dataset):
        """Evaluate on given dataset."""
        self.model.eval()
        loader = DataLoader(dataset, batch_size=self.config.batch_size)
        
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for X, y in loader:
                X = X.to(self.device)
                logits = self.model(X)
                preds = logits.argmax(dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(y.numpy())
        
        accuracy = accuracy_score(all_labels, all_preds)
        return accuracy, all_preds, all_labels
    
    def train_and_evaluate(self, verbose=True):
        """
        Train probe and return test accuracy.
        
        Returns:
            results: dict with test_accuracy, confusion_matrix, etc.
        """
        best_val_acc = 0
        best_model_state = None
        
        for epoch in range(self.config.epochs):
            train_loss, train_acc = self.train_epoch()
            val_acc, _, _ = self.evaluate(self.val_dataset)
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_state = self.model.state_dict().copy()
            
            if verbose and (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{self.config.epochs}: "
                      f"train_loss={train_loss:.4f}, train_acc={train_acc:.3f}, "
                      f"val_acc={val_acc:.3f}")
        
        # load best model and evaluate on test set
        self.model.load_state_dict(best_model_state)
        test_acc, test_preds, test_labels = self.evaluate(self.test_dataset)
        
        # compute confusion matrix
        cm = confusion_matrix(test_labels, test_preds)
        
        # classification report
        report = classification_report(
            test_labels, test_preds,
            target_names=['low_mcap', 'medium_mcap', 'high_mcap'],
            output_dict=True
        )
        
        results = {
            'test_accuracy': test_acc,
            'val_accuracy': best_val_acc,
            'confusion_matrix': cm,
            'classification_report': report,
        }
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"LINEAR PROBE RESULTS")
            print(f"{'='*60}")
            print(f"Test Accuracy: {test_acc:.3f}")
            print(f"Val Accuracy:  {best_val_acc:.3f}")
            print(f"\nConfusion Matrix:")
            print(cm)
            print(f"\nPer-class F1 scores:")
            for label in ['low_mcap', 'medium_mcap', 'high_mcap']:
                f1 = report[label]['f1-score']
                print(f"  {label}: {f1:.3f}")
        
        return results

