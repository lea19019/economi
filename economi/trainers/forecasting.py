# economi/trainers/forecasting.py (new file)

import time
import torch
import numpy as np
from torch.utils.data import DataLoader
import torch.nn as nn

from economi.utils import CfgNode as CN


class ForecastingTrainer:
    """Train encoder + decoder for year-5 forecasting"""
    
    @staticmethod
    def get_default_config():
        C = CN()
        
        # system
        C.system = CN()
        C.system.seed = 3407
        C.system.work_dir = './out/forecasting'
        C.system.device = 'auto'
        
        # trainer
        C.trainer = CN()
        C.trainer.batch_size = 32
        C.trainer.num_workers = 4
        C.trainer.learning_rate = 3e-4
        C.trainer.weight_decay = 0.1
        C.trainer.grad_norm_clip = 1.0
        C.trainer.max_iters = 5000
        C.trainer.eval_interval = 500
        C.trainer.log_interval = 100
        
        return C
    
    def __init__(self, config, encoder, decoder, train_dataset, val_dataset):
        self.config = config
        self.encoder = encoder
        self.decoder = decoder
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        
        # device
        if config.system.device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = config.system.device
        
        self.encoder = self.encoder.to(self.device)
        self.decoder = self.decoder.to(self.device)
        print(f"Running on device: {self.device}")
        
        # loss
        self.criterion = nn.MSELoss()
        
        # optimizer for both models
        params = list(self.encoder.parameters()) + list(self.decoder.parameters())
        self.optimizer = torch.optim.AdamW(
            params,
            lr=config.trainer.learning_rate,
            weight_decay=config.trainer.weight_decay
        )
        
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=config.trainer.batch_size,
            shuffle=False,
            num_workers=0
        )
        
        self.train_loader = DataLoader(
            train_dataset,
            sampler=torch.utils.data.RandomSampler(
                train_dataset, 
                replacement=True, 
                num_samples=int(1e10)
            ),
            batch_size=config.trainer.batch_size,
            num_workers=config.trainer.num_workers,
            pin_memory=True,
            drop_last=True,
        )


        self.iter_num = 0
        self.loss = None
    
    def run(self):
        """Main training loop"""
        self.encoder.train()
        self.decoder.train()
        
        print(f"\nStarting forecasting training for {self.config.trainer.max_iters} iterations")
        print(f"Task: Predict year 5 from years 1-4")
        print(f"Batch size: {self.config.trainer.batch_size}")
        print(f"Learning rate: {self.config.trainer.learning_rate}\n")
        
        train_losses = []
        val_losses = []
        
        data_iter = iter(self.train_loader)
        
        # Before the training loop starts
        iter_times = []
        
        while self.iter_num <= self.config.trainer.max_iters:
            # Get batch
            try:
                input_window, target, _ = next(data_iter)
            except StopIteration:
                data_iter = iter(self.train_loader)
                input_window, target, _ = next(data_iter)
            
            # Move to device
            input_window = input_window.to(self.device)  # (batch, 4, 11)
            target = target.to(self.device)              # (batch, 11)
            
            # Forward pass
            embeddings = self.encoder(input_window)
            predictions = self.decoder(embeddings)
            
            # Compute loss
            self.loss = self.criterion(predictions, target)
            
            # Backward pass
            self.optimizer.zero_grad()
            self.loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.encoder.parameters()) + list(self.decoder.parameters()),
                self.config.trainer.grad_norm_clip
            )
            self.optimizer.step()
            
            train_losses.append(self.loss.item())
            
            # Validation
            if self.iter_num % self.config.trainer.eval_interval == 0:
                val_loss = self.evaluate()
                val_losses.append(val_loss)
                print(f"[EVAL] iter {self.iter_num}: val_loss {val_loss:.5f}")
                self.encoder.train()
                self.decoder.train()
            
            # Logging
            if self.iter_num % self.config.trainer.log_interval == 0:
                avg_train = np.mean(train_losses[-500:]) if len(train_losses) >= 500 else np.mean(train_losses)
                print(f"iter {self.iter_num}: train_loss {self.loss.item():.5f} | avg_500 {avg_train:.5f}")
            
            self.iter_num += 1
        
        print("\n=== Training Complete! ===")
        print(f"Final train loss: {train_losses[-1]:.5f}")
        if val_losses:
            print(f"Final val loss: {val_losses[-1]:.5f}")
            print(f"Best val loss: {min(val_losses):.5f}")
        
        return train_losses, val_losses
    
    @torch.no_grad()
    def evaluate(self):
        """Evaluate on validation set"""
        self.encoder.eval()
        self.decoder.eval()
        
        losses = []
        for batch in self.val_loader:
            input_window, target, _ = batch
            input_window = input_window.to(self.device)
            target = target.to(self.device)
            
            embeddings = self.encoder(input_window)
            predictions = self.decoder(embeddings)
            loss = self.criterion(predictions, target)
            losses.append(loss.item())
        
        return np.mean(losses)