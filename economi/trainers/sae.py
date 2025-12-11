"""
Train Sparse Autoencoder on frozen encoder embeddings.

Extracts embeddings from trained encoder, then trains SAE to decompose them
into sparse, interpretable features.

Usage:
    python src/training/sae_v2.py
    python src/training/sae_v2.py --trainer.l1_coeff=1e-2 --model.hidden_dim=1024
"""

import time
import torch

from economi.models import Encoder
from economi.models import SparseAutoencoder
from economi.data import EconomicWindowDataset
from economi.utils import CfgNode as CN


class SAETrainer:
    """Trainer for Sparse Autoencoder"""
    
    @staticmethod
    def get_default_config():
        """Default configuration for SAE training"""
        C = CN()
        
        # system
        C.system = CN()
        C.system.seed = 3407
        C.system.work_dir = './out/sae'
        C.system.device = 'auto'
        C.system.encoder_checkpoint = './out/contrastive/encoder_best.pt'
        
        # data (for extracting embeddings)
        C.data = EconomicWindowDataset.get_default_config()
        C.data.augment = False  # no augmentation when extracting embeddings
        C.data.train_path = 'data/processed/train.csv'
        C.data.val_path = 'data/processed/val.csv'
        
        # encoder config (must match trained encoder)
        C.encoder = Encoder.get_default_config()
        
        # SAE model
        C.model = SparseAutoencoder.get_default_config()
        C.model.hidden_dim = 512  # 4x expansion from 128
        
        # trainer
        C.trainer = CN()
        C.trainer.batch_size = 128
        C.trainer.learning_rate = 3e-4
        C.trainer.betas = (0.9, 0.999)
        C.trainer.weight_decay = 0.01
        C.trainer.max_iters = 10000
        C.trainer.eval_interval = 500
        C.trainer.log_interval = 10
        
        return C
    
    def __init__(self, config, model, train_embeddings, val_embeddings):
        self.config = config
        self.model = model
        self.train_embeddings = torch.FloatTensor(train_embeddings)
        self.val_embeddings = torch.FloatTensor(val_embeddings)
        self.callbacks = {}
        
        # device
        if config.system.device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = config.system.device
        
        self.model = self.model.to(self.device)
        self.train_embeddings = self.train_embeddings.to(self.device)
        self.val_embeddings = self.val_embeddings.to(self.device)
        
        print(f"running on device: {self.device}")
        print(f"train embeddings: {self.train_embeddings.shape}")
        print(f"val embeddings: {self.val_embeddings.shape}")
        
        # optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.trainer.learning_rate,
            betas=config.trainer.betas,
            weight_decay=config.trainer.weight_decay
        )
        
        # training state
        self.iter_num = 0
        self.iter_time = 0.0
        self.iter_dt = 0.0
        self.loss_dict = None
    
    def set_callback(self, event, callback):
        self.callbacks[event] = callback
    
    def trigger_callback(self, event):
        if event in self.callbacks:
            self.callbacks[event](self)
    
    def run(self):
        """Main training loop"""
        model, config = self.model, self.config
        
        model.train()
        self.iter_num = 0
        self.iter_time = time.time()
        
        n_train = len(self.train_embeddings)
        batch_size = config.trainer.batch_size
        
        print(f"starting SAE training for {config.trainer.max_iters} iterations")
        print(f"batch size: {batch_size}")
        print()
        
        while self.iter_num < config.trainer.max_iters:
            
            # sample random batch
            idx = torch.randint(0, n_train, (batch_size,))
            batch = self.train_embeddings[idx]
            
            # forward pass
            reconstruction, features, self.loss_dict = model(batch)
            loss = self.loss_dict['total']
            
            # backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            self.optimizer.step()
            
            # trigger callback
            self.trigger_callback('on_batch_end')
            
            # timing
            self.iter_num += 1
            tnow = time.time()
            self.iter_dt = tnow - self.iter_time
            self.iter_time = tnow
            
            if self.iter_num >= config.trainer.max_iters:
                break
        
        print("training complete!")
    
    @torch.no_grad()
    def evaluate(self):
        """Evaluate on validation set"""
        self.model.eval()
        
        # compute metrics on full validation set
        reconstruction, features, loss_dict = self.model(self.val_embeddings)
        
        # additional metrics
        feature_importance, feature_frequency = self.model.get_feature_importance(
            self.val_embeddings
        )
        
        dead_features = (feature_frequency == 0).sum().item()
        pct_dead = 100 * dead_features / self.config.model.hidden_dim
        
        self.model.train()
        
        return {
            'val_loss': loss_dict['total'].item(),
            'val_recon': loss_dict['recon'],
            'val_l1': loss_dict['l1'],
            'val_sparsity': loss_dict['l0_sparsity'],
            'dead_features': pct_dead,
        }

