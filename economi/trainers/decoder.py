"""
Train Decoder for forecasting using sparse features.

Loads trained encoder + SAE, extracts sparse features, trains decoder
to predict year 5 from years 1-4 + sparse features.

Usage:
    python src/training/decoder_v2.py
    python src/training/decoder_v2.py --trainer.batch_size=64
"""

import time
import torch

from economi.models import Encoder
from economi.models import SparseAutoencoder
from economi.models import Decoder
from economi.data import EconomicWindowDataset
from economi.utils import CfgNode as CN



class DecoderTrainer:
    """Trainer for economic decoder"""
        
    @staticmethod
    def get_default_config():
        """Default configuration for decoder training"""
        C = CN()
        
        # system
        C.system = CN()
        C.system.seed = 3407
        C.system.work_dir = './out/decoder'
        C.system.device = 'auto'
        C.system.encoder_checkpoint = './out/contrastive/encoder_best.pt'
        C.system.sae_checkpoint = './out/sae/sae_best.pt'
        
        # data
        C.data = EconomicWindowDataset.get_default_config()
        C.data.augment = False
        C.data.train_path = 'data/processed/train.csv'
        C.data.val_path = 'data/processed/val.csv'
        
        # encoder (must match trained)
        C.encoder = Encoder.get_default_config()
        
        # SAE (must match trained)
        C.sae = SparseAutoencoder.get_default_config()
        
        # decoder model
        C.model = Decoder.get_default_config()
        
        # trainer
        C.trainer = CN()
        C.trainer.batch_size = 32
        C.trainer.learning_rate = 3e-4
        C.trainer.betas = (0.9, 0.95)
        C.trainer.weight_decay = 0.1
        C.trainer.grad_norm_clip = 1.0
        C.trainer.max_iters = 5000
        C.trainer.eval_interval = 250
        C.trainer.log_interval = 10
        
        return C
    
    def __init__(self, config, model, train_features, train_windows, 
                 val_features, val_windows):
        self.config = config
        self.model = model
        self.train_features = torch.FloatTensor(train_features)
        self.train_windows = torch.FloatTensor(train_windows)
        self.val_features = torch.FloatTensor(val_features)
        self.val_windows = torch.FloatTensor(val_windows)
        self.callbacks = {}
        
        # device
        if config.system.device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = config.system.device
        
        self.model = self.model.to(self.device)
        self.train_features = self.train_features.to(self.device)
        self.train_windows = self.train_windows.to(self.device)
        self.val_features = self.val_features.to(self.device)
        self.val_windows = self.val_windows.to(self.device)
        
        print(f"running on device: {self.device}")
        print(f"train samples: {len(self.train_features)}")
        print(f"val samples: {len(self.val_features)}")
        
        # optimizer (same pattern as encoder)
        self.optimizer = self.configure_optimizers()
        
        # loss
        self.criterion = torch.nn.MSELoss()
        
        # state
        self.iter_num = 0
        self.iter_time = 0.0
        self.iter_dt = 0.0
        self.loss = None
    
    def configure_optimizers(self):
        """Separate decay/no_decay parameters"""
        config = self.config.trainer
        
        decay = set()
        no_decay = set()
        
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if 'bias' in name or 'norm' in name or 'pos_encoding' in name:
                no_decay.add(name)
            else:
                decay.add(name)
        
        param_dict = {name: param for name, param in self.model.named_parameters()}
        optim_groups = [
            {"params": [param_dict[name] for name in sorted(decay)], 
             "weight_decay": config.weight_decay},
            {"params": [param_dict[name] for name in sorted(no_decay)], 
             "weight_decay": 0.0},
        ]
        
        return torch.optim.AdamW(
            optim_groups,
            lr=config.learning_rate,
            betas=config.betas
        )
    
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
        
        n_train = len(self.train_features)
        batch_size = config.trainer.batch_size
        
        print(f"starting decoder training for {config.trainer.max_iters} iterations")
        print(f"batch size: {batch_size}")
        print()
        
        while self.iter_num < config.trainer.max_iters:
            
            # sample random batch
            idx = torch.randint(0, n_train, (batch_size,))
            batch_features = self.train_features[idx]
            batch_windows = self.train_windows[idx]
            
            # prepare input/target
            # input: years 1-4, target: years 2-5 (shift by 1)
            historical = batch_windows[:, :4, :]  # (batch, 4, 11)
            target = batch_windows[:, 1:5, :]     # (batch, 4, 11)
            
            # forward pass
            predictions = model(historical, batch_features)
            
            # loss
            self.loss = self.criterion(predictions, target)
            
            # backward
            model.zero_grad(set_to_none=True)
            self.loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                config.trainer.grad_norm_clip
            )
            self.optimizer.step()
            
            # callback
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
        
        historical = self.val_windows[:, :4, :]
        target = self.val_windows[:, 1:5, :]
        
        predictions = self.model(historical, self.val_features)
        mse = self.criterion(predictions, target).item()
        
        # R² score
        ss_res = ((target - predictions) ** 2).sum().item()
        ss_tot = ((target - target.mean()) ** 2).sum().item()
        r2 = 1 - (ss_res / ss_tot)
        
        self.model.train()
        
        return {'val_mse': mse, 'val_r2': r2}

