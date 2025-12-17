"""
Train Economic Encoder with Contrastive Learning (NT-Xent Loss).

Full production training script following minGPT patterns:
- Hierarchical configuration with get_config()
- Proper trainer class with optimizer configuration
- Callback pattern for evaluation and checkpointing
- Linear probe validation
- Command-line overrides

Usage:
    python economi/training/contrastive_v2.py
    python economi/training/contrastive_v2.py --trainer.batch_size=64 --trainer.max_iters=10000
"""

import time
import torch
from torch.utils.data import DataLoader

from economi.models.encoder import Encoder
from economi.models.losses import NTXentLoss
from economi.data.dataset import EconomicWindowDataset
from economi.utils import CfgNode as CN


class ContrastiveTrainer:
    """
    Trainer for contrastive learning with NT-Xent loss.
    Follows minGPT's trainer pattern.
    """
    @staticmethod
    def get_default_config():
        """
        Default configuration for contrastive encoder training.
        Override via command line: --model.d_model=256 --trainer.learning_rate=1e-3
        """
        C = CN()
        
        # system
        C.system = CN()
        C.system.seed = 3407
        C.system.work_dir = './out/contrastive'
        C.system.device = 'auto'  # 'auto', 'cpu', 'cuda', 'mps'
        
        # data
        C.data = EconomicWindowDataset.get_default_config()
        C.data.train_path = 'data/processed/train.csv'
        C.data.val_path = 'data/processed/val.csv'
        
        # model
        C.model = Encoder.get_default_config()
        
        # loss
        C.loss = NTXentLoss.get_default_config()
        
        # trainer
        C.trainer = CN()
        C.trainer.batch_size = 32
        C.trainer.num_workers = 4
        C.trainer.learning_rate = 3e-4
        C.trainer.betas = (0.9, 0.95)
        C.trainer.weight_decay = 0.1
        C.trainer.grad_norm_clip = 1.0
        C.trainer.max_iters = 3000
        C.trainer.eval_interval = 500   # evaluate every N iterations
        C.trainer.log_interval = 10     # log every N iterations
        
        return C
    def __init__(self, config, model, train_dataset, val_dataset):
        self.config = config
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.callbacks = {}
        
        # determine device
        if config.system.device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = config.system.device
        
        self.model = self.model.to(self.device)
        print(f"running on device: {self.device}")
        
        # loss function
        self.criterion = NTXentLoss(config.loss)
        
        # optimizer
        self.optimizer = self.configure_optimizers()
        
        # dataloader with infinite sampling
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
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=config.trainer.batch_size,  # or however many you want
            shuffle=False,  # no need to shuffle validation data
            num_workers=0   # keep simple for validation
        )
        
        # training state
        self.iter_num = 0
        self.iter_time = 0.0
        self.iter_dt = 0.0
        self.loss = None
    
    def configure_optimizers(self):
        """
        Separate parameters into decay and no_decay groups.
        Apply weight decay only to weights (not biases/layernorms).
        """
        config = self.config.trainer
        
        # separate parameters
        decay = set()
        no_decay = set()
        
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            
            # no weight decay on biases and normalization layers
            if 'bias' in name or 'norm' in name or 'pos_encoding' in name:
                no_decay.add(name)
            else:
                decay.add(name)
        
        # validate that we got everything
        param_dict = {name: param for name, param in self.model.named_parameters()}
        assert len(param_dict.keys() - (decay | no_decay)) == 0, "some parameters not categorized"
        
        # create optimizer groups
        optim_groups = [
            {"params": [param_dict[name] for name in sorted(decay)], 
             "weight_decay": config.weight_decay},
            {"params": [param_dict[name] for name in sorted(no_decay)], 
             "weight_decay": 0.0},
        ]
        
        optimizer = torch.optim.AdamW(
            optim_groups,
            lr=config.learning_rate,
            betas=config.betas
        )
        
        return optimizer
    
    def set_callback(self, event, callback):
        """Register callback function"""
        self.callbacks[event] = callback
    
    def trigger_callback(self, event):
        """Trigger callback if registered"""
        if event in self.callbacks:
            self.callbacks[event](self)
    
    def run(self):
        """Main training loop"""
        model, config = self.model, self.config
        
        model.train()
        self.iter_num = 0
        self.iter_time = time.time()
        data_iter = iter(self.train_loader)
        
        print(f"starting training for {config.trainer.max_iters} iterations")
        print(f"batch size: {config.trainer.batch_size}")
        print(f"learning rate: {config.trainer.learning_rate}")
        print(f"temperature: {config.loss.temperature}")
        print()
        
        while self.iter_num < config.trainer.max_iters:
            
            # fetch next batch
            try:
                window1, window2, _ = next(data_iter)
            except StopIteration:
                data_iter = iter(self.train_loader)
                window1, window2, _ = next(data_iter)
            
            # move to device
            window1 = window1.to(self.device)
            window2 = window2.to(self.device)
            
            # forward pass
            _, proj1 = model(window1)
            _, proj2 = model(window2)
            
            # compute loss
            self.loss = self.criterion(proj1, proj2)
            
            # backward pass
            model.zero_grad(set_to_none=True)
            self.loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 
                config.trainer.grad_norm_clip
            )
            self.optimizer.step()
            
            # trigger callback
            self.trigger_callback('on_batch_end')
            
            # timing
            self.iter_num += 1
            tnow = time.time()
            self.iter_dt = tnow - self.iter_time
            self.iter_time = tnow
            
            # termination
            if self.iter_num >= config.trainer.max_iters:
                break
        
        print("training complete!")

