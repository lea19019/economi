import os
import sys
import torch
import numpy as np
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from economi.data import EconomicWindowDataset
from economi.models import Encoder
from economi.models import SparseAutoencoder
from economi.models.decoder import Decoder
from economi.trainers.decoder import DecoderTrainer
from economi.utils import set_seed, setup_logging

def prepare_data(encoder, sae, dataset, device):
    """
    Extract embeddings, sparse features, and windows.
    
    Returns:
        embeddings: (n, 128)
        sparse_features: (n, 512)
        windows: (n, 5, 11)
        metadata: list of dicts
    """
    loader = DataLoader(dataset, batch_size=100, shuffle=False, num_workers=0)
    
    embeddings_list = []
    features_list = []
    windows_list = []
    metadata_list = []
    
    encoder.eval()
    sae.eval()
    
    with torch.no_grad():
        for window, _, meta in loader:
            window = window.to(device)
            
            # get embedding
            embedding, _ = encoder(window)
            
            # get sparse features
            sparse_features = sae.encode(embedding)
            
            embeddings_list.append(embedding.cpu().numpy())
            features_list.append(sparse_features.cpu().numpy())
            windows_list.append(window.cpu().numpy())
            
            metadata_list.extend([{
                'window_id': meta['window_id'][i].item(),
                'country': meta['country'][i],
                'cluster': meta['cluster'][i],
            } for i in range(len(meta['country']))])
    
    embeddings = np.vstack(embeddings_list)
    sparse_features = np.vstack(features_list)
    windows = np.vstack(windows_list)
    
    return embeddings, sparse_features, windows, metadata_list


if __name__ == '__main__':
    
    # config
    config = Decoder.get_default_config()
    config.merge_from_args(sys.argv[1:])
    print(config)
    print()
    setup_logging(config)
    set_seed(config.system.seed)
    
    # device
    if config.system.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = config.system.device
    
    # load encoder
    print("loading trained encoder...")
    encoder = Encoder(config.encoder)
    checkpoint = torch.load(config.system.encoder_checkpoint, map_location=device)
    encoder.load_state_dict(checkpoint['model_state_dict'])
    encoder = encoder.to(device)
    encoder.eval()
    print(f"  loaded from {config.system.encoder_checkpoint}")
    
    # load SAE
    print("loading trained SAE...")
    sae = SparseAutoencoder(config.sae)
    checkpoint = torch.load(config.system.sae_checkpoint, map_location=device)
    sae.load_state_dict(checkpoint['model_state_dict'])
    sae = sae.to(device)
    sae.eval()
    print(f"  loaded from {config.system.sae_checkpoint}")
    print()
    
    # load datasets
    print("loading datasets...")
    config_no_aug = EconomicWindowDataset.get_default_config()
    config_no_aug.augment = False
    
    train_dataset = EconomicWindowDataset(config_no_aug, config.data.train_path)
    val_dataset = EconomicWindowDataset(config_no_aug, config.data.val_path)
    print()
    
    # prepare data
    print("extracting embeddings and sparse features...")
    _, train_features, train_windows, _ = prepare_data(encoder, sae, train_dataset, device)
    _, val_features, val_windows, _ = prepare_data(encoder, sae, val_dataset, device)
    
    print(f"train: {train_features.shape}, {train_windows.shape}")
    print(f"val: {val_features.shape}, {val_windows.shape}")
    print()
    
    # create decoder
    print("creating decoder...")
    decoder = Decoder(config.model)
    print()
    
    # create trainer
    trainer = DecoderTrainer(
        config, decoder,
        train_features, train_windows,
        val_features, val_windows
    )
    
    # callback
    best_val_r2 = -float('inf')
    
    def batch_end_callback(trainer):
        global best_val_r2
        
        # logging
        if trainer.iter_num % config.trainer.log_interval == 0:
            print(f"iter {trainer.iter_num:5d} | "
                  f"loss {trainer.loss.item():.6f} | "
                  f"dt {trainer.iter_dt*1000:.2f}ms")
        
        # evaluation
        if trainer.iter_num % config.trainer.eval_interval == 0:
            print(f"\n{'='*60}")
            print(f"evaluating at iteration {trainer.iter_num}...")
            
            metrics = trainer.evaluate()
            
            print(f"validation metrics:")
            print(f"  MSE: {metrics['val_mse']:.6f}")
            print(f"  R²:  {metrics['val_r2']:.4f}")
            
            # save best
            if metrics['val_r2'] > best_val_r2:
                best_val_r2 = metrics['val_r2']
                ckpt_path = os.path.join(config.system.work_dir, "decoder_best.pt")
                print(f"  new best! saving to {ckpt_path}")
                torch.save({
                    'iter': trainer.iter_num,
                    'model_state_dict': decoder.state_dict(),
                    'metrics': metrics,
                    'config': config.to_dict(),
                }, ckpt_path)
            
            print(f"{'='*60}\n")
    
    trainer.set_callback('on_batch_end', batch_end_callback)
    
    # run
    trainer.run()
    
    print(f"\ntraining finished!")
    print(f"best validation R²: {best_val_r2:.4f}")

