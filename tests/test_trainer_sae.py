import os
import sys
import torch
import numpy as np
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from economi.models import Encoder
from economi.models import SparseAutoencoder
from economi.data import EconomicWindowDataset
from economi.trainers.sae import SAETrainer
from economi.utils import set_seed, setup_logging

def extract_embeddings(encoder, dataset, device, batch_size=100):
    """
    Extract embeddings from frozen encoder.
    
    Args:
        encoder: trained EconomicEncoder
        dataset: EconomicWindowDataset
        device: torch device
        batch_size: batch size for extraction
    
    Returns:
        embeddings: (n_samples, d_model) numpy array
        metadata: list of dicts with window info
    """
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False
    )
    
    embeddings_list = []
    metadata_list = []
    
    encoder.eval()
    with torch.no_grad():
        for window, _, meta in loader:
            window = window.to(device)
            embedding, _ = encoder(window)
            embeddings_list.append(embedding.cpu().numpy())
            metadata_list.extend([{
                'window_id': meta['window_id'][i].item(),
                'country': meta['country'][i],
                'cluster': meta['cluster'][i],
                'start_year': meta['start_year'][i].item(),
                'end_year': meta['end_year'][i].item(),
            } for i in range(len(meta['country']))])
    
    embeddings = np.vstack(embeddings_list)
    
    return embeddings, metadata_list


if __name__ == '__main__':
    
    # config
    config = SparseAutoencoder.get_default_config()
    config.merge_from_args(sys.argv[1:])
    print(config)
    print()
    setup_logging(config)
    set_seed(config.system.seed)
    
    # determine device
    if config.system.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = config.system.device
    
    # load trained encoder
    print("loading trained encoder...")
    encoder = Encoder(config.encoder)
    
    checkpoint = torch.load(config.system.encoder_checkpoint, map_location=device)
    encoder.load_state_dict(checkpoint['model_state_dict'])
    encoder = encoder.to(device)
    encoder.eval()
    
    print(f"loaded encoder from {config.system.encoder_checkpoint}")
    print(f"  validation accuracy: {checkpoint.get('val_accuracy', 'N/A')}")
    print()
    
    # load datasets
    print("loading datasets...")
    config_no_aug = EconomicWindowDataset.get_default_config()
    config_no_aug.augment = False  # no augmentation for embedding extraction
    
    train_dataset = EconomicWindowDataset(config_no_aug, config.data.train_path)
    val_dataset = EconomicWindowDataset(config_no_aug, config.data.val_path)
    print()
    
    # extract embeddings
    print("extracting embeddings...")
    train_embeddings, train_metadata = extract_embeddings(encoder, train_dataset, device)
    val_embeddings, val_metadata = extract_embeddings(encoder, val_dataset, device)
    
    print(f"train embeddings: {train_embeddings.shape}")
    print(f"val embeddings: {val_embeddings.shape}")
    print()
    
    # create SAE
    print("creating SAE...")
    sae = SparseAutoencoder(config.model)
    print()
    
    # create trainer
    trainer = SAETrainer(config, sae, train_embeddings, val_embeddings)
    
    # callback
    best_val_loss = float('inf')
    
    def batch_end_callback(trainer):
        global best_val_loss
        
        # logging
        if trainer.iter_num % config.trainer.log_interval == 0:
            ld = trainer.loss_dict
            print(f"iter {trainer.iter_num:5d} | "
                  f"loss {ld['total'].item():.4f} | "
                  f"recon {ld['recon']:.4f} | "
                  f"l1 {ld['l1']:.4f} | "
                  f"sparsity {ld['l0_sparsity']:.2%}")
        
        # evaluation
        if trainer.iter_num % config.trainer.eval_interval == 0:
            print(f"\n{'='*60}")
            print(f"evaluating at iteration {trainer.iter_num}...")
            
            metrics = trainer.evaluate()
            
            print(f"validation metrics:")
            print(f"  loss:     {metrics['val_loss']:.4f}")
            print(f"  recon:    {metrics['val_recon']:.4f}")
            print(f"  l1:       {metrics['val_l1']:.4f}")
            print(f"  sparsity: {metrics['val_sparsity']:.2%}")
            print(f"  dead:     {metrics['dead_features']:.1f}%")
            
            # save best
            if metrics['val_loss'] < best_val_loss:
                best_val_loss = metrics['val_loss']
                ckpt_path = os.path.join(config.system.work_dir, "sae_best.pt")
                print(f"  new best! saving to {ckpt_path}")
                torch.save({
                    'iter': trainer.iter_num,
                    'model_state_dict': sae.state_dict(),
                    'metrics': metrics,
                    'config': config.to_dict(),
                }, ckpt_path)
            
            print(f"{'='*60}\n")
    
    trainer.set_callback('on_batch_end', batch_end_callback)
    
    # run training
    trainer.run()
    
    print(f"\ntraining finished!")
    print(f"best validation loss: {best_val_loss:.4f}")
