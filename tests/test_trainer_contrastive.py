import os
import sys
import torch
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
import numpy as np

from economi.models.encoder import Encoder
from economi.trainers.contrastive import ContrastiveTrainer
from economi.data.dataset import EconomicWindowDataset
from economi.utils import setup_logging, set_seed


def eval_linear_probe(trainer, split='val', max_batches=None):
    """
    Evaluate embeddings via linear probe for cluster classification.
    
    This is the standard way to evaluate self-supervised representations:
    freeze the encoder, train a linear classifier on top, measure accuracy.
    
    Args:
        trainer: ContrastiveTrainer instance
        split: 'train' or 'val'
        max_batches: limit number of batches (for speed)
    
    Returns:
        accuracy: float in [0, 1]
    """
    
    # get dataset
    dataset = trainer.val_dataset if split == 'val' else trainer.train_dataset
    loader = DataLoader(
        dataset, 
        batch_size=100, 
        shuffle=False, 
        num_workers=0,
        drop_last=False
    )
    
    # extract embeddings and cluster labels
    embeddings_list = []
    labels_list = []
    
    trainer.model.eval()
    with torch.no_grad():
        for b, (window, _, metadata) in enumerate(loader):
            window = window.to(trainer.device)
            embedding, _ = trainer.model(window)
            
            embeddings_list.append(embedding.cpu().numpy())
            labels_list.extend(metadata['cluster'])
            
            if max_batches is not None and b+1 >= max_batches:
                break
    
    # stack arrays
    embeddings = np.vstack(embeddings_list)
    labels = np.array(labels_list)
    
    # map cluster names to integers
    unique_labels = np.unique(labels)
    label_map = {label: i for i, label in enumerate(unique_labels)}
    y = np.array([label_map[label] for label in labels])
    
    # train linear probe
    clf = LogisticRegression(max_iter=1000, random_state=42, multi_class='multinomial')
    clf.fit(embeddings, y)
    accuracy = clf.score(embeddings, y)
    
    trainer.model.train()
    
    return accuracy


if __name__ == '__main__':
    
    # get config and merge command-line overrides
    config = ContrastiveTrainer.get_default_config()
    config.merge_from_args(sys.argv[1:])
    print(config)
    print()
    setup_logging(config)
    set_seed(config.system.seed)
    
    # create datasets
    print("loading datasets...")
    train_dataset = EconomicWindowDataset(config.data, config.data.train_path)
    val_dataset = EconomicWindowDataset(config.data, config.data.val_path)
    print()
    
    # create model
    print("creating model...")
    model = Encoder(config.model)
    print()
    
    # create trainer
    trainer = ContrastiveTrainer(config, model, train_dataset, val_dataset)
    
    # setup callback for logging and evaluation
    best_val_accuracy = 0.0
    
    def batch_end_callback(trainer):
        global best_val_accuracy
        
        # periodic logging
        if trainer.iter_num % config.trainer.log_interval == 0:
            print(f"iter {trainer.iter_num:5d} | "
                  f"loss {trainer.loss.item():.4f} | "
                  f"dt {trainer.iter_dt*1000:.2f}ms")
        
        # periodic evaluation
        if trainer.iter_num % config.trainer.eval_interval == 0:
            print(f"\n{'='*60}")
            print(f"evaluating at iteration {trainer.iter_num}...")
            
            # linear probe evaluation
            train_acc = eval_linear_probe(trainer, 'train', max_batches=10)
            val_acc = eval_linear_probe(trainer, 'val', max_batches=None)
            
            print(f"linear probe (cluster classification):")
            print(f"  train: {train_acc:.3f}")
            print(f"  val:   {val_acc:.3f}")
            
            # save checkpoint if best
            if val_acc > best_val_accuracy:
                best_val_accuracy = val_acc
                ckpt_path = os.path.join(config.system.work_dir, "encoder_best.pt")
                print(f"  new best! saving to {ckpt_path}")
                torch.save({
                    'iter': trainer.iter_num,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': trainer.optimizer.state_dict(),
                    'val_accuracy': val_acc,
                    'config': config.to_dict(),
                }, ckpt_path)
            
            print(f"{'='*60}\n")
    
    trainer.set_callback('on_batch_end', batch_end_callback)
    
    # run training
    trainer.run()
    
    print(f"\ntraining finished!")
    print(f"best validation accuracy: {best_val_accuracy:.3f}")
