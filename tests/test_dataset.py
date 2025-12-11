
from economi.data.dataset import EconomicWindowDataset
import torch

if __name__ == '__main__':
    # create dataset
    config = EconomicWindowDataset.get_default_config()
    dataset = EconomicWindowDataset(config, 'data/processed/train.csv')
    
    print(f"Dataset size: {len(dataset)}")
    print(f"Vocab size (n_features): {dataset.get_vocab_size()}")
    print(f"Block size (window_size): {dataset.get_block_size()}")
    
    # get a sample
    window1, window2, metadata = dataset[0]
    
    print(f"\nSample window:")
    print(f"  Shape: {window1.shape}")  # (5, 11)
    print(f"  Country: {metadata['country']}")
    print(f"  Cluster: {metadata['cluster']}")
    print(f"  Years: {metadata['start_year']}-{metadata['end_year']}")
    
    # show augmentation effect
    print(f"\nAugmentation effect (first year, first 3 features):")
    print(f"  Window1: {window1[0, :3]}")
    print(f"  Window2: {window2[0, :3]}")
    print(f"  Difference: {(window1 - window2)[0, :3]}")
    
    # test without augmentation
    config_no_aug = EconomicWindowDataset.get_default_config()
    config_no_aug.augment = False
    dataset_no_aug = EconomicWindowDataset(config_no_aug, 'data/processed/val.csv')
    
    w1, w2, _ = dataset_no_aug[0]
    print(f"\nWithout augmentation:")
    print(f"  Windows identical: {torch.allclose(w1, w2)}")
    
    # test cluster grouping
    cluster_indices = dataset.get_cluster_indices()
    print(f"\nClusters in dataset:")
    for cluster, indices in cluster_indices.items():
        print(f"  {cluster}: {len(indices)} windows")
