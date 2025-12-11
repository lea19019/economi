"""
Data Preprocessing for Economic Mech Interp Project
Cleans data, handles missing values, creates sliding windows
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
import json

# Configuration
RAW_DATA_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

WINDOW_SIZE = 5  # 5-year windows
MIN_COMPLETENESS = 0.70  # Keep countries with 70%+ data

def load_data():
    """Load downloaded data"""
    print("Loading data...")
    panel = pd.read_csv(RAW_DATA_DIR / "full_panel.csv")
    country_stats = pd.read_csv(RAW_DATA_DIR / "country_completeness.csv")
    
    print(f"  ✓ Loaded {len(panel)} observations")
    print(f"  ✓ {panel['country'].nunique()} countries")
    
    return panel, country_stats

def select_countries(panel, country_stats, min_completeness=MIN_COMPLETENESS):
    """Select countries with sufficient data"""
    print(f"\nSelecting countries with ≥{min_completeness*100}% completeness...")
    
    # Get countries meeting threshold
    good_countries = country_stats[
        country_stats['avg_completeness'] >= min_completeness*100
    ]['country'].tolist()
    
    # Filter panel
    panel_filtered = panel[panel['country'].isin(good_countries)].copy()
    
    print(f"  ✓ Selected {len(good_countries)} countries")
    print(f"  ✓ Reduced to {len(panel_filtered)} observations")
    
    # Show selected countries
    print(f"\nSelected countries:")
    for i, country in enumerate(sorted(good_countries), 1):
        if i % 5 == 0:
            print(f"  {country}")
        else:
            print(f"  {country}", end="")
    print()
    
    return panel_filtered

def impute_missing(panel):
    """Handle missing values"""
    print("\nImputing missing values...")
    
    panel = panel.copy()
    imputation_stats = {}
    
    for country in panel['country'].unique():
        country_mask = panel['country'] == country
        country_data = panel[country_mask].copy()
        
        # Sort by year
        country_data = country_data.sort_values('year')
        
        for col in panel.columns:
            if col not in ['country', 'year']:
                # Forward fill (use previous year's value)
                country_data[col] = country_data[col].fillna(method='ffill', limit=2)
                
                # Backward fill (use next year's value)
                country_data[col] = country_data[col].fillna(method='bfill', limit=2)
        
        # Update panel
        panel.loc[country_mask, :] = country_data.values
    
    # Calculate remaining missing
    for col in panel.columns:
        if col not in ['country', 'year']:
            remaining_missing = panel[col].isna().sum()
            imputation_stats[col] = {
                'remaining_missing': remaining_missing,
                'pct_missing': (remaining_missing / len(panel)) * 100
            }
    
    print("  Remaining missing after imputation:")
    for col, stats in imputation_stats.items():
        print(f"    {col:30s}: {stats['pct_missing']:5.1f}%")
    
    return panel

def remove_incomplete_windows(panel):
    """Remove years where key variables are still missing"""
    print("\nRemoving observations with missing poverty data...")
    
    # Poverty is critical - remove any rows where ALL poverty measures are missing
    poverty_cols = ['poverty_190', 'poverty_320', 'poverty_550']
    
    # Keep rows where at least one poverty measure exists
    has_poverty = panel[poverty_cols].notna().any(axis=1)
    panel_clean = panel[has_poverty].copy()
    
    removed = len(panel) - len(panel_clean)
    print(f"  ✓ Removed {removed} observations with no poverty data")
    print(f"  ✓ Remaining: {len(panel_clean)} observations")
    
    return panel_clean

def create_sliding_windows(panel, window_size=WINDOW_SIZE):
    """Create 5-year sliding windows"""
    print(f"\nCreating {window_size}-year sliding windows...")
    
    windows = []
    
    for country in panel['country'].unique():
        country_data = panel[panel['country'] == country].sort_values('year')
        years = country_data['year'].values
        
        # Create windows
        for i in range(len(years) - window_size + 1):
            window_years = years[i:i+window_size]
            
            # Check if years are consecutive
            if np.all(np.diff(window_years) == 1):
                window_data = country_data[country_data['year'].isin(window_years)]
                
                # Check if window is complete (no missing values)
                if len(window_data) == window_size:
                    windows.append({
                        'country': country,
                        'start_year': window_years[0],
                        'end_year': window_years[-1],
                        'window_id': f"{country}_{window_years[0]}_{window_years[-1]}",
                        'data': window_data
                    })
    
    print(f"  ✓ Created {len(windows)} windows")
    print(f"  ✓ Average {len(windows) / panel['country'].nunique():.1f} windows per country")
    
    return windows

def assign_clusters(panel):
    """Assign MCAP-based clusters (matching paper)"""
    print("\nAssigning financial development clusters...")
    
    # Calculate average market cap for each country
    country_mcap = panel.groupby('country')['market_cap_pct_gdp'].mean()
    
    # Define thresholds (approximate - adjust based on your data)
    # Low: bottom third, Medium: middle third, High: top third
    low_threshold = country_mcap.quantile(0.33)
    high_threshold = country_mcap.quantile(0.67)
    
    def get_cluster(country):
        mcap = country_mcap.get(country, np.nan)
        if pd.isna(mcap):
            return 'unknown'
        elif mcap < low_threshold:
            return 'low_mcap'
        elif mcap < high_threshold:
            return 'medium_mcap'
        else:
            return 'high_mcap'
    
    panel['cluster'] = panel['country'].apply(get_cluster)
    
    # Print cluster distribution
    cluster_counts = panel.groupby('cluster')['country'].nunique()
    print(f"  Cluster distribution:")
    for cluster, count in cluster_counts.items():
        print(f"    {cluster:15s}: {count:2d} countries")
    
    return panel

def normalize_features(panel):
    """Normalize features to [0, 1]"""
    print("\nNormalizing features...")
    
    panel = panel.copy()
    
    # Features to normalize (exclude country, country_name, year, cluster)
    numeric_cols = [col for col in panel.columns 
                   if col not in ['country', 'country_name', 'year', 'cluster']]
    
    # Fit scaler on all data
    scaler = MinMaxScaler()
    panel[numeric_cols] = scaler.fit_transform(panel[numeric_cols])
    
    print(f"  ✓ Normalized {len(numeric_cols)} features")
    
    # Save scaler for later use
    import joblib
    scaler_path = PROCESSED_DIR / "scaler.pkl"
    joblib.dump(scaler, scaler_path)
    print(f"  ✓ Saved scaler to {scaler_path}")
    
    return panel

def train_val_test_split(windows, train_pct=0.7, val_pct=0.15, test_pct=0.15):
    """Split windows by country (not time)"""
    print("\nCreating train/val/test splits...")
    
    # Get unique countries
    countries = list(set([w['country'] for w in windows]))
    np.random.seed(42)
    np.random.shuffle(countries)
    
    # Split countries
    n_train = int(len(countries) * train_pct)
    n_val = int(len(countries) * val_pct)
    
    train_countries = countries[:n_train]
    val_countries = countries[n_train:n_train+n_val]
    test_countries = countries[n_train+n_val:]
    
    # Assign windows to splits
    train_windows = [w for w in windows if w['country'] in train_countries]
    val_windows = [w for w in windows if w['country'] in val_countries]
    test_windows = [w for w in windows if w['country'] in test_countries]
    
    print(f"  Train: {len(train_windows)} windows from {len(train_countries)} countries")
    print(f"  Val:   {len(val_windows)} windows from {len(val_countries)} countries")
    print(f"  Test:  {len(test_windows)} windows from {len(test_countries)} countries")
    
    return train_windows, val_windows, test_windows

def save_processed_data(panel, windows, train_windows, val_windows, test_windows):
    """Save all processed data"""
    print("\nSaving processed data...")
    
    # Save cleaned panel
    panel_path = PROCESSED_DIR / "clean_panel.csv"
    panel.to_csv(panel_path, index=False)
    print(f"  ✓ Saved clean panel to {panel_path}")
    
    # Save windows metadata
    windows_meta = pd.DataFrame([
        {'window_id': w['window_id'], 
         'country': w['country'],
         'start_year': w['start_year'],
         'end_year': w['end_year']}
        for w in windows
    ])
    windows_path = PROCESSED_DIR / "windows_metadata.csv"
    windows_meta.to_csv(windows_path, index=False)
    print(f"  ✓ Saved windows metadata to {windows_path}")
    
    # Save splits
    def save_split(split_windows, split_name):
        split_data = []
        for w in split_windows:
            for _, row in w['data'].iterrows():
                split_data.append({
                    'window_id': w['window_id'],
                    **row.to_dict()
                })
        split_df = pd.DataFrame(split_data)
        split_path = PROCESSED_DIR / f"{split_name}.csv"
        split_df.to_csv(split_path, index=False)
        print(f"  ✓ Saved {split_name} split to {split_path}")
    
    save_split(train_windows, 'train')
    save_split(val_windows, 'val')
    save_split(test_windows, 'test')
    
    # Save summary statistics
    stats = {
        'total_windows': len(windows),
        'train_windows': len(train_windows),
        'val_windows': len(val_windows),
        'test_windows': len(test_windows),
        'countries': panel['country'].nunique(),
        'years_range': f"{panel['year'].min()}-{panel['year'].max()}",
        'window_size': WINDOW_SIZE,
        'features': [col for col in panel.columns if col not in ['country', 'year', 'cluster']]
    }
    
    stats_path = PROCESSED_DIR / "processing_stats.json"
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"  ✓ Saved statistics to {stats_path}")

def main():
    """Main preprocessing pipeline"""
    print("=" * 60)
    print("Data Preprocessing Pipeline")
    print("=" * 60)
    
    # Load data
    panel, country_stats = load_data()
    
    # Select countries with sufficient data
    panel = select_countries(panel, country_stats)
    
    # Impute missing values
    panel = impute_missing(panel)
    
    # Remove rows with no poverty data
    panel = remove_incomplete_windows(panel)
    
    # Assign clusters
    panel = assign_clusters(panel)
    
    # Normalize features
    panel = normalize_features(panel)
    
    # Create sliding windows
    windows = create_sliding_windows(panel)
    
    # Split data
    train_windows, val_windows, test_windows = train_val_test_split(windows)
    
    # Save everything
    save_processed_data(panel, windows, train_windows, val_windows, test_windows)
    
    print("\n" + "=" * 60)
    print("✓ Preprocessing complete!")
    print("=" * 60)
    print(f"\nProcessed data saved to: {PROCESSED_DIR}")
    print(f"\nReady for model training!")

if __name__ == "__main__":
    main()