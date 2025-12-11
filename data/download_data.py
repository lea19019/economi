"""
World Bank Data Downloader for Economic Mech Interp Project
Downloads poverty, GDP, and macro indicators for 1991-2017
Uses wbgapi (newer, more reliable than wbdata)
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json

# Configuration
START_YEAR = 1991
END_YEAR = 2017
OUTPUT_DIR = Path("data/raw")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# World Bank indicator codes (verified from WDI database)
INDICATORS = {
    # Poverty headcount ratios (2011 PPP)
    'poverty_190': 'SI.POV.DDAY',      # $1.90/day (2011 PPP)
    'poverty_320': 'SI.POV.LMIC',      # $3.20/day (2011 PPP)
    'poverty_550': 'SI.POV.UMIC',      # $5.50/day (2011 PPP)
    
    # GDP and growth
    'gdp_current': 'NY.GDP.MKTP.CD',   # GDP (current US$)
    'gdp_percap': 'NY.GDP.PCAP.CD',    # GDP per capita
    'gdp_growth': 'NY.GDP.MKTP.KD.ZG', # GDP growth (annual %)
    
    # Trade
    'trade_pct_gdp': 'NE.TRD.GNFS.ZS', # Trade (% of GDP)
    'exports_pct_gdp': 'NE.EXP.GNFS.ZS', # Exports (% of GDP)
    
    # Inflation
    'inflation': 'FP.CPI.TOTL.ZG',     # Inflation, consumer prices (annual %)
    
    # Market capitalization (proxy for financial development)
    'market_cap_pct_gdp': 'CM.MKT.LCAP.GD.ZS', # Market cap (% of GDP)
    
    # Population
    'population': 'SP.POP.TOTL',       # Total population
}

def install_wbgapi():
    """Install wbgapi if not available"""
    try:
        import wbgapi as wb
        return wb
    except ImportError:
        print("Installing wbgapi...")
        import subprocess
        subprocess.check_call(["pip", "install", "wbgapi"])
        import wbgapi as wb
        return wb

def download_indicator(wb, indicator_code, indicator_name):
    """Download a single indicator for all countries"""
    print(f"Downloading {indicator_name}...")
    
    try:
        # Download data using wbgapi
        # db=2 is World Development Indicators
        df = wb.data.DataFrame(
            indicator_code,
            time=range(START_YEAR, END_YEAR + 1),
            db=2,
            labels=False,  # Use country codes instead of names
            skipBlanks=False,
            numericTimeKeys=True
        )
        
        # Reset index to get country as column
        df = df.reset_index()
        
        # Rename columns
        df.columns = ['country'] + [str(year) for year in range(START_YEAR, END_YEAR + 1)]
        
        # Melt to long format
        df_long = df.melt(id_vars=['country'], var_name='year', value_name=indicator_name)
        df_long['year'] = df_long['year'].astype(int)
        
        print(f"  ✓ Downloaded {df['country'].nunique()} countries")
        return df_long
        
    except Exception as e:
        print(f"  ✗ Error downloading {indicator_name}: {e}")
        print(f"     Trying to continue with other indicators...")
        return None

def download_all_indicators():
    """Download all indicators and combine"""
    wb = install_wbgapi()
    
    all_data = []
    
    for var_name, indicator_code in INDICATORS.items():
        data = download_indicator(wb, indicator_code, var_name)
        if data is not None:
            all_data.append(data)
    
    return all_data, wb

def create_panel_format(all_data, wb):
    """Merge all indicators into single panel"""
    print("\nCreating panel format...")
    
    if not all_data:
        print("  ✗ No data to merge")
        return None
    
    # Start with first indicator
    panel = all_data[0]
    
    # Merge remaining indicators
    for data in all_data[1:]:
        panel = panel.merge(data, on=['country', 'year'], how='outer')
    
    # Get country names
    print("  Getting country names...")
    try:
        countries = wb.economy.DataFrame(labels=True)
        country_map = dict(zip(countries.index, countries['Economy']))
        panel['country_name'] = panel['country'].map(country_map)
    except:
        panel['country_name'] = panel['country']
    
    # Sort by country and year
    panel = panel.sort_values(['country', 'year']).reset_index(drop=True)
    
    print(f"  ✓ Panel format: {len(panel)} observations")
    print(f"  ✓ Countries: {panel['country'].nunique()}")
    print(f"  ✓ Years: {panel['year'].min()}-{panel['year'].max()}")
    
    return panel

def calculate_missing_stats(panel):
    """Calculate missing data statistics"""
    print("\nMissing Data Statistics:")
    print("=" * 60)
    
    # Get just the indicator columns
    indicator_cols = [col for col in panel.columns 
                     if col not in ['country', 'country_name', 'year']]
    
    for col in indicator_cols:
        missing_pct = (panel[col].isna().sum() / len(panel)) * 100
        print(f"{col:30s}: {missing_pct:5.1f}% missing")
    
    print("\nCountries by completeness:")
    print("=" * 60)
    
    # Calculate completeness per country
    country_stats = []
    for country in panel['country'].unique():
        country_data = panel[panel['country'] == country]
        completeness = {}
        
        for col in indicator_cols:
            completeness[col] = (1 - country_data[col].isna().sum() / len(country_data)) * 100
        
        avg_completeness = np.mean(list(completeness.values()))
        country_stats.append({
            'country': country,
            'country_name': country_data['country_name'].iloc[0],
            'avg_completeness': avg_completeness,
            'poverty_190_completeness': completeness.get('poverty_190', 0),
            'n_years': len(country_data)
        })
    
    country_df = pd.DataFrame(country_stats).sort_values('avg_completeness', ascending=False)
    
    print(f"\nTop 10 most complete countries:")
    print(country_df.head(10)[['country', 'country_name', 'avg_completeness', 'poverty_190_completeness']])
    
    print(f"\nBottom 10 least complete countries:")
    print(country_df.tail(10)[['country', 'country_name', 'avg_completeness', 'poverty_190_completeness']])
    
    return country_df

def save_data(panel, country_stats):
    """Save downloaded data"""
    print("\nSaving data...")
    
    # Save full panel
    panel_path = OUTPUT_DIR / "full_panel.csv"
    panel.to_csv(panel_path, index=False)
    print(f"  ✓ Saved full panel to {panel_path}")
    
    # Save country statistics
    stats_path = OUTPUT_DIR / "country_completeness.csv"
    country_stats.to_csv(stats_path, index=False)
    print(f"  ✓ Saved country stats to {stats_path}")
    
    # Save metadata
    metadata = {
        'download_date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
        'years': f"{START_YEAR}-{END_YEAR}",
        'n_countries': panel['country'].nunique(),
        'n_observations': len(panel),
        'indicators': list(INDICATORS.keys())
    }
    
    metadata_path = OUTPUT_DIR / "metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"  ✓ Saved metadata to {metadata_path}")

def main():
    """Main download pipeline"""
    print("=" * 60)
    print("World Bank Data Downloader")
    print("=" * 60)
    print(f"Date range: {START_YEAR}-{END_YEAR}")
    print(f"Indicators: {len(INDICATORS)}")
    print("=" * 60)
    
    # Download all indicators
    all_data, wb = download_all_indicators()
    
    if not all_data:
        print("\n✗ No data downloaded. Check indicator codes or connection.")
        return
    
    # Create panel format
    panel = create_panel_format(all_data, wb)
    
    if panel is None:
        return
    
    # Calculate statistics
    country_stats = calculate_missing_stats(panel)
    
    # Save everything
    save_data(panel, country_stats)
    
    print("\n" + "=" * 60)
    print("✓ Download complete!")
    print("=" * 60)
    print(f"\nNext steps:")
    print(f"1. Check data/raw/full_panel.csv")
    print(f"2. Review data/raw/country_completeness.csv")
    print(f"3. Run the preprocessing script to clean data")

if __name__ == "__main__":
    main()