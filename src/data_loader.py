# src/data_loader.py
import os
import pandas as pd
import urllib.request
import zipfile
from pathlib import Path

class DataLoader:
    def __init__(self, url=None, download_dir='data', data_path=None):
        self.url = url
        self.download_dir = download_dir
        self.data_path = data_path

    def _find_csv_recursively(self):
        """
        Scans the download directory recursively for any .csv or .CSV file structure.
        """
        path_obj = Path(self.download_dir)
        # rglob("**/*.csv") searches all subfolders recursively
        local_csvs = list(path_obj.rglob("*.csv")) + list(path_obj.rglob("*.CSV"))
        return local_csvs

    def run(self):
        print("Checking data asset location...")
        
        # Priority 1: Explicitly defined local path
        if self.data_path and os.path.exists(self.data_path):
            print(f"Loading explicitly defined data file from: {self.data_path}")
            return pd.read_csv(self.data_path)
        
        # Priority 2: Scan download directory recursively for any existing CSV file
        os.makedirs(self.download_dir, exist_ok=True)
        local_csvs = self._find_csv_recursively()
        
        if local_csvs:
            print(f"Local data cache detected: {local_csvs[0]}. Skipping download step.")
            return pd.read_csv(local_csvs[0])
            
        # Priority 3: Fall back to downloading if URL is provided
        if self.url:
            print(f"Data not found locally. Initiating download from web URL...")
            try:
                download_path = os.path.join(self.download_dir, "downloaded_asset.zip")
                urllib.request.urlretrieve(self.url, download_path)
                
                # If it's a zip archive, extract it completely
                if zipfile.is_zipfile(download_path):
                    with zipfile.ZipFile(download_path, 'r') as zip_ref:
                        zip_ref.extractall(self.download_dir)
                    print("Zip archive extracted successfully.")
                    
                    # Optional: Clean up the raw .zip container after successful unpacking
                    try:
                        os.remove(download_path)
                    except OSError:
                        pass
                else:
                    # Rename raw file to .csv if it's not a zip archive container
                    os.rename(download_path, os.path.join(self.download_dir, "sensor_data.csv"))
                
                # Rescan recursively after extraction to catch nested directories safely
                local_csvs = self._find_csv_recursively()
                if not local_csvs:
                    raise FileNotFoundError(f"Extraction succeeded, but no CSV files were found inside '{self.download_dir}' folder.")
                    
                print(f"Loading freshly downloaded asset from: {local_csvs[0]}")
                return pd.read_csv(local_csvs[0])
                
            except Exception as e:
                raise RuntimeError(f"Failed to process download asset source. Error: {e}")
        
        # Priority 4: Ultimate Fallback Failure
        raise FileNotFoundError(
            f"\n\nCRITICAL ERROR: No data found! \n"
            f"Please do one of the following:\n"
            f"1. Place your dataset CSV file directly into the '{self.download_dir}/' folder.\n"
            f"2. Set 'data_path' in config.py to point directly to your file.\n"
            f"3. Provide a valid downloadable web link in 'url' inside config.py.\n"
        )