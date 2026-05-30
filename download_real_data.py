#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Real Terrain Data Downloader for TerrainGen-AR
Downloads and preprocesses ETOPO 2022 and HydroSHEDS for training.
"""

import os
import sys
import numpy as np
from pathlib import Path
from tqdm import tqdm

def download_etopo_2022(output_dir="./terrain_data/etopo", resolution="60s"):
    """
    Download ETOPO 2022 Global Relief Model.
    Resolution: 60s (~1.8km), 30s (~1km), or 15s (~500m)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # NOAA ETOPO 2022 Bedrock (ice surface also available)
    # 60 arc-second global grid in GeoTIFF format
    url = f"https://www.ngdc.noaa.gov/thredds/fileServer/global/ETOPO2022/{resolution}/GeoTIFF/ETOPO_2022_v1_{resolution}_N90W180_bed.tif"
    output_file = output_dir / f"ETOPO_2022_{resolution}_bed.tif"

    if output_file.exists():
        print(f"[ETOPO] File already exists: {output_file}")
        return str(output_file)

    print(f"[ETOPO] Downloading {resolution} resolution...")
    print(f"[ETOPO] URL: {url}")

    try:
        import requests
        response = requests.get(url, stream=True, timeout=300)
        response.raise_for_status()

        total_size = int(response.headers.get('content-length', 0))
        with open(output_file, 'wb') as f, tqdm(
            desc=output_file.name,
            total=total_size,
            unit='B',
            unit_scale=True,
        ) as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                pbar.update(len(chunk))

        print(f"[ETOPO] Saved to {output_file}")
        return str(output_file)
    except Exception as e:
        print(f"[ETOPO] Download failed: {e}")
        print("[ETOPO] Please download manually from https://www.ncei.noaa.gov/products/etopo-global-relief-model")
        return None


def download_hydrosheds(output_dir="./terrain_data/hydrosheds", region="global"):
    """
    Download HydroSHEDS river network data.
    For global coverage, we use the 15s or 30s river network.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # HydroSHEDS v2 river network at 15 arc-second
    # Note: This requires registration or use of USGS mirror
    base_url = "https://data.hydrosheds.org/file/hydrosheds-v2-native/"

    # For demo, we provide a script to download from USGS EarthExplorer
    print("[HydroSHEDS] HydroSHEDS requires downloading from https://www.hydrosheds.org")
    print("[HydroSHEDS] or USGS EarthExplorer: https://earthexplorer.usgs.gov/")
    print("[HydroSHEDS] Recommended product: HydroSHEDS v2 River Network at 15s")
    print("[HydroSHEDS] After download, place files in:", output_dir)

    return str(output_dir)


def download_srtm30(output_dir="./terrain_data/srtm30"):
    """
    Download SRTM 30m (1 arc-second) via USGS or CGIAR.
    For global coverage, this is split into 1x1 degree tiles.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("[SRTM] SRTM 30m data is available from:")
    print("  1. USGS EarthExplorer: https://earthexplorer.usgs.gov/")
    print("  2. CGIAR-CSI: http://srtm.csi.cgiar.org/")
    print("  3. OpenTopography: https://portal.opentopography.org/")
    print(f"[SRTM] After download, place .tif files in: {output_dir}")

    return str(output_dir)


def preprocess_etopo_to_patches(etopo_path, output_dir, patch_size=256, stride=128):
    """
    Cut ETOPO global DEM into overlapping patches for training.
    Also generates derived channels (slope, river mask, biome).
    """
    try:
        import rasterio
        from rasterio.transform import rowcol
    except ImportError:
        print("[ERROR] rasterio not installed. Run: pip install rasterio")
        return

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Preprocess] Loading {etopo_path}...")
    with rasterio.open(etopo_path) as src:
        elev = src.read(1).astype(np.float32)
        profile = src.profile

    h, w = elev.shape
    print(f"[Preprocess] DEM size: {h}x{w}")

    # Normalize elevation
    elev = (elev - elev.mean()) / (elev.std() + 1e-6)

    num_patches = 0
    for y in range(0, h - patch_size, stride):
        for x in range(0, w - patch_size, stride):
            patch = elev[y:y+patch_size, x:x+patch_size]

            # Skip mostly empty patches
            if np.isnan(patch).mean() > 0.5:
                continue

            patch = np.nan_to_num(patch, nan=0.0)

            # Compute derived channels
            dy, dx = np.gradient(patch)
            slope = np.sqrt(dx**2 + dy**2)
            slope = np.clip(slope / (slope.max() + 1e-6), 0, 1)

            # Simple river mask (flow accumulation proxy)
            river = (slope > 0.3).astype(np.float32) * 0.3

            # Simple biome
            biome = np.zeros_like(patch)
            biome[patch < -0.5] = 0.0  # Deep ocean
            biome[(patch >= -0.5) & (patch < -0.2)] = 0.1  # Coastal
            biome[(patch >= -0.2) & (slope < 0.1)] = 0.3  # Plains
            biome[slope > 0.3] = 0.6  # Mountains
            biome[patch > 1.0] = 0.9  # Snow

            # Stack
            terrain = np.stack([patch, river, slope, biome], axis=0).astype(np.float32)

            # Save
            out_path = output_dir / f"patch_{num_patches:06d}.npy"
            np.save(out_path, terrain)
            num_patches += 1

            if num_patches % 1000 == 0:
                print(f"[Preprocess] Generated {num_patches} patches...")

    print(f"[Preprocess] Total patches: {num_patches}")
    print(f"[Preprocess] Saved to: {output_dir}")


class RealTerrainDataset(torch.utils.data.Dataset):
    """Load preprocessed .npy patches."""

    def __init__(self, data_dir, macro_dim=6):
        self.data_dir = Path(data_dir)
        self.files = sorted(self.data_dir.glob("*.npy"))
        self.macro_dim = macro_dim

        if len(self.files) == 0:
            raise ValueError(f"No .npy files found in {data_dir}")

        print(f"[RealTerrainDataset] Loaded {len(self.files)} patches from {data_dir}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        terrain = np.load(self.files[idx])

        # Random macro parameters (in real use, these would be derived from terrain stats)
        macro = np.random.rand(self.macro_dim).astype(np.float32)

        # Random edit mask
        edit_mask = np.zeros((1, terrain.shape[1], terrain.shape[2]), dtype=np.float32)
        if np.random.rand() > 0.5:
            h, w = terrain.shape[1], terrain.shape[2]
            x1, x2 = sorted(np.random.randint(0, h, 2))
            y1, y2 = sorted(np.random.randint(0, w, 2))
            edit_mask[0, x1:x2, y1:y2] = 1.0

        return {
            'image': torch.from_numpy(terrain),
            'macro': torch.from_numpy(macro),
            'edit_mask': torch.from_numpy(edit_mask),
            'instruction': "generate world map",
        }


if __name__ == "__main__":
    print("Terrain Data Downloader")
    print("=" * 50)

    # Download ETOPO (60s is ~180MB, manageable in Colab)
    etopo_path = download_etopo_2022(resolution="60s")

    if etopo_path:
        print("\nPreprocessing ETOPO into patches...")
        preprocess_etopo_to_patches(
            etopo_path, 
            output_dir="./terrain_data/patches",
            patch_size=256,
            stride=200
        )

    print("\nTo use real data in training, modify TerrainConfig:")
    print("  use_synthetic = False")
    print("  And update the dataloader to use RealTerrainDataset")
