#!/usr/bin/env python
"""
Generate example Level 8 HEALPix extinction dataset for testing.
Samples ~5000 pixels across full sky with realistic extinction values.
"""

import numpy as np
import pandas as pd
import gzip

# Set seed for reproducibility
np.random.seed(42)

# Level 8 parameters
level = 8
npix_level8 = 12 * (2**16)  # 786,432 total pixels at level 8

# Sample ~5000 pixels stratified across full sky
n_samples = 5000
sampled_ids = np.sort(np.random.choice(npix_level8, size=n_samples, replace=False))

# Generate realistic extinction values (A0 in Gaia-like units, 0.05 - 2.0)
values = np.random.gamma(shape=2.0, scale=0.3, size=n_samples)
values = np.clip(values, 0.05, 2.0)

# Generate tracer counts (more tracers = more reliable; typical 50-300)
tracers = np.random.gamma(shape=3.0, scale=50.0, size=n_samples).astype(int)
tracers = np.clip(tracers, 50, 300)

# Create DataFrame
df = pd.DataFrame({
    'healpix_level': np.full(n_samples, level),
    'healpix_id': sampled_ids,
    'a0': values,
    'num_tracers_used': tracers,
})

# Write to gzipped CSV
output_path = 'example_level8.csv.gz'
with gzip.open(output_path, 'wt') as f:
    df.to_csv(f, index=False)

print(f"Generated {output_path}")
print(f"  Pixels: {n_samples}")
print(f"  Level: {level}")
print(f"  A0 range: [{values.min():.3f}, {values.max():.3f}]")
print(f"  Tracers range: [{tracers.min()}, {tracers.max()}]")

import os
size_mb = os.path.getsize(output_path) / (1024**2)
print(f"  File size: {size_mb:.1f} MB")
