# Radar Storm Nowcasting: First Practical

Author: Joseph Clasance IBARAGIRE

A small proof of concept for Masters/research work on AI-driven radar-based storm forecasting.
It forecasts rain 60 minutes ahead (5-minute steps) from the previous 30 minutes of radar.

Methods compared: persistence, optical flow, and a 3-member ConvLSTM ensemble.

## Limitations

- Uses a few European radar events. The results do **not** apply specifically to microclimate.
- Radar only. Satellite, lightning and rain-gauge data are not yet included.
- Very small training set. Not suitable for real storm warnings.

## Files

| File | Purpose |
| --- | --- |
| `nowcast_practical.py` | Loads data, trains the models, evaluates and saves results |
| `plot_results.py` | Draws CSI charts from `results.json` |
| `use_model.py` | Reloads the saved models (uses blank placeholder input) |

## How to run python scripts

```bash
pip install torch pysteps h5py netCDF4 pyproj opencv-python-headless pillow scipy matplotlib
git clone --depth 1 https://github.com/pySTEPS/pysteps-data.git
python nowcast_practical.py pysteps-data
python plot_results.py
```

## Data and tools

- Sample radar data: https://github.com/pySTEPS/pysteps-data
- pySTEPS library: https://github.com/pySTEPS/pysteps

