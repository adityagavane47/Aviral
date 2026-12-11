# Aviral

Fills in the missing frames between satellite images. Two thermal infrared images 30 minutes apart go in; the images at
15 (or 7.5) minute steps come out, as NetCDF.

A RIFE optical-flow network, fine-tuned on GOES-19, estimates how cloud moved between the two images and builds the
frame in between. A small refinement network then corrects for cloud that grew or faded.

## Set up
```
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
python -m pytest -q
```

## Train
Open `notebooks/train.ipynb` on Kaggle or Colab and follow the steps at the top.

## Use
```
python -m aviral.infer "data/insat3ds/*.h5" --factor 2 --out outputs/insat_15min.nc
python -m aviral.evaluate
python -m aviral.export --inputs "data/insat3ds/*.h5" --factor 2 --title "INSAT-3DS over India"
```
Before training is done, add `--method rife` to `infer` to use the public weights.

## Dashboard
```
python -m aviral.server
```
Then open http://127.0.0.1:8000. The Viewer plays real and generated frames side by side, Results shows the accuracy
table, and Run makes a new time-lapse from your own `.nc` or `.h5` files. Sequences saved in `outputs/sequences/`
show up in the picker by themselves.

## Data
- GOES-19 ABI channel 13: NOAA Open Data on AWS (no account)
- INSAT-3DS and 3DR imager TIR1: MOSDAC, ISRO (account needed)

## Credits
The flow network layout and starting weights come from RIFE: Huang et al., "Real-Time Intermediate Flow Estimation for
Video Frame Interpolation", ECCV 2022 (https://github.com/hzwer/ECCV2022-RIFE, MIT licence).
