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
Then open http://127.0.0.1:8000. Sequences saved in `outputs/sequences/` show up in the picker by themselves.

- **Viewer**: real and generated frames side by side (or swipe, or a difference map), one shared timeline, scores for the
  current frame, and a storm chart (coldest cloud top and area colder than -60 C) for the method in the right viewer.
  The chart starts folded on short screens; use its Show button.
- **Map** (INSAT sequences, which carry latitude and longitude): 5 degree lines, degree labels and five cities, placed
  from the file's own lat/lon grid. Hovering also shows latitude and longitude.
- **Channel** (INSAT-3DS sequences made from `.h5` files): the left viewer can show visible, water vapour, thermal IR 2
  or mid IR. These are real observations only. They are not interpolated, so between real frames the nearest real
  observation is shown and labelled as such.
- **Download time-lapse** (Viewer): saves the sequence, with the method shown on the right, as an animated GIF with the
  IST time and a "Real" / "AI-made" label on every frame. An MP4 button appears if `ffmpeg` is installed.
- **Explore** (for people who are not scientists, all in plain words, times in IST):
  - *Jumpy or smooth*: the satellite's own pictures next to Aviral's, playing in sync.
  - *Spot the AI*: a five-round game, real satellite picture against AI-made picture of the same moment.
  - *Your city*: pick Mumbai, Delhi, Kolkata, Chennai or Visakhapatnam; see the cloud-top temperature over it and one
    plain sentence about it.
  - *Watch the story*: a one-minute guided tour of the Cyclone Arnab sequence (arrow keys and Esc work).
- **Results**: the accuracy table from `outputs/report/summary.json`.
- **Run**: upload `.nc` or `.h5` files and make a new sequence.

## Data
- GOES-19 ABI channel 13: NOAA Open Data on AWS (no account)
- INSAT-3DS and 3DR imager TIR1: MOSDAC, ISRO (account needed)

## Credits
The flow network layout and starting weights come from RIFE: Huang et al., "Real-Time Intermediate Flow Estimation for
Video Frame Interpolation", ECCV 2022 (https://github.com/hzwer/ECCV2022-RIFE, MIT licence).
