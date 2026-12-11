# Aviral

College project: generate the missing frames between satellite images (INSAT-3DS, 30 min to 15 and 7.5 min)
with a RIFE flow network fine-tuned on GOES-19 channel 13. Solo developer, due 12 Dec 2026.
The idea comes from a hackathon problem statement, but its requirements are not binding: scope can change.

## Rules
- Never report numbers from synthetic data (`tools/make_test_data.py`). It only checks that code runs.
- Scores must compare a generated frame with the REAL hidden frame at the same time. Never with an average of the inputs.
- Temperatures are Kelvin, on the fixed scale in `aviral/__init__.py`. Never rescale frames one by one.
- Train, validation and test dates stay separate (`configs/windows.json`).
- Never commit `data/`, `runs/`, `outputs/`, or MOSDAC's `config.json` (it holds a password).
- Run `python -m pytest -q` after changing anything in `aviral/`.
- Explain changes simply. The developer has to defend this project in a review.

## Layout
| File | Job |
|---|---|
| `aviral/io.py` | Read GOES `.nc`, INSAT `.h5`, own `.nc`; write `.nc` |
| `aviral/goes.py` | Download GOES-19 from NOAA's public bucket |
| `aviral/dataset.py` | Training triplets: two inputs and the real middle frame |
| `aviral/model.py` | FlowNet (RIFE HDv3) + RefineNet (our addition, starts at zero) |
| `aviral/train.py` | Fine-tuning; `--resume`, `--max-minutes` |
| `aviral/infer.py` | Files in, denser `.nc` out; also the comparison methods |
| `aviral/metrics.py`, `aviral/evaluate.py` | Scores, plots, `report.html` |
| `aviral/export.py` | Time-lapses for the dashboard (`outputs/sequences/<id>/`), incl. other INSAT channels |
| `aviral/server.py`, `web/` | Dashboard (FastAPI + plain HTML/CSS/JS) |
| `aviral/timelapse.py` | GIF / MP4 download of a sequence, with IST time and Real / AI-made labels |
| `notebooks/train.ipynb` | Full run on Kaggle or Colab |

## Status
Done and tested: everything in Layout. Trained on GOES-19 and scored on real hidden frames (`outputs/report/`).
Dashboard (`aviral/server.py`, `web/`) works: Viewer (swipe, difference, artifact overlay, storm chart, map, channel
picker), Results, Run. Run on real INSAT-3DS L1B files: cyclone time-lapse and a 60 to 30 min accuracy test
(`outputs/sequences/insat-3ds-*`).
Storm chart: coldest cloud top and area colder than -60 C, computed by the server from the saved PNGs (about 0.6 K steps).
Map: lat/lon lines and five cities from the sequence's own lat/lon grid (INSAT only; GOES has none).
Other INSAT channels (visible, water vapour, TIR2, MIR) are saved for real frames only (`manifest.json` "channels") and
are never interpolated: the model only handles thermal IR.
Explore tab (`web/explore.js`) for non-scientists: jumpy vs smooth players, Spot the AI game, Your city, and a guided
story of Cyclone Arnab. Plain words only: "AI-made picture" and "real satellite picture"; times in IST (UTC + 5:30).
Viewer can download a GIF (`aviral/timelapse.py`, Pillow; MP4 only if ffmpeg exists, untested here).
Not yet done: 7.5 min run, INSAT-3DR comparison, forecasting (untrained).
Note: the network's scores can move in the 4th decimal between runs (floating point); cloud position error by up to 0.03 km.

## To do, in order
1. Real INSAT check: read one `3SIMG_*_L1B_STD_*.h5` with `read_insat`, plot it, confirm India is the right way up and
   temperatures are sensible (about 190 to 320 K). Fix `read_insat` if the file differs from the documentation.
2. After training: copy the result zip into this folder (`weights/aviral_interpolate.pt`, `runs/`, `outputs/`).
3. INSAT time-lapse:
   `python -m aviral.export --inputs "data/insat3ds/*.h5" --factor 2 --title "INSAT-3DS over India"`
4. Web dashboard (below).
5. If time allows: 7.5 min (`--factor 4`); compare generated INSAT-3DS :15/:45 frames with real INSAT-3DR frames. They
   have different viewing positions, so regrid by lat/lon and report the average offset between satellites separately.
6. Not now: forecasting. The code has a `forecast` option but it is untrained. List it as future work.

## Dashboard spec
`aviral/server.py` (FastAPI, bind to 127.0.0.1) and `web/` (plain HTML, CSS, JS; no build step, no CDN).
GUI design is graded.

Data: `outputs/sequences/<id>/manifest.json` holds `title, satellite, task, synthetic, width, height, pixel_km, bt_min,
bt_max, times[], kinds[] (observed|interpolated|forecast), input_step_min, output_step_min` and `tracks{}`. Each track
has `label, files[], scores[] or null, nc (optional)`. Track keys: `inputs`, `truth` (only if real hidden frames exist),
`aviral`, `rife`, `farneback`, `linear`. PNGs are 8-bit grey: 0 = no data, 1..255 = bt_min..bt_max in Kelvin. Apply
colours in the browser on a canvas. `outputs/report/summary.json` holds the metrics tables.

1. **Viewer:** two synced time-lapses side by side, each with a track picker. Default: real frames on the left, Aviral on
   the right; if there is no `truth`, use `inputs` on the left. Play, pause, step, speed, scrub. Mark real and generated
   frames on the timeline. Hover shows temperature at that point in both. Also a swipe comparison and a difference map.
   A temperature colour key. Scores for the current frame when they exist.
2. **Results:** metrics for each method from `summary.json`, with a link to `report.html`.
3. **Run:** upload two or more `.nc`/`.h5` files, choose 15 or 7.5 min, see progress, open the result in the viewer,
   download the `.nc`. Use `export.build` in a worker thread. Accept only those extensions and never use the uploaded
   file name as a path.
4. Show a clear banner when `synthetic` is true. Label every generated frame as generated.
