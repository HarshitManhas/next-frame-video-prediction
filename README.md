# Next-frame video prediction

[Open the live dashboard](https://kth-next-frame-lab.vercel.app/) · [Run in Colab](https://colab.research.google.com/github/HarshitManhas/next-frame-video-prediction/blob/main/Project_5_Next_Frame.ipynb) · [Executed notebook](Project_5_Next_Frame.ipynb) · [Offline viewer](Frame_explorer.html) · [Download test metrics](https://kth-next-frame-lab.vercel.app/metrics.csv) · [Predict on your video](#predict-on-your-video)

How quickly does a video forecast go wrong when the model has to use its own predictions? Five observed frames from the KTH Actions dataset give the model 160 milliseconds of motion. It predicts one new frame every 40 milliseconds until it reaches 200 milliseconds into the future.

## Try the experiment

1. [Open the dashboard](https://kth-next-frame-lab.vercel.app/) or download [Frame_explorer.html](Frame_explorer.html) for offline use. Pick a running clip and set the predictor to **Repeat**.
2. Switch from **+40 ms** to **+200 ms**. The person moves away from the frozen prediction. Bright areas in the error map show where pixel intensities disagree most.
3. Compare **Flow** and **LSTM** on the same frames. Press **Play** for slowed playback. Try a hand gesture to see a different scale of motion.

The viewer embeds precomputed forecasts for 18 test windows. These are the first annotated outdoor intervals from people 2, 6 and 9 for each of six actions. The benchmark table uses all 863 test windows. If local HTML is restricted, run `python -m http.server 8000 --bind 127.0.0.1` and open [the local viewer](http://127.0.0.1:8000/Frame_explorer.html).

## Results

**Most of the improvement came from estimating motion.** At 40 ms, optical flow reduced test RMSE by 52.4% relative to repeating the last frame. Mamba improved on Flow by another 0.7% relative to Flow. At 200 ms, the RNN had the lowest RMSE, 3.2% below Flow.

| Predictor | RMSE at 40 ms ↓ | RMSE at 200 ms ↓ | Changed-pixel MAE at 200 ms ↓ |
|---|---:|---:|---:|
| Repeat | 10.1487 | 19.6127 | 48.18 |
| Flow | 4.8356 | 12.7860 | **21.60** |
| RNN | 4.8088 | **12.3711** | 22.30 |
| LSTM | 4.8065 | 12.5487 | 21.91 |
| Transformer | 4.8023 | 12.5300 | 21.75 |
| Mamba | **4.8021** | 12.4367 | 21.79 |

LSTM is the default predictor because it achieved the lowest one-step validation RMSE (5.3242). Mamba and the Transformer were within 0.0003 intensity levels on the next test frame. These are results from a single CPU run with seed 42. Such a small difference gives little evidence for ranking those architectures.

RMSE measures root mean squared error across all pixels on the 0–255 grayscale scale. Changed-pixel MAE measures mean absolute error only where the true future differs from the last input by at least 12 levels. This mask can capture lighting and compression changes too. Flow had the lowest changed-pixel MAE at both 40 and 200 ms. A lower full-frame error can still come with blurry moving limbs.

![Validation performance and error growth over five forecast steps](results/metrics.png)

![Observed frames, actual future, flow, LSTM and absolute error for a running clip](results/forecast.png)

## Run in Colab

Open [Google Colab](https://colab.research.google.com/), choose **File → Upload notebook** and select [Project_5_Next_Frame.ipynb](Project_5_Next_Frame.ipynb). Choose **Runtime → Run all**. A fresh runtime downloads roughly 1.15 GB of KTH videos, builds the frame cache and trains four compact models. Allow 3 GB of free disk and several minutes. A GPU is optional.

The saved notebook replayed the CPU checkpoints from this project. On subsequent runs in the same runtime it reuses completed checkpoints unless you set `RETRAIN=True`. You can download `frame_results.zip` from the Colab Files panel. The optional final cell accepts a video when you set `UPLOAD=True`.

## Predict on your video

The included weights work without downloading KTH. In the extracted project directory, use Python 3.11 or 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python predict.py my_video.mp4 --start 0 --out predicted.png
python predict.py my_video.mp4 --model Mamba --out mamba.png
```

On Windows PowerShell use `.venv\Scripts\Activate.ps1` to activate the environment. The start time is in seconds. Use 25 fps footage for exact 40 ms intervals. The reader samples five frames nearest the requested times, then saves a labeled PNG with five observations and five forecasts. It rejects clips too short or too slow to provide distinct frames. A fixed camera, clear lighting and a single visible person are closest to the training data.

## How the models work

- **Repeat** keeps the last observation fixed.
- **Flow** calculates backward Farnebäck optical flow from the two latest frames and uses that displacement to sample the newest frame. This approximates constant motion.
- **RNN, LSTM, Transformer and Mamba** all predict a correction to Flow. Each model sees four time-ordered transitions from five frames. Each 4 × 4 output patch has a 6 × 6 input neighborhood. Local contrast and temporal differences produce 72 features per transition. A 32-dimensional sequence representation and 16 flow-proposed intensity changes feed a small prediction head.
- **Training** uses 32 patches with high past motion and 32 sampled from the remaining patches per window. The network minimizes squared error on the next frame. All pixels contribute to validation. Each model keeps the checkpoint with lowest one-step validation RMSE over ten epochs.
- **Forecasting** appends the predicted image and drops the oldest input. Each subsequent forecast uses a new flow estimate from this rolling window. No true future frame enters the predictor. The Mamba block uses an explicit selective scan with simplified initialization for readability.

## Reproduce locally

```bash
python forecast.py
python viewer.py
python -m unittest -v
```

The first command retrains and replaces saved weights and scores. The second regenerates the viewer. The full validation replay test needs the derived frame cache. The other tests use the packaged results and synthetic inputs. Data archives and caches are excluded from the package.

The [window index](results/windows.csv) records one ten-frame window centered in each annotated interval. Frames are resized to 64 × 48 grayscale. The official subject split gives 760 training windows from eight people, 768 validation windows from eight others and 863 test windows from nine more. KTH marks one recording as missing. The decoder reported a warning in a boxing video. We kept all 2,391 annotated windows, capping one validation interval at available frame 305. Overlapping annotations remain within a single person's split.

[Training history](results/history.csv) · [Per-action results](results/by_action.csv) · [Per-window errors](results/errors.csv)

## References

- C. Schuldt, I. Laptev and B. Caputo. [Recognizing Human Actions: A Local SVM Approach](https://www.csc.kth.se/cvap/actions/), ICPR 2004. [Official annotations and subject splits](https://www.csc.kth.se/cvap/actions/00sequences.txt).
- G. Farnebäck. [Two-Frame Motion Estimation Based on Polynomial Expansion](https://doi.org/10.1007/3-540-45103-X_50), 2003.
- A. Gu and T. Dao. [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752).
