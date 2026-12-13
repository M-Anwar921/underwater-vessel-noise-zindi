# Underwater Vessel Noise Challenge (Zindi): simulation-trained estimation of added-vessel energy share

Entry for the Zindi *Underwater Vessel Noise Challenge* (French Embassy in South Africa / SAEON / SANBI).
For each 15-minute window of 25 third-octave bands (31.6 Hz to 7.94 kHz), predict `share_added_vessel`, the fraction of total linear
energy contributed by a controlled added vessel passage, and `score_added_vessel`, a presence evidence score.
The leaderboard metric is 1 - RMSE on `share_added_vessel`.

## Idea

The competition supplies no labels. We build labelled training windows by adding real recorded vessel passages to real South African
background windows at random signal-to-noise ratios, and compute the share with the official formula (added energy / mixture energy over
observed cells, in linear units). Models trained on these mixtures are then applied to the real test windows. Test.csv is used for inference only.

Models:
- **LightGBM** on 144 fixed per-window features (regression for the share, classifier for presence).
- **CNN** (about 74k parameters): three 3x3 conv layers (32, 64, 64 filters) with batch norm and ReLU, global average and max pooling, a 128-unit dense layer, two heads.
- Predictions are multiplied by 0.3 (see "Disclosures").

Best public score: 0.8084 (LightGBM, x0.3). A CNN/LightGBM blend scored 0.8081.

## Run order (Google Colab, data in Drive folder `MyDrive/maritime_data`)

1. `maritime_templates_converter_strict.ipynb`: downloads the VTUAD strict-interval vessel archive and writes `templates_strict.npz` to Drive.
2. `maritime_colab_v6.ipynb`: builds real background windows, runs the simulator, trains LightGBM (variant D), writes submission files.
3. `maritime_cnn.ipynb` (GPU runtime): trains the CNN on fresh simulated mixtures each epoch, saves `models/cnn_state.pt`, writes the CNN and blend submissions.
   `maritime_cnn_v2.ipynb` is the same with interferer vessels added to the backgrounds (saves `cnn2_state.pt`).
4. `maritime_writeup_analysis.ipynb`: tables and figures on real unlabelled windows (uses LightGBM models if present, otherwise the CNN).

Seeds are fixed and cuDNN runs in deterministic mode. Required packages are standard: numpy, pandas, scikit-learn, lightgbm, torch, matplotlib, pyarrow.

## Data

Not included in this repository.

- **Competition data** (Zindi): unlabelled 1-minute acoustic records from 10 South African sites, Test.csv, stations.csv. Used under the competition rules; download from the competition page.
- **External data (declared):** VTUAD, Zenodo record 23037895, v1.3.2, strict-interval vessel WAV archive (3 zip parts, 509 clips), CC BY 4.0,
  derived from Ocean Networks Canada recordings. Converted to 25-band power with 2-second Hann segments, mean removed, one-sided PSD integrated over
  deci-decade bands, 30-segment mean per minute, complete minutes only. Result: 349 passage templates.
- No pretrained models are used.

## Disclosures

- No training example, template or model parameter was derived from Test.csv.
- After a descriptive comparison of test-window statistics with real windows, the simulator's level and variability ranges were widened (version 5 onward).
- The scale factor 0.3 was chosen using public leaderboard scores of rescaled copies of the same predictions.

## Limitations

The remaining error is dominated by the mismatch between simulated mixtures and the real test windows (louder, more transient). Changing the model
family (LightGBM or CNN) did not help. See the write-up for details.

## Licence

Code: MIT. Data: see the licences above (VTUAD is CC BY 4.0; competition data is subject to the competition rules).

## Acknowledgements

Zindi, the French Embassy in South Africa, SAEON and SANBI for the challenge and data; the VTUAD authors and Ocean Networks Canada.
