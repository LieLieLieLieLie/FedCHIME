# FedCHIME

Code for the paper **"From local errors to regional uncertainty: Synchronized sketches for federated spatio-temporal forecasting"**.

FedCHIME is a fusion layer that is added to a trained federated forecaster. It turns the forecasts of separate sensor owners into a joint predictive law, from which the uncertainty of any region follows.

1. **Whitening.** At fitting time each owner uses its local covariance to whiten pairs of past innovations and forecast errors from historical windows. At prediction time only information available at the forecast origin is used.
2. **Synchronized sketch.** Every owner multiplies its whitened scores by random numbers that are generated from a shared key and the public time stamp, and uploads the resulting matrix. Inner products of two sketches are unbiased estimates of the empirical moments between owners.
3. **Common shocks.** The server factorizes the off-diagonal blocks. A cutoff and weights that follow a spiked-matrix model select the common shocks.
4. **Online fusion.** At every forecast origin the owners upload a short information vector. The server adds the vectors and returns the estimate of the shocks, which corrects the forecasts and couples the owners.

The sketches carry no formal privacy guarantee.

## Installation

The experiments require Python 3.9 and an NVIDIA GPU with a CUDA 11.8 compatible driver. We tested the code on Windows 10 with Python 3.9.16 and a GeForce RTX 4080 (16 GB). Other operating systems have not been tested.

Clone the repository and create a virtual environment using Python 3.9.

```
git clone https://github.com/LieLieLieLieLie/FedCHIME.git
cd FedCHIME
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell, `.venv\Scripts\activate.bat` in Command Prompt, or `source .venv/bin/activate` in Bash on Linux. Then install the dependencies and check CUDA.

```
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The last command should print `2.0.0+cu118 True`. `requirements.txt` names the package index with the CUDA build of PyTorch; the default index does not provide it for Windows.

`python tests.py quick` checks the algebra of the method within seconds. It needs neither data nor trained networks.

## Data

The five public datasets use these eight files in `data/raw`.

| Data set | File in `data/raw` | Size | Source |
|---|---|---|---|
| METR-LA | `METR-LA.csv` | 72.8 MB | [Zenodo 5146275](https://zenodo.org/records/5146275) |
| METR-LA | `graph_sensor_locations.csv` | 6 kB | [DCRNN, `data/sensor_graph`](https://github.com/liyaguang/DCRNN/blob/82922c830800ca7aeaf53acc412a6d2cf7e56055/data/sensor_graph/graph_sensor_locations.csv) |
| PEMS-BAY | `PEMS-BAY.csv` | 85.7 MB | [Zenodo 5146275](https://zenodo.org/records/5146275) |
| PEMS-BAY | `PEMS-BAY-META.csv` | 44 kB | [Zenodo 5146275](https://zenodo.org/records/5146275) |
| KnowAir | `KnowAir.npy` | 309.7 MB | [Zenodo 23339627](https://zenodo.org/records/23339627) |
| KnowAir | `city.txt` | 7 kB | [PM2.5-GNN, `data`](https://github.com/shuowang-ai/PM2.5-GNN/blob/2b246ed2ecfc6b143dcdb852081e0b4a25e4174d/data/city.txt) |
| Solar | `solar_AL.txt.gz` | 8.7 MB | [multivariate-time-series-data, `solar-energy`](https://github.com/laiguokun/multivariate-time-series-data/blob/7f402f185cc2435b5e66aed13a3b560ed142e023/solar-energy/solar_AL.txt.gz) |
| Electricity | `electricity.txt.gz` | 18.0 MB | [multivariate-time-series-data, `electricity`](https://github.com/laiguokun/multivariate-time-series-data/blob/7f402f185cc2435b5e66aed13a3b560ed142e023/electricity/electricity.txt.gz) |

Run the following command from the repository root.

```
python download_data.py
```

The script creates the folder, downloads missing files from Zenodo and pinned GitHub commits, and checks the SHA-256 digest of each file. Re-run the command to resume an interrupted download. For manual downloads, use the links above, keep the archives compressed, and run `python download_data.py --check` to verify the files. The datasets remain subject to their providers' terms.

## Running the experiments

Run all ten stages in order from the repository root. The pipeline creates the output directories automatically.

```
python pipeline.py --workers 2
```

| Stage | Content | Output in `outputs/` |
|---|---|---|
| 0 | `main`: trains 9 backbones on 5 data sets with 5 seeds; each alone, with local correction, and with the fusion layer; FHF | `models/ckpt`, `models/main_*.jsonl` |
| 1 | `same`: fusion rules on identical forecasts | `models/same_*.jsonl` |
| 2 | `ablation` | `models/ablation_*.jsonl` |
| 3 | `events`: Brier scores of joint threshold events | `models/events_*.jsonl` |
| 4 | numerical checks of the theory; data of the figures | `models/theory.pkl`, `models/post_*.pkl` |
| 5 | `scale`: number of owners and assignment of the sensors (trains further networks) | `models/scale_*.jsonl` |
| 6 | `sweep`: sketch width, noise, missing events, clocks, participation, constants | `models/sweep_*.jsonl` |
| 7 | Monte Carlo error of the energy score | `models/mc_error.json` |
| 8 | timing of the fusion layer | `models/cost.json` |
| 9 | aggregation, block bootstrap, tables, figures, all quoted numbers | `rescore.json`, `models/bootstrap.json`, `tables/`, `figures/`, `facts.txt` |

`--first` and `--last` select stages. Finished runs and trained networks are found again after an interruption, so the same command continues the work. Each process writes a log to `outputs/logs`. The environment variable `CHIME_RESULTS` selects another output folder.

The pipeline targets a memory budget of 90% of the GPU, including other applications. With less than 16 GB, start with `--workers 1`.

After stage 0, `python tests.py` also checks with the trained networks that no forecast uses later origins, that sensor-level results do not depend on the joint coupling, and that the validation losses stored with the checkpoints are reproduced.

After stages 0 and 4, run the additional numerical checks with the same output folder.

```bash
python check_theory.py
```

For the validation-selected backbone at seed 0 on each network, the script compares predicted relative standard deviations with the 200 repeated sketches saved by stage 4 for each width. It uses the fixed horizon-12 direction in Fig. 9(e), before spectral fitting. The Monte Carlo estimates are printed for comparison, without a pass/fail threshold.

The script also conditions the fitted Gaussian by a dense solve at four test origins per network. It checks the unscaled conditional mean and covariance against additive fusion, then compares calibrated total variances across all 12 horizons using all sensors and the causal scale history. These checks use saved checkpoints and require no retraining.

After stage 0, you can repeat a single comparison using saved networks.

```
python run_all.py --suite same --datasets KnowAir --seeds 0
```

The commands below regenerate the reported analyses using the outputs of stages 0 through 8.

```
python rescore.py
python infer.py
python tables.py
python plots.py
python facts.py
```

To draw selected figures, run `python plots.py fig_gain fig_rules` with the desired figure names. Figures 1 and 2 are separate schematic illustrations.

## Files

| File | Content |
|---|---|
| `chime.py` | multipliers, sketches, spectral cutoff, additive online fusion |
| `fusion.py` | fit and calibration of the layer, joint laws, regional quantities, scores |
| `fl.py` | federated training of the nine backbones |
| `fhf.py` | federated hierarchical forecasting with MinT reconciliation from raw residuals |
| `data.py`, `download_data.py` | data sets, owners, windows; download and checksums |
| `suites.py`, `run_all.py`, `pipeline.py` | job lists, resumable runner, complete workflow |
| `theory.py`, `check_theory.py`, `post.py`, `cost.py`, `mc_error.py` | checks of the theory, data of the figures, timing, Monte Carlo error |
| `rescore.py`, `infer.py` | aggregation without empty targets, paired moving-block bootstrap |
| `tables.py`, `plots.py`, `facts.py` | tables, figures, and numbers of the paper |
| `pilot_autofed.py` | validation comparison of two normalizations for AutoFed (`python pilot_autofed.py`, trains ten networks) |
| `tests.py`, `gpu.py`, `paths.py` | acceptance tests, memory limit, folders |

## Notes on reproducibility

- The baselines are re-implementations of the central federated mechanism of the cited papers on one common network architecture. They are not the code released by the original authors, and the results do not rank the original models.
- Seeds are fixed, but training on a GPU is not bitwise deterministic. Newly trained networks give scores that differ slightly from the printed ones.
- Every result carries a fingerprint of the evaluation code and configuration and the hash of its checkpoint. The scripts for tables and figures refuse to combine results of different code versions.
- `rescore.py` removes targets without any reading (they occur in METR-LA) from the energy score and the Brier score. Tables, figures, and quoted numbers use its values.
- The figures use Times New Roman if it is installed and a similar font otherwise.

## License

[MIT](LICENSE). The license covers the code only, not the data sets.
