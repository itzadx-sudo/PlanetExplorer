# Lumina (formerly PlanetExplorer)

Lumina uses a neural network to sort exoplanet signals from NASA’s Kepler mission into **Confirmed** planets, **Candidates** and **False Positives**. It was built for the 2025 NASA Space Apps Challenge, *A World Away: Hunting for Exoplanets with AI*.

## How it works

### Analyze the Kepler dataset

Open Lumina and select **Analyze Dataset**. The model classifies 957 Kepler Objects of Interest (KOIs) that it didn’t see during training. Each one is a dip in a star’s brightness that might be a planet passing in front of it.

![Lumina’s analysis screen while the Kepler dataset loads](./docs/images/lumina-analysis.jpg)

### Review the results

The results dashboard counts how many signals the model put in each group. Filter to one group, or step through the signals one at a time.

### Check a prediction

Each signal shows how confident the model is, with a **High**, **Medium** or **Low** label. Download a report for one signal or export every prediction as a CSV.

![Lumina’s results dashboard showing class totals, a candidate prediction with its confidence and margin, and export controls](./docs/images/lumina-results.jpg)

## Platforms

| Platform | Requirements | Training backend |
| --- | --- | --- |
| macOS | Apple Silicon, Python 3.11 | MLX |
| Linux | Python 3.11, NVIDIA GPU optional | PyTorch on CUDA, or CPU |

Training and predictions run on your own machine. The Kepler data and a trained model come with
the project, so Lumina doesn’t need to download anything to run.

## Setup

1. Install Python 3.11.
2. Create an environment and install the dependencies:

   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. From the project folder, run:

   ```bash
   python app.py
   ```

4. Lumina opens in your browser at [localhost:8080](http://localhost:8080).

Lumina starts in seconds, using the trained model in `artifacts/` and the Kepler data in `data/`.
If either one is missing, `app.py` downloads the data or trains a new model first, which takes a few
minutes.

## Commands

| Command | Action |
| --- | --- |
| `python app.py` | Start Lumina with the saved model |
| `python app.py --retrain` | Train a new model and start Lumina with it |
| `python app.py --redownload --retrain` | Download the latest Kepler data, then train a new model on it |
| `python app.py --port 9000` | Use a different port |
| `python app.py --no-browser` | Don’t open the browser automatically |

When you download the data again, always retrain too. The saved model only matches the data it was
trained on. Press **Ctrl+C** to stop Lumina.

## Version history

- October 2025: first version, built as PlanetExplorer during the NASA Space Apps Challenge.
- May 2026: interface and model accuracy improvements.
- December 2026: renamed to Lumina, with one command that downloads, trains and starts the app.

## Testing

macOS passed our tests. Testing checked the data download, training, reusing a saved model, and
predictions on all 957 test signals. Linux has not been tested yet.

| Platform | Tested setup | Result |
| --- | --- | --- |
| macOS | macOS 27.2.1 on Apple Silicon, using Python 3.11, MLX 0.32.5 and PyTorch 2.1.0 | Passed |

In that test run, the model classified 91.1% of the test signals correctly. It caught 99% of false
positives. Telling Confirmed planets from Candidates is harder, because the difference often depends
on follow-up observations that the Kepler measurements don’t include.
