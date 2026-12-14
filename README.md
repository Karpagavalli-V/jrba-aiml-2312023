# Malligai Fibernet customer churn and support tickets

Use Python 3.10–3.13. From the repository root, run `python -m venv .venv`.
Activate with `source .venv/bin/activate` on Linux or macOS, or
`.venv\Scripts\activate.bat` in Windows Command Prompt.
Install dependencies with `python -m pip install -r requirements.txt`.

| Command | Purpose |
|---|---|
| `python prep.py` | Clean customer records and save the CSV and charts in `out/`. |
| `python train.py` | Compare churn models, check group recall and save `out/metrics.json`. |
| `python tickets.py "net not working since morning"` | Train on all official tickets and classify one message. |

Run `python tickets.py --evaluate` for the stratified 75/25 evaluation, confusion
matrix and top terms. This mode learns the vocabulary from training tickets only.
Predictions below 0.5 confidence go to a support agent. Tamil-only messages
lose all words during English text cleaning, so the model falls back to class frequencies.

Run the test suite with `python -m pytest -v`.
