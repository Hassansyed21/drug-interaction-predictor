# InteractRx: Drug–Drug Interaction Predictor

**🔗 Live demo: [drug-interaction-predictor.hsyed6712.workers.dev](https://drug-interaction-predictor.hsyed6712.workers.dev)**. Runs entirely in your browser.

A feedforward neural network that predicts **how two drugs interact**. It was trained on 191,541 drug–drug interactions from DrugBank, covering 1,701 drugs and **86 interaction types**: metabolism changes, serum-concentration changes, QTc prolongation, CNS depression, bleeding risk and more.

The live demo runs the model entirely in the browser. Add two or more drugs (type them one by one or paste a list; misspellings and common names like "aspirin" are recognised) and it checks every pair. Pairs that DrugBank documents show the recorded interaction. For any other pair, the model predicts the most likely interaction type with a confidence score.

## Results

Measured on 49,802 pairs that were held out **before** any training or feature building:

| Metric | Score |
|---|---|
| Correct interaction type (true interactions) | **96.1%** |
| Correct answer in top 3 | **99.7%** |
| Interaction vs. no known interaction | **98.5%** |
| Macro F1 across 87 classes | **0.92** |
| Naive baseline (always predict the most common type) | 24.4% |

## How it works

1. **Interaction types.** Each description becomes a template by replacing the two drug names with `#Drug1` and `#Drug2`. This gives exactly 86 interaction types, for example *"The metabolism of #Drug2 can be decreased when combined with #Drug1."*
2. **Drug features.** Each drug is described only by its known interactions: how often it appears as Drug 1 or Drug 2 in each of the 86 types (172 values), plus a 64-dimensional embedding of its interaction-partner graph from truncated SVD. That makes 236 features per drug.
3. **Pair input.** A pair is the two drug vectors joined together, 472 features in all.
4. **Model.** An MLP with layers 472 → 256 → 128 → 173 (scikit-learn, Adam, early stopping). The 173 outputs are the 86 types, the same 86 with the pair reversed, and "no known interaction". Negative examples are random pairs that never appear in DrugBank. The model scores both input orders and averages them, so the result doesn't depend on which drug comes first.
5. **No leakage.** The test pairs are removed before drug features are computed, so the model never sees the interactions it is graded on.

## Project structure

```
├── train.py                     # full pipeline: templates → features → MLP → evaluation → export
├── db_drug_interactions.csv     # DrugBank interaction data (Drug 1, Drug 2, Interaction Description)
├── metrics.json                 # held-out test results
├── requirements-ml.txt
└── web/                         # static live demo (deployable to Cloudflare Pages as-is)
    ├── index.html
    ├── predict.js               # the trained MLP, re-implemented in plain JavaScript
    ├── model.json               # weights, scaler and per-drug feature vectors
    ├── known.json               # documented DrugBank pairs (compact index triples)
    └── metrics.json
```

## Run it yourself

```bash
pip install -r requirements-ml.txt
python train.py db_drug_interactions.csv     # ~3 minutes on a laptop CPU
cd web && python -m http.server 8000         # open http://localhost:8000
```

## Deploy on Cloudflare Pages

In **Workers & Pages → Create → Pages → Connect to Git**, pick this repo and use these settings: framework preset **None**, build command left empty, build output directory **`web`**.

## Limitations

- **Not for clinical use.** This is an educational project. "No known interaction" does not mean a combination is safe.
- The model can only reason about the 1,701 drugs in the dataset, and only from their known interactions. It does not use chemical structure.
- Negative examples are random unlisted pairs. Some of them may be real interactions that DrugBank doesn't record.

## Data and license

Interaction data comes from [DrugBank](https://go.drugbank.com/), which is licensed for non-commercial use (CC BY-NC 4.0). The code is MIT licensed.

Built by **Syed Khawaja Hassan**.
