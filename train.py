"""Drug–drug interaction type prediction (DrugBank, 86 interaction types).

Each drug is described by what it is already known to do:
  * how often it appears as Drug 1 / Drug 2 in each of the 86 interaction types
  * a 64-d embedding of its interaction-partner graph (truncated SVD)
A pair (Drug 1, Drug 2) is the concatenation of both drug vectors, and a
feedforward neural network predicts one of 87 classes: the 86 interaction
types plus "no known interaction" (randomly sampled pairs absent from the data).
Every known pair is also shown to the model in reverse order with its own
"reversed" label, so predictions do not depend on which drug is typed first.

Evaluation is honest: the test pairs are removed before any drug features
are computed, so the model never sees the pairs it is graded on.

Usage:  python train.py db_drug_interactions.csv
Outputs: metrics.json, web/model.json (the model the live site runs)
"""
import json, sys, time
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score

SEED = 42
NEG_RATIO = 0.3          # negatives per positive pair
SVD_DIM = 64
rng = np.random.default_rng(SEED)

# ---------------------------------------------------------------- data
path = sys.argv[1] if len(sys.argv) > 1 else "db_drug_interactions.csv"
df = pd.read_csv(path)
df.columns = ["d1", "d2", "desc"]

def to_template(r):
    s = r.desc
    for name, tag in sorted([(r.d1, "#Drug1"), (r.d2, "#Drug2")], key=lambda x: -len(x[0])):
        s = s.replace(name, tag)
    return s

df["template"] = df.apply(to_template, axis=1)
templates = df.template.value_counts().index.tolist()       # 86, most common first
t_index = {t: i + 1 for i, t in enumerate(templates)}        # 0 = no known interaction
df["y"] = df.template.map(t_index)

drugs = sorted(set(df.d1) | set(df.d2))
d_index = {d: i for i, d in enumerate(drugs)}
df["i1"] = df.d1.map(d_index); df["i2"] = df.d2.map(d_index)
n_drugs, n_types = len(drugs), len(templates)
print(f"{len(df)} pairs, {n_drugs} drugs, {n_types} interaction types")

# negatives: random ordered pairs never listed in either direction
known = set(zip(df.i1, df.i2)) | set(zip(df.i2, df.i1))
neg = set()
while len(neg) < int(NEG_RATIO * len(df)):
    a, b = rng.integers(0, n_drugs, 2)
    if a != b and (a, b) not in known:
        neg.add((int(a), int(b)))
neg = pd.DataFrame(list(neg), columns=["i1", "i2"]); neg["y"] = 0

pos = df[["i1", "i2", "y"]]
pos_tr, pos_te = train_test_split(pos, test_size=0.2, random_state=SEED, stratify=pos.y)
neg_tr, neg_te = train_test_split(neg, test_size=0.2, random_state=SEED)

# ---------------------------------------------------------------- drug features
def drug_features(p):
    """Features built ONLY from the positive pairs passed in."""
    c1 = np.zeros((n_drugs, n_types)); c2 = np.zeros((n_drugs, n_types))
    np.add.at(c1, (p.i1.values, p.y.values - 1), 1)
    np.add.at(c2, (p.i2.values, p.y.values - 1), 1)
    adj = sparse.coo_matrix((np.ones(len(p) * 2), (np.r_[p.i1, p.i2], np.r_[p.i2, p.i1])),
                            shape=(n_drugs, n_drugs)).tocsr()
    adj.data[:] = 1
    deg = np.asarray(adj.sum(1)).ravel() + 1
    norm = sparse.diags(1 / np.sqrt(deg)) @ adj @ sparse.diags(1 / np.sqrt(deg))
    emb = TruncatedSVD(SVD_DIM, random_state=SEED).fit_transform(norm)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9
    return np.hstack([np.log1p(c1), np.log1p(c2), emb * 10]).astype(np.float32)

def pairs_X(F, p):
    return np.hstack([F[p.i1.values], F[p.i2.values]])

def both_directions(p):
    """Add each positive pair in reverse order, labelled y + n_types."""
    rev = p[p.y > 0].rename(columns={"i1": "i2", "i2": "i1"})
    rev = rev.assign(y=rev.y + n_types)[["i1", "i2", "y"]]
    return pd.concat([p, rev], ignore_index=True)

def fit(F, train):
    train = both_directions(train)
    X = pairs_X(F, train); y = train.y.values
    scaler = StandardScaler().fit(X)
    clf = MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-4, batch_size=512,
                        learning_rate_init=1e-3, max_iter=40, early_stopping=True,
                        n_iter_no_change=4, random_state=SEED, verbose=False)
    clf.fit(scaler.transform(X), y)
    return scaler, clf

# ---------------------------------------------------------------- evaluate
t0 = time.time()
F_tr = drug_features(pos_tr)
train = pd.concat([pos_tr, neg_tr]); test = pd.concat([pos_te, neg_te])
scaler, clf = fit(F_tr, train)
P = clf.predict_proba(scaler.transform(pairs_X(F_tr, test)))
# score the order-free class: P(a,b)[type] + P(b,a)[reversed type], averaged
P_rev = clf.predict_proba(scaler.transform(pairs_X(F_tr, test.rename(columns={"i1": "i2", "i2": "i1"}))))
fwd = np.zeros((len(test), n_types + 1))
col = {c: i for i, c in enumerate(clf.classes_)}
for k in range(n_types + 1):
    a = P[:, col[k]]
    b = P_rev[:, col[k + n_types]] if k > 0 else P_rev[:, col[0]]
    fwd[:, k] = (a + b) / 2
P = fwd
pred = P.argmax(1)
yt = test.y.values
is_pos = yt > 0
metrics = {
    "test_pairs": int(len(test)),
    "accuracy_all_87_classes": accuracy_score(yt, pred),
    "macro_f1": f1_score(yt, pred, average="macro"),
    "top3_accuracy": top_k_accuracy_score(yt, P, k=3, labels=np.arange(n_types + 1)),
    "type_accuracy_on_true_interactions": accuracy_score(yt[is_pos], pred[is_pos]),
    "interaction_detection_accuracy": accuracy_score(is_pos, pred > 0),
    "majority_class_baseline": float((yt == 1).mean()),
}
print(json.dumps(metrics, indent=2), f"\ntrained in {time.time() - t0:.0f}s")
json.dump(metrics, open("metrics.json", "w"), indent=2)

# ---------------------------------------------------------------- final model on all data
F = drug_features(pos)
scaler, clf = fit(F, pd.concat([pos, neg]))
# known DrugBank pairs, stored compactly as [drug1, drug2, type] index triples
lookup = np.stack([df.i1, df.i2, df.y], 1).astype(int).ravel().tolist()
model = {
    "drugs": drugs,
    "templates": ["No known interaction"] + templates,
    "n_types": n_types,
    "classes": clf.classes_.tolist(),
    "features": np.round(F, 5).tolist(),
    "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
    "W": [np.round(w, 6).tolist() for w in clf.coefs_],
    "b": [np.round(b, 6).tolist() for b in clf.intercepts_],
}
import os; os.makedirs("web", exist_ok=True)
json.dump(model, open("web/model.json", "w"), separators=(",", ":"))
json.dump(lookup, open("web/known.json", "w"), separators=(",", ":"))
print("saved web/model.json and web/known.json")
