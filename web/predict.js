// Runs the trained scikit-learn MLPClassifier in plain JavaScript.
// Weights, scaler and per-drug feature vectors are exported by train.py into model.json.
(function (root) {
  function forward(m, x) {
    let h = x.map((v, i) => (v - m.mean[i]) / m.scale[i]);
    for (let L = 0; L < m.W.length; L++) {
      const W = m.W[L], b = m.b[L], out = b.slice();
      for (let i = 0; i < h.length; i++) {
        const hi = h[i];
        if (hi === 0) continue;
        const row = W[i];
        for (let j = 0; j < out.length; j++) out[j] += hi * row[j];
      }
      h = L < m.W.length - 1 ? out.map(v => (v > 0 ? v : 0)) : out;
    }
    const mx = Math.max(...h), e = h.map(v => Math.exp(v - mx)), s = e.reduce((a, c) => a + c, 0);
    return e.map(v => v / s);
  }
  // Probabilities for the ordered pair (a, b), indexed like m.classes
  function predictOrdered(m, a, b) {
    return forward(m, m.features[a].concat(m.features[b]));
  }
  // Order-free ranking. Classes 1..n are "type t with a first", n+1..2n are the
  // same types with the pair reversed. Averaging both input orders makes the
  // result independent of which drug was typed first; scores sum to 1.
  function rank(m, a, b, k) {
    const ab = predictOrdered(m, a, b), ba = predictOrdered(m, b, a);
    const n = m.n_types, col = {};
    m.classes.forEach((c, i) => (col[c] = i));
    const p = (arr, c) => (c in col ? arr[col[c]] : 0);
    const out = [{ cls: 0, first: a, second: b, p: (p(ab, 0) + p(ba, 0)) / 2 }];
    for (let t = 1; t <= n; t++) {
      out.push({ cls: t, first: a, second: b, p: (p(ab, t) + p(ba, t + n)) / 2 });
      out.push({ cls: t, first: b, second: a, p: (p(ab, t + n) + p(ba, t)) / 2 });
    }
    return out.sort((x, y) => y.p - x.p).slice(0, k || 3);
  }
  function describe(m, cls, first, second) {
    return m.templates[cls].split('#Drug1').join(m.drugs[first]).split('#Drug2').join(m.drugs[second]);
  }
  const api = { forward, predictOrdered, rank, describe };
  if (typeof module !== 'undefined') module.exports = api; else root.DDIModel = api;
})(this);
