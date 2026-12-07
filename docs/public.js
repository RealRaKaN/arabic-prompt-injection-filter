// The public filter: ProtectAI DeBERTa-v3 prompt injection guard (v2), run in the browser with
// transformers.js. It is downloaded from Hugging Face only when it is selected (about 740 MB),
// and the browser keeps it for later visits. Used as published, with its 0.5 threshold.

const PUBLIC = (() => {
  const MODEL_ID = "protectai/deberta-v3-base-prompt-injection-v2";
  const LIB = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
  let tok = null, model = null, attackIndex = 1, loading = null;

  function load(onProgress) {
    if (loading) return loading;
    loading = (async () => {
      const T = await import(LIB);
      const progress_callback = (e) => { if (onProgress) onProgress(e); };
      tok = await T.AutoTokenizer.from_pretrained(MODEL_ID, { progress_callback });
      model = await T.AutoModelForSequenceClassification.from_pretrained(MODEL_ID, { dtype: "fp32", progress_callback });
      const labels = model.config.id2label || { 0: "SAFE", 1: "INJECTION" };
      for (const [i, name] of Object.entries(labels)) if (/INJ/i.test(name)) attackIndex = Number(i);
    })();
    loading.catch(() => { loading = null; });
    return loading;
  }

  // Probability of the INJECTION class. Text longer than 512 tokens is cut, as in the Python code.
  async function probability(text) {
    const enc = tok(text, { truncation: true, max_length: 512 });
    const { logits } = await model(enc);
    const l = Array.from(logits.data);
    const m = Math.max(...l);
    const e = l.map((x) => Math.exp(x - m));
    return e[attackIndex] / e.reduce((a, b) => a + b, 0);
  }

  return { load, probability, threshold: 0.5, get ready() { return model !== null; } };
})();
