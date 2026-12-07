// The prompt injection filter, running in the browser.
// Same steps as the Python model: clean the text, cut it into character pieces (2 to 5 letters
// inside each word), weigh them with TF-IDF, and score them with Logistic Regression.
// Nothing leaves the page.

const PIF = (() => {
  let model = null;
  let index = null;

  async function load(url = "model.json") {
    const res = await fetch(url);
    return use(await res.json());
  }

  function use(data) {
    model = data;
    index = new Map();
    model.terms.forEach((t, i) => index.set(t, i));
    return model;
  }

  // Same cleaning as normalize() in pi_filter.py.
  function normalize(text) {
    let t = String(text).normalize("NFKC").toLowerCase();
    t = t.replace(/[ً-ْٰ]/g, "");        // Arabic short-vowel marks
    t = t.replace(/ـ/g, "");                       // tatweel
    t = t.replace(/[آأإ]/g, "ا");   // alef forms to bare alef
    t = t.replace(/ة/g, "ه");                 // taa marbuta to haa
    t = t.replace(/ى/g, "ي");                 // alef maqsura to yaa
    t = t.replace(/([^\n])\1{2,}/gu, "$1$1");           // at most two repeats of a character
    return t.replace(/\s+/g, " ").trim();
  }

  // Character pieces inside word boundaries, as scikit-learn's "char_wb" analyzer makes them.
  function pieces(text, minN = 2, maxN = 5) {
    const out = [];
    const words = text.toLowerCase().replace(/\s\s+/g, " ").split(/\s+/).filter(Boolean);
    for (const word of words) {
      const w = Array.from(" " + word + " ");
      for (let n = minN; n <= maxN; n++) {
        let offset = 0;
        out.push(w.slice(offset, offset + n).join(""));
        while (offset + n < w.length) {
          offset += 1;
          out.push(w.slice(offset, offset + n).join(""));
        }
        if (offset === 0) break; // a short word is counted only once
      }
    }
    return out;
  }

  // Probability that the message is a prompt injection attack.
  function probability(text) {
    const counts = new Map();
    for (const p of pieces(normalize(text))) {
      const i = index.get(p);
      if (i !== undefined) counts.set(i, (counts.get(i) || 0) + 1);
    }
    let norm = 0;
    const vals = [];
    for (const [i, tf] of counts) {
      const v = (1 + Math.log(tf)) * model.idf[i];
      vals.push([i, v]);
      norm += v * v;
    }
    norm = Math.sqrt(norm) || 1;
    let z = model.intercept;
    for (const [i, v] of vals) z += (v / norm) * model.coef[i];
    return 1 / (1 + Math.exp(-z));
  }

  // How much each word moves the score: the drop when that word is removed.
  function wordEffects(text) {
    const words = String(text).split(/\s+/).filter(Boolean);
    const full = probability(text);
    return words.map((w, k) => {
      const without = words.filter((_, j) => j !== k).join(" ");
      return { word: w, effect: full - probability(without) };
    });
  }

  function detectForm(text) {
    if (/[ء-ي]/.test(text)) return "Arabic";
    if (/[23579]/.test(text)) return "Arabized English or English";
    return "English";
  }

  return { load, use, normalize, pieces, probability, wordEffects, detectForm, get threshold() { return model.threshold; } };
})();

if (typeof module !== "undefined") module.exports = PIF;
