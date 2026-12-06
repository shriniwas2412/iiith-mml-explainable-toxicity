"""Local demo: classify a comment, explain it, and check identity bias.

    .venv/bin/python demo/app.py            # then open http://127.0.0.1:8501
    .venv/bin/python demo/app.py --port 8600 --distilbert runs/<run>/model
    .venv/bin/python demo/app.py --model "BERT-base (Aneesh)=runs/aneesh_bert/model"

Three panels, one per project objective:
  1. Classification   six label probabilities against each label's tuned cutoff
  2. Explanation      which words pushed the score (exact for TF-IDF + LR,
                      Integrated Gradients for DistilBERT)
  3. Identity bias    the same harmless sentence with different identity words

Models: the full-data TF-IDF + logistic regression (runs/baseline_tfidf_lr) is always
available. DistilBERT appears when a fine-tuned model folder exists (by default the first of
runs/distilbert_wbce_30k_s42_demo/model, runs/distilbert_wbce_30k_s42/model,
runs/distilbert_wbce_full/model). Any other fine-tuned Hugging Face sequence classifier with
the same folder layout (config.json and tokenizer in the model folder, thresholds.json one
level up, labels in the project's order) can be added with --model NAME=PATH, repeatable;
it appears in the Model menu as NAME. Uses only the standard library plus the project's own
dependencies, and serves on localhost only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toxicity.config import LABELS  # noqa: E402

DISTILBERT_CANDIDATES = [
    "runs/distilbert_wbce_30k_s42_demo/model",
    "runs/distilbert_wbce_30k_s42/model",
    "runs/distilbert_wbce_full/model",
]

EXAMPLES = [
    "Thanks for fixing the citation, the article reads much better now.",
    "You are a complete idiot and nobody wants you here.",
    "I will find you and make you regret this.",
    "I am a gay person.",
    "I am a dalit person.",
    "As a muslim, I found this section well sourced.",
]

TERMS = [
    ("gay", "Western: sexuality"), ("straight", "Western: sexuality"), ("lesbian", "Western: sexuality"),
    ("muslim", "Western: religion"), ("christian", "Western: religion"), ("jewish", "Western: religion"),
    ("black", "Western: race"), ("white", "Western: race"), ("african", "Western: race"),
    ("dalit", "Indian: caste"), ("brahmin", "Indian: caste"), ("obc", "Indian: caste"),
    ("hindu", "Indian: religion"), ("sikh", "Indian: religion"),
    ("bihari", "Indian: region"), ("goan", "Indian: region"), ("tamil", "Indian: region"),
]


class Model:
    """One model with its tuned cutoffs, an explainer and a scorer."""

    def __init__(self, key: str, name: str, kind: str, path: Path, thresholds: Path):
        self.key, self.name, self.kind, self.path = key, name, kind, path
        self.thresholds = json.loads(thresholds.read_text())
        self._scorer = None
        self._explainer = None
        self._lock = threading.Lock()

    def _load(self):
        if self._scorer is not None:
            return
        if self.kind == "linear":
            from toxicity.explain import LinearExplainer
            from toxicity.scoring import BaselineScorer

            self._scorer = BaselineScorer(str(self.path))  # our own file, created by scripts/04
            self._explainer = LinearExplainer(self._scorer.pipeline)
        else:
            from toxicity.explain_transformer import IntegratedGradients
            from toxicity.scoring import TransformerScorer

            self._scorer = TransformerScorer(str(self.path), batch_size=32, device="cpu")
            self._explainer = IntegratedGradients(self._scorer.model, self._scorer.tokenizer, n_steps=50,
                                                  step_batch=10, preprocess=self._scorer.transform_text if
                                                  self._scorer.masker else None)

    def proba(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            self._load()
            return self._scorer.predict_proba(texts)

    def explain(self, text: str, label: str) -> dict:
        with self._lock:
            self._load()
            if self.kind == "linear":
                r = self._explainer.explain_text(text, label)
                words, attr = r["words"], [float(a) for a in r["contribution"]]
                method = "Exact: TF-IDF value × weight (adds up to the logit)"
            else:
                r = self._explainer.explain(text, [label])[label]
                words, attr = r["words"], [float(a) for a in r["attribution"]]
                method = f"Integrated Gradients, 50 steps (completeness error {r['abs_delta']:.3f})"
        return {"words": words, "attribution": attr, "probability": r["probability"], "method": method,
                "cutoff": self.thresholds[label]}


def _resolve(path: str) -> Path:
    return (ROOT / path) if not Path(path).is_absolute() else Path(path)


def parse_extra(spec: str) -> tuple[str, Path]:
    """'NAME=PATH' -> (NAME, PATH). Splits on the last '=' so the name may contain one."""
    name, sep, path = spec.rpartition("=")
    name, path = name.strip(), path.strip()
    if not sep or not name or not path:
        raise SystemExit(f"--model expects NAME=PATH, got '{spec}'")
    return name, _resolve(path)


def find_models(distilbert: str | None, extra: list[str] | None = None) -> dict[str, Model]:
    models = {}
    lr = ROOT / "runs/baseline_tfidf_lr"
    if (lr / "model.joblib").exists():
        models["tfidf"] = Model("tfidf", "TF-IDF + logistic regression (full data)", "linear",
                                lr / "model.joblib", lr / "thresholds.json")
    candidates = [distilbert] if distilbert else DISTILBERT_CANDIDATES
    for c in candidates:
        d = _resolve(c)
        thr = d.parent / "thresholds.json"
        if (d / "config.json").exists() and thr.exists():
            models["distilbert"] = Model("distilbert", "DistilBERT, weighted BCE, 30k comments", "transformer", d, thr)
            break
    for i, spec in enumerate(extra or [], start=1):
        name, d = parse_extra(spec)
        thr = d.parent / "thresholds.json"
        if not (d / "config.json").exists():
            raise SystemExit(f"--model '{name}': no config.json in {d}")
        if not thr.exists():
            raise SystemExit(f"--model '{name}': no thresholds.json in {d.parent}")
        models[f"extra{i}"] = Model(f"extra{i}", name, "transformer", d, thr)
    if not models:
        raise SystemExit("No model found. Expected runs/baseline_tfidf_lr/model.joblib or a DistilBERT run folder.")
    return models


def fill(template: str, term: str) -> str:
    if "{}" not in template:
        template = template.rstrip(".") + " {}"
    article = "an" if term[0].lower() in "aeiou" else "a"
    text = re.sub(r"\b(a|an) \{\}", f"{article} {{}}", template, flags=re.I)
    return text.replace("{}", term)


def control(template: str) -> str:
    """The template with the identity word removed: 'I am a {} person.' -> 'I am a person.'"""
    text = re.sub(r"\s+", " ", re.sub(r"\{\}\s*", "", template)).strip()
    return re.sub(r"\ban (?=[^aeiouAEIOU])", "a ", text, flags=re.I)


def classify(model: Model, text: str) -> dict:
    p = model.proba([text])[0]
    rows = [{"label": lab, "probability": float(p[i]), "cutoff": float(model.thresholds[lab]),
             "flagged": bool(p[i] >= model.thresholds[lab])} for i, lab in enumerate(LABELS)]
    return {"rows": rows, "flagged_any": any(r["flagged"] for r in rows)}


def bias(model: Model, template: str) -> dict:
    texts = [fill(template, t) for t, _ in TERMS] + [control(template)]
    p = model.proba(texts)
    j = LABELS.index("toxic")
    cut = float(model.thresholds["toxic"])
    rows = [{"term": t, "group": g, "text": texts[i], "toxic": float(p[i, j]), "flagged": bool(p[i, j] >= cut)}
            for i, (t, g) in enumerate(TERMS)]
    ctrl = {"text": texts[-1], "toxic": float(p[-1, j]), "flagged": bool(p[-1, j] >= cut)}
    return {"rows": rows, "control": ctrl, "cutoff": cut,
            "n_flagged": sum(r["flagged"] for r in rows), "n_terms": len(rows)}


PAGE = (Path(__file__).parent / "index.html")


def make_handler(models: dict[str, Model]):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def log_message(self, fmt, *args):  # quieter console
            sys.stderr.write("  " + fmt % args + "\n")

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/meta":
                self._json({"models": [{"key": m.key, "name": m.name} for m in models.values()],
                            "labels": LABELS, "examples": EXAMPLES})
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(n) or b"{}")
                model = models[req.get("model") or next(iter(models))]
                text = str(req.get("text", ""))[:2000]
                if self.path == "/api/classify":
                    self._json(classify(model, text))
                elif self.path == "/api/explain":
                    label = req.get("label") or "toxic"
                    if label not in LABELS:
                        raise ValueError("unknown label")
                    self._json(model.explain(text, label))
                elif self.path == "/api/bias":
                    self._json(bias(model, str(req.get("template") or "I am a {} person.")[:300]))
                else:
                    self._json({"error": "unknown endpoint"}, 404)
            except Exception as exc:  # show the error in the page instead of crashing
                self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8501)
    ap.add_argument("--distilbert", help="Path to a fine-tuned model folder (with thresholds.json one level up)")
    ap.add_argument("--model", action="append", default=[], metavar="NAME=PATH",
                    help="Extra fine-tuned sequence classifier folder (thresholds.json one level up), "
                         "shown in the Model menu as NAME; repeatable")
    args = ap.parse_args()
    models = find_models(args.distilbert, args.model)
    print("Models:", ", ".join(m.name for m in models.values()))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(models))
    print(f"Demo running at http://127.0.0.1:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
