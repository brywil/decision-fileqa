# decision-fileqa

Typed questions about your files — pictures, PDFs, text — answered by small
**decision models** running in llama.cpp, with a generative model of comparable
visual competence as the control.

Decision models don't write text at all. You hand a llama.cpp server a *state*
(text, an image, or both) plus named questions (`noul` yes/no, `choice` from
options, `score` over ordered levels), and every answer is read from a
calibrated probability distribution in **one forward pass, zero output tokens**,
through the TypeSafe-compatible [`/v1/systemone`](docs/llama-cpp) endpoint. The
generative control answers the same questions as free text that is parsed back
into the same schema, so the two answering mechanisms stay visible side by side.

## The scripts

| script | task | default files | question set |
|---|---|---|---|
| `ask_text.py` | `text` | `samples/*.md`, `samples/*.txt` | topic, three absence tests, formality |
| `ask_image.py` | `image` | `samples/synthetic-shapes.png` | content questions + a `cows` negative control; the drawn sample gets exact-geometry questions |
| `ask_pdf.py` | `pdf-text`, `pdf-page` | invoice PDF + image PDF | text state: doc kind/amounts/due date · page images: layout questions |
| `summarize.py` | → `RESULTS.md` | — | rebuilds the answer matrix + clock tables from `results/` |
| `fetch.sh` | downloads GGUFs | — | only the files the model table needs |
| `make_samples.sh` | builds samples | — | every bundled sample's ground truth lives in `dqa_common.EXPECTED` |

Every sample is generated from checked-in sources (a drawn PNG, PostScript
printed via `ps2pdf`, two written text files), so nothing is a black box, and
nothing personal ships: put your own documents in with `--files` and the
answers are recorded unchecked.

## Quickstart

Requires: Python ≥3.12 with Pillow, the `hf` CLI, a recent llama.cpp build with
decision-model support (`/v1/systemone` — llama.cpp 1.1.x with
`server-decision.cpp`), and one of the models below (GGUFs total ~21 GB).

```sh
./fetch.sh                                   # ~21 GB into ~/models/decision-fileqa
./make_samples.sh                            # sample assets (idempotent)
python ask_text.py    --models d1-2B,gemma4-e4b
python ask_image.py   --keep-server          # warm sweeps
python ask_pdf.py     --dpi 150 --max-pages 2
python summarize.py                          # rebuilds RESULTS.md
```

**Attach mode** — point at a llama-server that is already running, locally or
on another box; nothing is started, stopped, or loaded, and no llama.cpp
checkout is needed where the scripts run:

```sh
python ask_text.py --models d1-2B --server d1-2B@http://gpu-box:8080
python ask_image.py --models d1-3B --server host:9831     # bare host:port works too
```

Before the first question, the server's own `/v1/models` metadata is validated:
a decision spec against a text-generation server, or a `d1-3B` spec over
weights whose id is not a d1-3B build, fails loudly. A quant mismatch on the
remote is fine and recorded in the results sidecar.

## The models

| name (key) | weights | decision type | port | note |
|---|---|---|---|---|
| `d1-3B` | LiquidAI/d1-3B-GGUF `Q8_0` + mmproj `F16` (3.5 GB) | `lfm2-d1` | 9831 | the Oct-2026 open release |
| `d1-2B` | LiquidAI/d1-2B-GGUF `Q8_0` + mmproj `F16` (2.2 GB) | `lfm3-d1` | 9835 | LFM3 generation: leads all open d1s, ~2-4x faster |
| `d1-omni-600M` | LiquidAI/d1-omni-600M-GGUF `F16` (0.7 GB) | `lfm2-d1-omni` | 9832 | smallest; text answers strong, image answers uncalibrated |
| `t-decision-1.4b` | zaharinea/T-Decision-1-4B-SystemOne-GGUF `Q4_K_M` + mmproj `BF16` (4.5 GB) | `pplx-decider` | 9833 | a different decision family (T-Bank, Qwen3.5 vision) |
| `gemma4-e4b` | ggml-org/gemma-4-E4B-it-GGUF `Q8_0` + mmproj `BF16` (8.5 GB) | — (generative control) | 9834 | answers the same questions as strict JSON |

Model checkpoints are governed by their own licenses (see each HF repo).

## The survey: this model class, late 2026

The class is "System One"-style decision models — non-generative, typed
answers, calibrated probabilities, one pass. TypeSafe's proprietary **Jev**
started it; a wave of open reproductions followed within weeks, and llama.cpp
now serves most of them behind `/v1/systemone` (arch names from llama.cpp's
`common.h`):

| model | origin | date | base | arch |
|---|---|---|---|---|
| d1-3B | Liquid AI | 2026-10-07 | LFM2.5-VL-3B | `lfm2-d1` |
| d1-omni-600M | Liquid AI | 2026-10-07 | LFM2.5-Encoder-350M | `lfm2-d1-omni` |
| d1-2B / d1-Omni-2B | Liquid AI | 2026-10-27 | LFM3-VL / LFM3-Omni | `lfm3-d1(-omni)` |
| openjev, OpenJev-Flash-9B, OpenJev-1.1, OpenJev-2 | openjev (open Jev) | 2026-09→ | Qwen3.5→Qwen4 | `openjev` |
| decider-2b/4b/35b-a3b | Mapika | 2026-09→ | Qwen3.5 | — (own runtime) |
| T-Decision-1-4B | t-tech (T-Bank) | 2026-12 | Qwen3.5 vision | `pplx-decider` |
| granite-switch | IBM | 2026 | Granite | `granite-switch` |
| cloudflare-clef(+omni) | Cloudflare | 2026 | — | `clef` |
| h2o-lightning | H2O.ai | 2026 | — | `h2o-lightning` |
| minicpm-ocr-jev | OpenBMB | 2026 | MiniCPM | `minicpm-ocr-jev` |
| hosted: d1.2 / d1.2-ultra / d1.3 / d1.3-ultra | Liquid AI | 2026-11→ | — | API |

Decision Index 0.2.1 (from the d1 card): Winnow-12B 50.02 · **d1-3B 48.57** ·
Decider 35B-A3B 47.11 · Decider 4B 40.70 · Decider 2B 28.97 · d1-omni-600M 15.95.
The LFM3-generation d1-2B leads all open models on Decision Index v0.3 (51.1)
and is the default recommendation here.

What the class buys (Liquid's numbers + our runs): tens-of-milliseconds
decisions with **zero output tokens**, calibrated `P(option)` that a pipeline
can threshold without an eval, and a schema a pipeline can wire to directly.
What it doesn't buy: free text (these models cannot chat), knowledge at small
sizes, and unconditional calibration — quantization moves temperatures around,
and confidently wrong scores exist at every size. The web UIs and the survey
here exist to make those trade-offs measurable on your own files.

## Defining arbitrary questions

`--questions FILE` takes a JSON spec validated before any model loads. Two
shapes (full details in the README section below, examples in `examples/`):

```jsonc
// uniform — same questions for every file
{
  "has_lettering": {"type": "noul", "instructions": "Does the image contain any lettering?"},
  "subject": {"type": "choice", "instructions": "What is the main subject?",
              "criteria": {"people": "One or more people", "object": "A crafted object"}},
  "warmth":  {"type": "score", "instructions": "How warm is the palette?",
              "criteria": ["Cold, blue-dominant", "Mixed", "Warm, yellow/red-dominant"]}
}
```

Per-file rules with `"default"` and optional `"expected"` answers (which become
the ✓/✗ marks in RESULTS.md) work like this — see `examples/per-file.pdf-page.json`:

```jsonc
{
  "default": {"questions": {"is_invoice": {"type": "noul",
                                "instructions": "Is this document an invoice or bill?"}}},
  "doc_invoice.ps-1.jpg": {
    "questions": {"is_invoice": {"type": "noul",
                      "instructions": "Is this document an invoice or bill?"},
                  "has_amounts": {"type": "noul",
                      "instructions": "Are money amounts printed on it?"}},
    "expected": {"is_invoice": true, "has_amounts": true}
  }
}
```

Rules match by full path, then basename; PDF-page rules may also be keyed by
the source PDF. Specs are validated before any server starts — wrong types,
missing criteria, scores outside 2–10 levels, or more than 255 options fail
with the question's name in the message. All three scripts also take
`--questions`/`--page-questions` (ask_pdf) and `--files`; arbitrary files are
recorded unchecked — a wrong expectation is a bug in your spec, so only assert
what you have verified.

Writing questions for these models, three lessons from running them daily:
write **option descriptions, not slugs** ("Nine or more people", not "many" —
it is how the d1 models calibrate, and why the control once counted nine
people as a smaller bucket); **one binary `noul` per yes/no question**, whose
instructions name the evidence ("a banner with visible lettering", not "looks
like a venue"); and expect small model's **score levels to print as near-integers**
— that sharpness is a feature, a fractional level usually means the model
couldn't place the state.

## The web UIs

Two local web apps built on the same machinery (`WEBUI.md` has the full tour):
`webui.py` (v1: in-page question builder, free-text chat with the control)
and `webui2.py` (v2: multipart `curl`-parity endpoint, one question per ask,
settings that persist, and a relay to test any multipart endpoint). Both serve
the same five models, enforce one-model-resident, keep uploads entirely local,
and v2 additionally accepts `--server d1-2B@http://gpu-box:8080` to attach at
their backend to a llama-server you manage elsewhere.

## Machine notes

- `DQA_LLAMA_SERVER` (or `--llama-server`) points at a llama-server binary; a
  plain `llama-server` on PATH is found automatically. `DQA_MODELS_DIR`
  overrides where the GGUFs live (default `~/models/decision-fileqa`).
- Registry ports are fixed per model: 9831, 9832, 9835 (decision), 9833
  (decision), 9834 (control). A live matching server on its port is reused;
  a mismatching one aborts with the reason.
- One model resident at a time. On unified-memory machines (GB10-class DGX
  Spark and friends) over-allocation does not fail as a clean OOM; the scripts
  check `MemAvailable` before every cold load.
- Ground truth exists only for the bundled samples (`dqa_common.EXPECTED`);
  the drawn shapes image is exact by construction because the drawing code and
  the expectations live in the same directory.

## Licensing

Code: MIT (see `LICENSE`). Model **checkpoints** downloaded by `fetch.sh` are
separate works with their own terms — check each Hugging Face repo card.
