# decision-fileqa

Typed questions about your files — pictures, PDFs, text — answered by small
**decision models**, with a generative model of comparable visual competence as
the control. The preferred backend is **Ollama** (`/v1/systemone` since
v0.35), and the scripts discover whatever it serves; llama.cpp, vLLM-style
OpenAI-compatible servers, and a canned download manifest are all supported
behind the same discovery layer.

Decision models don't write text. You hand the server a *state* (text, an
image, or both) plus named questions (`noul` yes/no, `choice` from options,
`score` over ordered levels), and every answer is read from a calibrated
probability distribution in **one forward pass, zero output tokens**, through
the TypeSafe-compatible `/v1/systemone` endpoint. The generative control
answers the same questions as free text parsed back into the same schema, so
the two answering mechanisms stay visible side by side.

## The scripts

| script | task | default files | question set |
|---|---|---|---|
| `ask_text.py` | `text` | `samples/*.md`, `samples/*.txt` | topic, three absence tests, formality |
| `ask_image.py` | `image` | `samples/synthetic-shapes.png` | content questions + a `cows` negative control; the drawn sample gets exact-geometry questions |
| `ask_pdf.py` | `pdf-text`, `pdf-page` | invoice PDF + image PDF | text state: doc kind/amounts/due date · page images: layout questions |
| `summarize.py` | → `RESULTS.md` | — | rebuilds the answer matrix + clock tables from `results/` |
| `fetch.sh` | canned downloads | — | optional fallback set (see Backends) |
| `make_samples.sh` | builds samples | — | every bundled sample's ground truth lives in `dqa_common.EXPECTED` |

Samples are generated from checked-in sources (a drawn PNG, PostScript printed
via `ps2pdf`, two written text files), so nothing is a black box. Add your own
documents with `--files`; answers for arbitrary files are recorded unchecked.

**Requirements**: Python ≥3.9, `py -m pip install -r requirements.txt` (Pillow is the
only pip dependency), for the PDF passes: `py -m pip install pypdfium2` (pip,
no system binaries) or poppler's `pdftotext`/`pdftoppm` on PATH
(`apt install poppler-utils` / `brew install poppler` / `scoop install poppler`),
and one reachable backend — Ollama
≥0.35 for `/v1/systemone` (vision-capable decision models on ≥0.40), a
llama.cpp ≥1.1 build with `server-decision.cpp`, or any OpenAI-compatible
server for the control side. `ollama pull` handles the Ollama side; `fetch.sh`
is only for the canned fallback set.

## Backends: discovery first, Ollama preferred

```sh
# ollama path (recommended): one pull, everything auto-discovers
ollama pull d3:2b            # or: nimble, tev1, clef-flash, strands-decider …
python ask_text.py           # --models auto: discovers and picks, runs
python ask_image.py          # picks the vision-capable decision model + a control
python ask_text.py --list-models   # see what every reachable backend serves
```

- **Discovery order**: `--backend URL` (repeatable) → `$DQA_BACKEND_URL` →
  Ollama on `127.0.0.1:11434` → a llama-server on `:8080` → this repo's
  registry ports. First reachable server wins.
- **`--models auto`** (the default) picks the first decision model —
  vision-capable preferred — plus a generative model as the control, so a
  plain `python ask_text.py` does the useful thing with zero configuration.
- **`--models d3`** matches discovered ids exactly, by prefix, or as a glob
  (`d3` selects `d3:2b` and `d3:9b`). Canned registry names still work
  wherever the weights exist.
- **Model ids travel in the request.** Ollama is multi-model and routes by the
  `model` field; llama.cpp ignores it. One unified wire shape, verified 200 on
  both.
- **Nothing local is required**: discovery and answering work fine from a
  machine with no llama.cpp checkout — pass `--backend http://gpu-box:11434`
  (or `--server` for a canned-model attach).

One behavioral guard for discovery: image states batch all questions into one
request on backends known to support it (Ollama, lfm-family ids), and fall
back to one question per request otherwise — llama.cpp's pplx-decider path
hard-aborts on a multi-question image request, and a safe default beats a
crashed backend.

## The canned registry (optional fallback)

`fetch.sh` downloads a proven set into `~/models/decision-fileqa`; these names
always resolve, with or without a running backend:

| name (key) | weights | decision type | port | note |
|---|---|---|---|---|
| `d1-3B` | LiquidAI/d1-3B-GGUF `Q8_0` + mmproj `F16` (3.5 GB) | `lfm2-d1` | 9831 | Oct-2026 open release |
| `d1-2B` | LiquidAI/d1-2B-GGUF `Q8_0` + mmproj `F16` (2.2 GB) | `lfm3-d1` | 9835 | LFM3 generation, ~2-4x faster than 3B |
| `d1-omni-2B` | LiquidAI/d1-Omni-2B-GGUF `Q8_0` + mmproj `F16` (2.4 GB) | `lfm3-d1-omni` | 9836 | audio-capable sibling of d1-2B (text+images here; audio untested) |
| `d1-omni-600M` | LiquidAI/d1-omni-600M-GGUF `F16` (0.7 GB) | `lfm2-d1-omni` | 9832 | text answers strong, images uncalibrated |
| `t-decision-1.4b` | zaharinea/T-Decision-1-4B-SystemOne-GGUF `Q4_K_M` + mmproj `BF16` (4.5 GB) | `pplx-decider` | 9833 | T-Bank family (Qwen3.5 vision) |
| `gemma4-e4b` | ggml-org/gemma-4-E4B-it-GGUF `Q8_0` + mmproj `BF16` (8.5 GB) | — (generative control) | 9834 | same questions as strict JSON |

When a discovered model matches a canned entry on family, the results sidecar
keeps the canned provenance (`canned_match`) while pointing at the backend
that actually served it.

## The survey: this model class, late 2026

The class is "System One"-style decision models — non-generative, typed
answers, calibrated probabilities, one pass. TypeSafe's proprietary **Jev**
started it; a wave of open reproductions followed within weeks, and llama.cpp
and Ollama both serve most of them behind `/v1/systemone`:

| model | origin | date | base | arch |
|---|---|---|---|---|
| d1-3B | Liquid AI | 2026-10-07 | LFM2.5-VL-3B | `lfm2-d1` |
| d1-omni-600M | Liquid AI | 2026-10-07 | LFM2.5-Encoder-350M | `lfm2-d1-omni` |
| d1-2B / d1-Omni-2B | Liquid AI | 2026-10-27 | LFM3-VL / LFM3-Omni | `lfm3-d1(-omni)` |
| openjev, OpenJev-Flash-9B, OpenJev-1.1, OpenJev-2 | openjev (open Jev) | 2026-09→ | Qwen3.5→Qwen4 | `openjev` |
| decider-2b/4b/35b-a3b | Mapika | 2026-09→ | Qwen3.5 | — (own runtime) |
| T-Decision-1-4B | t-tech (T-Bank) | 2026-12 | Qwen3.5 vision | `pplx-decider` |
| nimble, tev1, d3, clef(-flash), strands-decider | Ollama library | 2026-09→ | various | via Ollama |
| d1:2b/3b, d1-omni:2b/600m | Ollama library (Liquid) | 2026-11→ | LFM3 | **MLX: Apple-silicon only** — the same weights run on NVIDIA boxes as llama.cpp GGUFs (`fetch.sh`/attach) |

Ollama pull names use **colons** (`ollama pull d1:2b`, `ollama pull d1-omni:2b`) —
the dash-style "d1-omni-2B" is the canned/fetch spelling and fails on
`ollama pull` with a path-style error. On Windows and Linux hosts, the
Ollama-runnable decision set is `nimble`, `tev1`, `d3`, `clef`/`clef-flash`
(the Liquid d1 entries demand MLX, i.e. Apple silicon), and the Liquid models
reach NVIDIA boxes as llama.cpp GGUFs through `fetch.sh` + attach.
| granite-switch | IBM | 2026 | Granite | `granite-switch` |
| hosted: d1.2 / d1.2-ultra / d1.3 / d1.3-ultra | Liquid AI | 2026-11→ | — | API |

Decision Index 0.2.1 (from the d1 card): Winnow-12B 50.02 · **d1-3B 48.57** ·
Decider 35B-A3B 47.11 · Decider 4B 40.70 · Decider 2B 28.97 · d1-omni-600M 15.95.
The LFM3-generation d1-2B leads all open models on Decision Index v0.3 (51.1).

What the class buys (Liquid's numbers + our runs): tens-of-milliseconds
decisions with **zero output tokens**, calibrated `P(option)` that a pipeline
can threshold without an eval, and a schema a pipeline can wire to directly.
What it doesn't buy: free text (these models cannot chat), knowledge at small
sizes, and unconditional calibration — quantization moves temperatures around,
and confidently wrong scores exist at every size. The scripts and web UIs here
exist to make those trade-offs measurable on your own files.

## Defining arbitrary questions

`--questions FILE` takes a JSON spec validated before any model loads. Two
shapes (live examples in `examples/`):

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
with the question's name in the message.

Writing questions for these models, three lessons from running them daily:
write **option descriptions, not slugs** ("Nine or more people", not "many" —
it is how the d1 models calibrate, and why the control once counted nine
people as a smaller bucket); **one binary `noul` per yes/no question**, whose
instructions name the evidence ("a banner with visible lettering", not "looks
like a venue"); and expect a good model's **score levels to print near-integers** —
sharpness is a feature, a fractional level usually means the model couldn't
place the state.

### Short per-question guidance and reference documents

All questions for a state are already **batched into one request** (`ask_text.py`
and the text pass of `ask_pdf.py` send the whole question set in one POST; image
passes batch too unless the backend needs the pplx-decider workaround). Keep
that batching, and give each question its own short context instead of adding a
long shared preamble:

- Optional `"guidance"` on a question appends a short rule to that question's
  `instructions` before validation (works in decision and control paths).
- `--references PATH ...` loads local `.md`/`.markdown`/`.txt` files or
  directories, chunks them, and retrieves the best-matching snippets **per
  question** with a small deterministic BM25 index. Only a capped excerpt is
  injected into that question's `instructions`; whole documents never enter the
  prompt, and `--reference-top-k` / `--reference-max-chars` (defaults 2 / 500)
  bound the added context. The results sidecar records which chunks were used
  under `references_used`.

Example — three compliance questions batched over one document, each with its
own guidance and retrieved snippet:

```sh
python ask_pdf.py --files document.pdf --mode text \
  --questions examples/compliance-hipaa-itar-cui.json \
  --references examples/references --tag compliance
python ask_text.py --files notes.txt \
  --questions examples/compliance-hipaa-itar-cui.json \
  --references examples/references --tag compliance
```

`examples/compliance-hipaa-itar-cui.json` shows the shape (`contains_hipaa`,
`contains_itar`, `contains_cui` with distinct `guidance`); `examples/references/`
holds short synthetic definitions used by the retrieval demo and tests.
The v2 web UI (`webui2.py`) exposes the same flow: select a questions JSON,
preview the validated questions/guidance in the page, attach reference
`.md`/`.txt` files, submit, and see every batched answer in one response.

## The web UIs

Two local web apps on the same machinery (`WEBUI.md` has the full tour):
`webui.py` (v1: in-page question builder, free-text chat with the control)
and `webui2.py` (v2: multipart `curl`-parity endpoint, one question per ask,
persisted settings, a relay to test any multipart endpoint). Both serve the
same models — v2's model dropdown lists **discovered backends first**, v1
tracks the canned registry — enforce one-model-resident, keep uploads entirely
local, and v2 additionally accepts `--server d1-2B@http://gpu-box:8080` to
attach the backend to a llama-server you manage elsewhere.

## Machine notes

- `DQA_BACKEND_URL` (comma list) reorders discovery; `DQA_LLAMA_SERVER` (or
  `--llama-server`) points at a llama-server binary when a canned model must
  start locally; `DQA_MODELS_DIR` is where `fetch.sh` puts them
  (default `~/models/decision-fileqa`).
- Registry ports are fixed per canned model: 9831, 9832, 9835 (decision),
  9833 (decision), 9834 (control). A live matching server on its port is
  reused; a mismatching one aborts with the reason.
- One model resident at a time. On unified-memory machines (GB10-class DGX
  Spark and friends) over-allocation does not fail as a clean OOM; the scripts
  check `MemAvailable` before every cold load.
- Ground truth exists only for the bundled samples (`dqa_common.EXPECTED`);
  the drawn shapes image is exact by construction because the drawing code and
  the expectations live in the same directory.

## Tests

```sh
python tests/test_suite.py --live --webui
```

- **Offline by default** (seconds, no backend): the regressions already paid for
  as cases — `/v1` suffix stripping, ollama-vs-llamacpp image payload shaping,
  question spec validation, reply parsing, answer normalization across both
  wires, NTFS-safe sidecar names, probe verdict mapping. Exits 1 on failure.
- **`--live`**: the same checks the UI and ask scripts perform, discovered from
  the reachable backends (Ollama first), skipping loudly with the reason:
  discovery, one-pass text decisions with distributions, image decisions on a
  vision model against drawn ground truth, the generative control parse.
- **`--webui`**: boots webui2.py on an ephemeral port and checks status
  discovery payload + settings round-trip.
- On Windows, the same file runs with `py .\tests\test_suite.py --live`.

## Licensing

Code: MIT (see `LICENSE`). Model **checkpoints** pulled by `ollama` or
`fetch.sh` are separate works with their own terms — check each model card.


