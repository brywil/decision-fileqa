# decision-fileqa · web UI versions

Two generations of the same idea — *upload arbitrary content, ask arbitrary
questions* — built on the same experiment machinery (`dqa_common`: fixed
registry ports 9831–9835, one model resident, `/v1/systemone` for the decision
models, `control_ask` for the gemma4 control). They answer identically; they
differ in how content and questions get in and what the app is *for*.

| | **v1** (`webui.py`) | **v2** (`webui2.py`) |
|---|---|---|
| status | keeper of the question-builder + free-text flow | current |
| port | 9855 | 9856 |
| content upload | JSON POST `{name, data_b64}` → server-side staging (`webui/uploads/`), browser sends by id | **multipart/form-data** — files ride the submit POST itself (`curl -F file=@doc.pdf`), no staging step. Types: text, PDF (pdftotext/pdftoppm), **.docx** (stdlib OOXML extraction), images |
| questions | in-page question builder: many questions per ask, plus a free-text (prose) mode on gemma4 | one question configured per *settings* (text + type + options/levels + optional short guidance), or select a question-set JSON in the page to preview and batch questions (each with its own guidance); `questions_json` also works per request. Reference `.md`/`.txt` files can be attached for per-question snippet retrieval |
| API endpoint | fixed: always this app | **configurable** in ⚙ Settings; drag-files-and-Submit becomes a test harness for any multipart endpoint (server-side relay, CORS never involved) |
| backend | llama-server on registry ports, started by the app | same by default, plus **attach**: a ⚙ setting pointing /api/process at an already-running llama-server (`http://gpu-box:8080`) — nothing is started/stopped locally, no llama.cpp checkout needed, and the server's own metadata is validated against the chosen model before the first question |
| persistence | `webui/` (uploads/, pages/, index.json) | `webui2/` (uploads/, pages/, settings.json) |
| results | `results/webui.jsonl` | `results/webui2.jsonl` |
| one-model rule | per-process | per-process **and** cross-process (retires other registry-port listeners before a fresh load) |

Both write nothing into the experiment's own `results/` sidecars, and both
enforce a unified-memory floor (weights + 12 GB) before a fresh load.

## Running

```sh
# v1 — archived, for reference / the question-builder + free-text flow
python webui.py  --host 0.0.0.0     # :9855

# v2 — current; 0.0.0.0 answers on every interface (LAN, Tailscale, loopback),
# so remote users hit it via the box's LAN name/address or an
# ssh -L 9856:127.0.0.1:9856 tunnel; local-dispatch detection is address-aware,
# so any of those URLs count as the "self" endpoint.
python webui2.py --host 0.0.0.0     # :9856

# v2 — attach to an already-running llama-server from the command line
# (persisted to settings.json; MODEL@ pins the model, bare URL keeps the
# configured one; --server "" clears a saved attach; nothing is started locally)
python webui2.py --host 0.0.0.0 --server d1-2B@http://gpu-box:8080
```

Only v2's settings govern its behavior; v1 has no settings and always
processes locally.

### v2 attach mode (backend you don't manage here)

In ⚙ Settings, `backend llama-server` takes a URL (or leave empty for the
default local management). While set: `/api/process` runs against that server
through dqa_common's attach path — the resident-model retirement, memory floor
and weights checks are skipped (the backend belongs to whoever runs it), and a
server whose modalities or model id disagree with the selected model is
rejected loudly. Switching the attach URL or clearing it is a settings save;
no restart. v1 has no attach mode; its machinery (and every other path in v2)
is unchanged.

## v2 contract: multipart is the wire format

```sh
# process locally (always local, regardless of settings)
curl -F file=@invoice.pdf \
     -F 'question=Is this an invoice or a bill?' \
     -F model=d1-3B \
     http://<this-app-host>:9856/api/process

# repeatable file parts, pasted text, PDF handling, full question override
curl -F file=@a.pdf -F file=@b.png -F 'text=pasted content …' \
     -F pdf_mode=pages \
     -F 'questions_json={"q1": {"type": "noul", "instructions": "Any amounts?"}}' \
     http://<this-app-host>:9856/api/process

# batched questions with differing short guidance + reference documents
curl -F file=@document.pdf \
     -F 'questions_json={"contains_hipaa":{"type":"noul","instructions":"HIPAA?","guidance":"count PHI"},"contains_itar":{"type":"noul","instructions":"ITAR?","guidance":"count USML data"}}' \
     -F reference=@hipaa.md -F reference=@itar.md \
     http://<this-app-host>:9856/api/process

# the browser flow and this one hit the same endpoint:
#   settings.endpoint defaults to this app's /api/process → local dispatch
#   point settings.endpoint elsewhere  → /api/submit relays the multipart body
#                                        and wraps the reply
```

Response shapes:

- local (`/api/process`, submit-to-self): `{ok, model, kind, answers: {name:
  {type, answer, prob_true | probabilities | …}}, ms, usage, content_notes}` —
  the same shape v1's `/api/ask` returned, so probability bars render either way.
- relay: `{ok, via: "relay", endpoint, http_status, body, parsed}` — `parsed`
  is the remote JSON when it parses, and if a relayed reply happens to carry an
  `answers` object shaped like ours, the page renders it as answer cards too.

## Why v2 exists

The v1 UI optimized for exploring question sets interactively. The request on
2026-12-12 was a different tool: a *settings-driven endpoint client* — configure
a target URL, model and question once; then push arbitrary content at it, both
from browsers (drag & drop → Submit) and from curl/CI (multipart POST), and be
able to repoint the target without touching code. v2 keeps the answering
machinery byte-for-byte from the experiment; only the interaction layer changed.

## Notes for running both

They can run side by side (9855 + 9856) — the registry-port discipline keeps
one llama-server resident across both processes: each adopts any live matching
server on boot, and v2 retires other models' listeners before starting its own.
A stale llama-server orphaned by a killed UI process (SIGTERM skips atexit) is
reclaimed by the next model switch through the same listener-kill path; the
Free-memory button is the manual version of the same thing.
