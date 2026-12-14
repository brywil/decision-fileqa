#!/usr/bin/env python3
"""Web UI for decision-fileqa: upload arbitrary content, ask arbitrary questions.

WHAT THIS IS. A single-file, stdlib-only local web app that rides the exact
machinery the three ask_* scripts use (dqa_common): the fixed registry ports,
the one-model-resident rule, /v1/systemone for decision models, and the
strict-JSON control path for gemma4-e4b. It adds nothing to the wire schema --
questions still validate through dqa_common.sanitize_question -- it only makes
the experiment interactive.

TWO ANSWERING MODES.

  typed      One or more typed questions (noul / choice / score) answered in a
             single forward pass by the selected decision model with calibrated
             probabilities. Selecting gemma4 with typed questions sends them
             through dqa_common.control_ask instead: the control answers the
             same schema as strict JSON that gets parsed back, without
             probabilities -- the experiment's control behavior, on demand.

  free text  An arbitrary prose question (or several) sent to gemma4-e4b via
             chat/completions, with the text state folded in exactly the way
             control_render folds it and images attached as chat parts.

CONTENT. Paste text, or upload .txt/.md/.csv/... (read as the state),
.png/.jpg/... (image state, downscaled to --image-max-side), or .pdf (either
`pdftotext -layout` text or first-N rasterized pages via `pdftoppm`, the same
two passes ask_pdf.py runs). All uploads land in webui/uploads/ and are
re-discovered after a restart by extension.

ONE MODEL RESIDENT. Unified memory, same rule as run_pass: asking a
different model stops the previous server first -- owned servers through
Server.stop(), servers a script left warm (--keep-server) through a listener
kill on their registry port. A matching live server is reused, not restarted.

WHAT IS WRITTEN. One JSONL row per request in results/webui.jsonl (mode, model,
content names, questions, answers, timings, usage). The experiment's own
results/ sidecars are never touched.

RUN:

    python webui.py            # then open :9855
    python webui.py --port 9856 --text-chars 12000
"""

import argparse, base64, hashlib, json, os, re, signal, socket, subprocess, sys, threading, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

from dqa_common import (DEFAULT_MODELS_DIR, MODELS, Server, control_ask, chat_question, require_pdf_tools,
                        encode_image, free_gb, image_system_one, import_pil,
                        normalize_systemone_answers, sanitize_question, system_one)

WEBUI_DIR = REPO / "webui"
UPLOADS_DIR = WEBUI_DIR / "uploads"
PAGES_DIR = WEBUI_DIR / "pages"
INDEX_PATH = WEBUI_DIR / "index.json"
JSONL_PATH = REPO / "results" / "webui.jsonl"

TEXT_EXTS = {".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".yaml", ".yml",
             ".log", ".xml", ".html", ".htm", ".srt", ".vtt", ".py", ".sh", ".toml"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
PDF_EXTS = {".pdf"}
MAX_BODY = 256 * 1024 * 1024  # uploads ride as base64 inside one JSON POST
TEXT_EXT_LIMIT = 0.6          # unknown extension -> accept if mostly printable

LOCK = threading.Lock()          # serializes model switching and asks
RESIDENT = {"model": None, "srv": None}  # srv is not None only when we own it

ITEMS = {}          # id -> {id, kind, name, path, size}
WORKDIR = None      # per-PDF page cache root


# --- content registry ---------------------------------------------------------
def kind_for(ext):
    if ext in TEXT_EXTS:
        return "text"
    if ext in IMAGE_EXTS:
        return "image"
    if ext in PDF_EXTS:
        return "pdf"
    return None


def guess_kind(name, raw):
    k = kind_for(Path(name).suffix.lower())
    if k:
        return k
    # unknown extension: accept as text when it decodes and is mostly printable
    try:
        t = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    printable = sum(c.isprintable() or c in "\t\n\r" for c in t[:4000]) / max(1, len(t[:4000]))
    return "text" if printable >= TEXT_EXT_LIMIT and t else None


def add_upload(name, raw_b64):
    raw = base64.b64decode(raw_b64)
    if not raw:
        raise ValueError("empty upload")
    kind = guess_kind(name, raw)
    if kind is None:
        raise ValueError(f"unsupported type for {name!r}: not a known image/pdf/text type and not decodable text")
    item_id = hashlib.sha256(name.encode() + raw).hexdigest()[:16]
    suffix = Path(name).suffix.lower() or ("." + kind)
    path = UPLOADS_DIR / f"{item_id[:8]}-{re.sub(r'[^A-Za-z0-9._-]+', '_', name)}"[-150:]
    if not path.exists() or path.stat().st_size != len(raw):
        path.write_bytes(raw)
    ITEMS[item_id] = {"id": item_id, "kind": kind, "name": name, "path": str(path),
                      "size": len(raw)}
    save_index()
    return ITEMS[item_id]


def load_index():
    ITEMS.clear()
    if not INDEX_PATH.exists():
        return
    try:
        for it in json.loads(INDEX_PATH.read_text()):
            if Path(it["path"]).exists():
                ITEMS[it["id"]] = it
    except Exception as e:
        print(f"[webui] index rebuild: ignoring {INDEX_PATH}: {e}")


def save_index():
    WEBUI_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_PATH.write_text(json.dumps(list(ITEMS.values()), indent=1))


# --- state assembly -----------------------------------------------------------
def pdf_text(pdf):
    require_pdf_tools()  # poppler binary gate; raises actionable per-OS hints
    try:
        txt = subprocess.run(["pdftotext", "-layout", str(pdf), "-"],
                             check=True, capture_output=True, text=True, timeout=60).stdout
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired) as e:
        raise RuntimeError(f"pdftotext failed for {pdf}: {e.__class__.__name__}")
    return txt.strip()


def pdf_pages(item, dpi, max_pages):
    require_pdf_tools()  # poppler binary gate; raises actionable per-OS hints
    """Rasterize (cached) like ask_pdf.pdf_pages: pdftoppm -> sorted jpg paths."""
    out_dir = PAGES_DIR / item["id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    cached = sorted(out_dir.glob("page-*.jpg"))
    if cached:
        return cached[:max_pages]
    prefix = out_dir / "page"
    try:
        subprocess.run(["pdftoppm", "-jpeg", "-r", str(dpi), "-f", "1", "-l", str(max_pages),
                        item["path"], str(prefix)], check=True, capture_output=True, timeout=120)
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired) as e:
        raise RuntimeError(f"pdftoppm failed for {item['name']}: {e.__class__.__name__}")
    return sorted(out_dir.glob("page-*.jpg"))[:max_pages]


def build_parts(content_ids, pasted_text, *, pdf_mode, dpi, max_pages, text_chars,
                image_max_side):
    """Content -> (state_text, urls, notes). Mirror of the ask_* scripts' pass
    constructors: text files and text-extracted PDFs join into ONE state (the
    wire format is one state per request), images and page-rendered PDFs become
    JPEG data URLs. The total state is capped at the experiment's 12k-char cap,
    proportionally, so no single file eats another's budget."""
    texts, notes = [], {"pages_rendered": 0, "truncated": False}
    urls = []
    Image = import_pil()
    for cid in content_ids:
        it = ITEMS.get(cid)
        if it is None:
            raise ValueError(f"unknown content id {cid}")
        if it["kind"] == "image":
            urls.append(encode_image(Image.open(it["path"]), image_max_side))
            continue
        if it["kind"] == "pdf":
            if pdf_mode == "pages":
                pages = pdf_pages(it, dpi, max_pages)
                if not pages:
                    raise RuntimeError(f"no pages rendered for {it['name']}")
                notes["pages_rendered"] += len(pages)
                for p in pages:
                    urls.append(encode_image(Image.open(p), image_max_side))
            else:
                texts.append((it["name"], pdf_text(it["path"])))
            continue
        # plain text item
        t = Path(it["path"]).read_text(errors="replace")
        texts.append((it["name"], t))
    if pasted_text and pasted_text.strip():
        texts.append(("pasted", pasted_text))

    if texts:
        budget = text_chars
        sep_reserve = sum(len(f"\n\n===== {n} =====\n") for n, _ in texts)
        budget = max(0, budget - sep_reserve)
        chunks = []
        total_chars = max(1, sum(len(t) for _, t in texts))
        scaled = [max(80, int(budget * len(t) / total_chars)) for _, t in texts]
        for (n, t), cap in zip(texts, scaled):
            if len(t) > cap:
                t = t[:cap]
                notes["truncated"] = True
            chunks.append(f"===== {n} =====\n{t}")
        state = "\n\n".join(chunks)
        if len(state) > text_chars:
            state = state[:text_chars]
            notes["truncated"] = True
        notes["state_chars"] = len(state)
    else:
        state = None
    notes["n_images"] = len(urls)
    return state, urls, notes


# --- question building ---------------------------------------------------------
def slug(name_text, i):
    s = re.sub(r"[^a-z0-9]+", "_", name_text.lower()).strip("_")[:28]
    return s or f"q{i + 1}"


def build_question_set(questions):
    """UI question rows -> validated dqa_common question set. Options come as
    'name - description' lines (or a bare 'name'); score levels are plain
    lines, LOWEST FIRST, 2..10, exactly the schema sanitize_question enforces."""
    qset = {}
    seen = set()
    for i, q in enumerate(questions):
        text = (q.get("text") or "").strip()
        if not text:
            raise ValueError(f"question {i + 1}: empty text")
        qtype = (q.get("type") or "noul").strip()
        name, n = slug(text, i), 2
        while name in seen:
            name = f"{slug(text, i)}_{n}"
            n += 1
        seen.add(name)
        spec = {"type": qtype, "instructions": text}
        if qtype == "choice":
            crit = {}
            for line in (q.get("options") or "").splitlines():
                line = line.strip()
                if not line:
                    continue
                m = re.split(r"\s+[-—:]\s+", line, maxsplit=1)
                key = re.sub(r"\s+", "_", m[0].strip())
                if not key:
                    continue
                crit[key] = m[1].strip() if len(m) > 1 else m[0].strip()
            spec["criteria"] = crit
        elif qtype == "score":
            spec["criteria"] = [ln.strip() for ln in (q.get("levels") or "").splitlines() if ln.strip()]
        else:
            spec["criteria"] = None
        try:
            qset[name] = sanitize_question(spec, name, f"webui question {i + 1}")
        except SystemExit as e:  # sanitize_question raises SystemExit with the message
            raise ValueError(str(e))
    if not qset:
        raise ValueError("no questions given")
    return qset


# --- freetext path -------------------------------------------------------------
def freetext_prompt(questions_text, state_text, n_images):
    """The control_render pattern for prose: state folded into <state> tags when
    there is one, attachments as chat parts, no schema demanded."""
    pre = ("Answer the questions below using ONLY the content supplied in this "
           "request (the attachments" + (", the text inside the <state> tags" if state_text else "")
           + "), and say when the content does not contain the answer.\n")
    if state_text:
        pre += "\n<state>\n" + state_text + "\n</state>\n"
    if n_images:
        pre += f"\n({n_images} image(s) attached)\n"
    return pre + "\nQuestions:\n" + questions_text.strip() + "\n"


# --- model lifecycle -----------------------------------------------------------
def _port_open(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.4)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _port_pid(port):
    """pid of the listener on :port, ours only (ss shows pids for own processes)."""
    try:
        out = subprocess.run(["ss", "-ltnp", f"sport = :{port}"], capture_output=True, text=True, timeout=10).stdout
        m = re.search(r"pid=(\d+)", out)
        return int(m.group(1)) if m else None
    except Exception:
        return None


def retire(resident):
    """Stop the resident model, owned or inherited (a warm --keep-server one),
    so the next model loads into a quiet machine. The one-at-a-time rule."""
    name, srv = resident
    if not name:
        return
    if srv is not None and getattr(srv, "owns", False):
        srv.stop()  # we started it: the class owns the shutdown protocol
    else:
        port = MODELS[name]["port"]
        pid = _port_pid(port)
        if pid:
            print(f"[webui] stopping {name} on :{port} (pid {pid})")
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            for _ in range(40):
                if _port_pid(port) is None:
                    break
                time.sleep(0.2)
            else:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        else:
            print(f"[webui] no listener found for {name} on :{port}; nothing to stop")
    print(f"[webui] retired {name}")


def adopt_live_server():
    """A previous webui session (or an ask_* script with --keep-server) may have
    left a matching server warm on its registry port. Registering it as resident
    keeps the one-model-at-a-time rule enforceable and makes the status chips
    tell the truth. Only the first matching server is adopted."""
    for name, spec in MODELS.items():
        port = spec["port"]
        if not _port_open(port):
            continue
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as r:
                d = json.loads(r.read().decode())
            model_id = (d.get("data") or [{}])[0].get("id") or ""
        except Exception as e:
            print(f"[webui] adopt skipped for {name} on :{port}: {e.__class__.__name__}: {e}")
            continue
        expect = spec["model"].removesuffix(".gguf")
        if model_id and expect not in model_id:
            print(f"[webui] :{port} serves {model_id!r}, not {name}; leaving it alone")
            continue
        srv = Server(name, MODELS_DIR)  # reuses the matching live server, starts none
        RESIDENT["model"], RESIDENT["srv"] = name, srv
        print(f"[webui] adopted warm {name} on :{port}")
        return


def ensure_server(model_name):
    """Reuse a live matching server, retire any other resident model, then start
    (or reuse) the requested one. Raises with an operator-readable message."""
    if RESIDENT["model"] == model_name and RESIDENT["srv"] and RESIDENT["srv"]._ready():
        return RESIDENT["srv"], RESIDENT["srv"].reused
    retire((RESIDENT["model"], RESIDENT["srv"]))
    RESIDENT["model"], RESIDENT["srv"] = None, None

    spec = MODELS[model_name]
    if not _port_open(spec["port"]):
        # nothing on the registry port: a fresh load is coming, so enforce the
        # memory floor the scripts only warn about (unified-memory wedges, not OOMs)
        mpath = Path(MODELS_DIR) / spec["model"]
        mmp = Path(MODELS_DIR) / spec["mmproj"]
        needed = (mpath.stat().st_size + mmp.stat().st_size) / 1024 ** 3
        have = free_gb()
        if have < needed + 12:
            raise RuntimeError(f"MemAvailable {have:.1f} GB is too tight for {model_name} "
                               f"(~{needed:.1f} GB + overhead). Stop other services first, then retry.")
    # Server.__init__ reuses a live matching server; a mismatching one aborts
    # with the registry-port reason, exactly like the ask_* scripts
    srv = Server(model_name, MODELS_DIR)
    RESIDENT["model"], RESIDENT["srv"] = model_name, srv
    print(f"[webui] ready {model_name} on :{srv.port} "
          f"({'reused' if srv.reused else f'loaded in {srv.started_us:.0f}s'})")
    return srv, srv.reused


def stop_all():
    retire((RESIDENT["model"], RESIDENT["srv"]))
    RESIDENT["model"], RESIDENT["srv"] = None, None


def with_server_retry(call, out):
    """One automatic retry on 5xx-class server errors. llama-server's KV slot
    manager has an edge where an mtmd image chunk fails outright
    ("failed to prepare attention ubatches" -> "failed to process mtmd chunk",
    no purge attempt) while the very same images decode fine once a stale slot
    is purged -- observed 2026-12-12 with one rendered PDF page alone failing
    where the same page succeeded inside a three-image state, and a plain retry
    landing after the purge. Same slot cache is what makes asks fast, so the
    retry costs a second; a persistent failure surfaces both errors."""
    try:
        return call(), False
    except RuntimeError as e:
        if "returned 5" not in str(e):  # 500/503/504-class server errors only
            raise
        print(f"[webui] server 5xx ({str(e)[:80]}); retrying once after purge delay")
        time.sleep(1.0)
        try:
            result = call()
        except RuntimeError as e2:
            raise RuntimeError(f"{e}; retry failed with: {e2}")
        out["retried_after_server_error"] = True
        return result, True


# --- the ask ---------------------------------------------------------------------
def ask(payload):
    model_name = payload.get("model")
    if model_name not in MODELS:
        raise ValueError(f"unknown model {model_name!r}; known: {', '.join(MODELS)}")
    spec = MODELS[model_name]
    mode = payload.get("mode", "typed")
    content_ids = payload.get("content") or []
    if not content_ids and not (payload.get("pasted_text") or "").strip():
        raise ValueError("no content given (upload files or paste text)")

    state, urls, notes = build_parts(content_ids, payload.get("pasted_text") or "",
                                     pdf_mode=payload.get("pdf_mode", "text"),
                                     dpi=150, max_pages=4,
                                     text_chars=payload.get("text_chars", 12000),
                                     image_max_side=payload.get("image_max_side", 1024))
    if state is None and not urls:
        raise ValueError("content resolved to an empty state")
    if urls and state is not None and spec.get("img_one_question_per_request"):
        raise ValueError(f"{model_name} + mixed text/image state is untested in this build "
                         "(multi-question over an image state trips a server assert); use "
                         "text-only or image-only content for this model.")
    # state is None exactly for image-only content; the decision paths below use
    # image_system_one there, which carries the empty-string-state quirk itself

    t0 = time.time()
    srv, reused = ensure_server(model_name)
    base = srv.base
    out = {"model": model_name, "kind": spec["kind"], "mode": mode, "reused": reused}

    if mode == "free":
        if spec["kind"] != "generative":
            raise ValueError("free text is only served by the generative control (gemma4-e4b)")
        questions_text = payload.get("freetext") or ""
        if not questions_text.strip():
            raise ValueError("empty free-text question")
        prompt = freetext_prompt(questions_text, state, len(urls))
        (content, reasoning, usage), retried = with_server_retry(
            lambda: chat_question(base, urls, prompt, timeout=payload.get("timeout", 300)), out)
        ms = (time.time() - t0) * 1000
        out.update(answers={"reply": {"content": content, "reasoning": reasoning}},
                   prompt=prompt, usage=usage)
    elif spec["kind"] == "decision":
        qset = build_question_set(payload.get("questions") or [])
        if urls and state:
            def call():
                # mixed text+image state: one request, exactly how the lfm2 cards
                # present text+images. pplx-decider is refused earlier (its build
                # trips a server assert on multi-question image states).
                env = system_one(base, state, urls, qset)
                return normalize_systemone_answers(env["answers"]), env.get("usage") or {}
        elif urls:
            def call():
                # image-only state: the empty-string-state quirk, and the per-request
                # split for models flagged img_one_question_per_request, as in ask_pdf
                return image_system_one(srv, urls, qset)
        else:
            def call():
                # text-only state, as in ask_text
                env = system_one(base, state, None, qset)
                return normalize_systemone_answers(env["answers"]), env.get("usage") or {}
        (answers, usage), retried = with_server_retry(call, out)
        ms = (time.time() - t0) * 1000
        out.update(answers=answers, questions=qset, usage=usage)
    else:  # generative control answering the typed schema, exactly control_ask's job
        qset = build_question_set(payload.get("questions") or [])
        (answers, usage, meta), retried = with_server_retry(
            lambda: control_ask(base, urls or [], qset, state=state), out)
        ms = (time.time() - t0) * 1000
        out.update(answers=answers, questions=qset, usage=usage, control=meta)
    out["ms"] = round(ms, 1)
    out["content_notes"] = notes
    return out


def log_row(payload, out, err=None):
    try:
        JSONL_PATH.parent.mkdir(parents=True, exist_ok=True)
        names = [ITEMS[c]["name"] for c in (payload.get("content") or []) if c in ITEMS]
        row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "mode": payload.get("mode"),
               "model": payload.get("model"), "files": names,
               "pasted": bool((payload.get("pasted_text") or "").strip()),
               "ms": out.get("ms"), "usage": out.get("usage") or {},
               "notes": out.get("content_notes")}
        if err:
            row["error"] = str(err)
            row["questions"] = payload.get("questions") or payload.get("freetext")
        else:
            row["questions"] = out.get("questions") or payload.get("freetext")
            row["answers"] = out.get("answers")
        with open(JSONL_PATH, "a") as f:
            f.write(json.dumps(row) + "\n")
    except Exception as e:
        print(f"[webui] jsonl row failed: {e.__class__.__name__}: {e}")


def status_snapshot():
    ports = {}
    for name, s in MODELS.items():
        url = f"http://127.0.0.1:{s['port']}"
        try:
            with urllib.request.urlopen(url + "/v1/models", timeout=2) as r:
                d = json.loads(r.read().decode())
                ports[name] = (d.get("data") or [{}])[0].get("id") or "listening"
        except Exception:
            ports[name] = None
    return {"resident": RESIDENT["model"], "mem_available_gb": round(free_gb(), 1),
            "ports": ports, "items": sorted(ITEMS.values(), key=lambda x: x["name"])}


# --- HTTP -----------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY:
            raise ValueError(f"body too large ({n} bytes)")
        return json.loads(self.rfile.read(n).decode())

    def log_message(self, fmt, *args):
        if "/api/status" in (args[0] if args else ""):
            return
        print(f"[http] {args[0]}")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            models_json = json.dumps(
                {n: {k: s[k] for k in ("kind", "params", "origin", "port", "decision_type")}
                 for n, s in MODELS.items()})
            body = HTML.replace("/*__MODELS__*/null", models_json).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/status":
            self._json(200, status_snapshot())
        elif self.path == "/favicon.ico":
            self._json(404, {"ok": False})
        else:
            self._json(404, {"ok": False, "error": f"no route {self.path}"})

    def do_POST(self):
        try:
            if self.path == "/api/upload":
                b = self._body()
                self._json(200, {"ok": True, "item": add_upload(b["name"], b["data_b64"])})
            elif self.path == "/api/remove":
                it = ITEMS.pop(self._body().get("id"), None)
                if it:
                    save_index()
                self._json(200, {"ok": it is not None})
            elif self.path == "/api/ask":
                payload = self._body()
                with LOCK:  # one resident model, one request at a time
                    try:
                        out = ask(payload)
                        log_row(payload, out)
                        self._json(200, {"ok": True, **out})
                    except (ValueError, RuntimeError) as e:
                        log_row(payload, {}, err=e)
                        self._json(400, {"ok": False, "error": str(e)})
                    except SystemExit as e:  # Server machinery exits with reasons
                        log_row(payload, {}, err=e)
                        self._json(503, {"ok": False, "error": str(e)})
            elif self.path == "/api/stop":
                with LOCK:
                    stop_all()
                self._json(200, {"ok": True, "status": status_snapshot()})
            else:
                self._json(404, {"ok": False, "error": f"no route {self.path}"})
        except json.JSONDecodeError:
            self._json(400, {"ok": False, "error": "bad JSON body"})
        except (ValueError, RuntimeError) as e:
            self._json(400, {"ok": False, "error": str(e)})
        except BrokenPipeError:
            pass
        except Exception as e:
            self._json(500, {"ok": False, "error": f"{e.__class__.__name__}: {e}"})


# --- the page -------------------------------------------------------------------
HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>decision-fileqa · webui</title>
<style>
:root{--bg:#0e1116;--panel:#161b22;--edge:#262d38;--tx:#d8dee6;--dim:#8a93a2;
      --acc:#4f9cf9;--ok:#3fb970;--warn:#d29922;--bad:#e5534b;--mono:'SF Mono',ui-monospace,Consolas,monospace}
*{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--tx);
  font:14px/1.45 -apple-system,'Segoe UI',Roboto,sans-serif}
header{display:flex;align-items:center;gap:12px;padding:10px 18px;border-bottom:1px solid var(--edge);
  position:sticky;top:0;background:var(--bg);z-index:5;flex-wrap:wrap}
header h1{font-size:15px;margin:0;font-weight:600}
header .spacer{flex:1}
.chip{font:11px/1 var(--mono);padding:5px 9px;border:1px solid var(--edge);border-radius:20px;color:var(--dim)}
.chip b{color:var(--tx)}
button{background:#21262d;color:var(--tx);border:1px solid var(--edge);border-radius:7px;
  padding:7px 13px;font:inherit;cursor:pointer}
button:hover{border-color:var(--acc);color:#fff}
button.primary{background:var(--acc);border-color:var(--acc);color:#fff;font-weight:600}
button.primary:disabled{opacity:.45;cursor:default}
button.ghost{background:transparent}
button.mini{padding:3px 8px;font-size:12px;border-radius:5px;color:var(--bad);background:transparent;
  border-color:transparent}
button.mini:hover{border-color:var(--bad)}
main{max-width:1280px;margin:0 auto;padding:16px;display:grid;gap:16px;
  grid-template-columns:minmax(320px,5fr) minmax(420px,7fr)}
@media(max-width:960px){main{grid-template-columns:1fr}}
section{background:var(--panel);border:1px solid var(--edge);border-radius:12px;padding:14px 16px}
h2{font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:var(--dim);margin:2px 0 10px}
textarea,input[type=text],select{width:100%;background:#0b0e13;color:var(--tx);border:1px solid var(--edge);
  border-radius:8px;padding:8px 10px;font:13px/1.5 var(--mono)}
textarea:focus,input:focus{outline:none;border-color:var(--acc)}
#drop{border:1.5px dashed var(--edge);border-radius:10px;padding:18px 10px;text-align:center;color:var(--dim);cursor:pointer}
#drop.over{border-color:var(--acc);color:var(--acc)}
#drop b{color:var(--tx)}
#items{display:flex;flex-direction:column;gap:6px;margin-top:10px}
.item{display:flex;align-items:center;gap:9px;background:#0b0e13;border:1px solid var(--edge);
  border-radius:8px;padding:6px 9px;font-size:13px}
.item .k{font:10px/1 var(--mono);padding:3px 6px;border-radius:4px;background:#1d2430;color:var(--dim)}
.item img{width:40px;height:40px;object-fit:cover;border-radius:5px}
.item .n{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.item .s{color:var(--dim);font:11px var(--mono)}
label.sel{display:flex;align-items:center;gap:6px;font:12px var(--mono);color:var(--dim);
  margin:10px 0 0;cursor:pointer}
.models{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.model{border:1px solid var(--edge);border-radius:10px;padding:9px 11px;cursor:pointer;background:#0b0e13}
.model.sel{border-color:var(--acc);box-shadow:0 0 0 1px var(--acc) inset}
.model.warm{border-color:#2c4a35}
.model .nm{font-weight:600}
.model .ds{font:11px/1.4 var(--mono);color:var(--dim);margin-top:3px}
.tabs{display:flex;gap:6px;margin:2px 0 12px}
.tab{flex:1;text-align:center;padding:7px;border:1px solid var(--edge);border-radius:8px;cursor:pointer;color:var(--dim);background:#0b0e13}
.tab.sel{color:var(--tx);border-color:var(--acc)}
.q{border:1px solid var(--edge);border-radius:10px;padding:10px;background:#0b0e13;margin-bottom:10px}
.q .row{display:flex;gap:8px;margin-bottom:8px}
.q .row input{flex:1}
.q select{width:118px}
.q textarea{min-height:54px}
.q .hint{font:11px var(--mono);color:var(--dim);margin-top:5px}
#results .ans{border:1px solid var(--edge);border-radius:10px;padding:11px 13px;margin-bottom:10px;background:#0b0e13}
.ans .qh{display:flex;gap:8px;align-items:baseline;margin-bottom:7px}
.ans .qn{font:11px var(--mono);color:var(--dim)}
.ans .abig{font-size:16px;font-weight:600}
.ans .abig.yes{color:var(--ok)} .ans .abig.no{color:var(--bad)}
.bars{display:flex;flex-direction:column;gap:4px;margin-top:6px}
.bar{display:grid;grid-template-columns:minmax(90px,180px) 1fr 44px;gap:8px;align-items:center;font:12px var(--mono)}
.bar .lbl{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:var(--dim)}
.bar .t{height:9px;border-radius:5px;background:#1d2430;overflow:hidden}
.bar .f{height:100%;background:var(--acc);border-radius:5px}
.bar.best .f{background:var(--ok)}
.bar .p{text-align:right;color:var(--tx)}
.meta{font:11px var(--mono);color:var(--dim);margin-top:8px;display:flex;gap:12px;flex-wrap:wrap}
.freeprose{white-space:pre-wrap;font-size:14px}
details.reasoning{margin-top:8px;font-size:12px;color:var(--dim)}
details.reasoning summary{cursor:pointer;font:mono 11px}
.badge{font:10px var(--mono);padding:2px 7px;border-radius:4px;background:#1d2430;color:var(--dim)}
.badge.bad{color:var(--bad)} .badge.warn{color:var(--warn)}
#busy{position:fixed;inset:0;background:rgba(10,12,16,.72);display:none;align-items:center;justify-content:center;z-index:9;backdrop-filter:blur(2px)}
#busy .box{background:var(--panel);border:1px solid var(--edge);padding:22px 30px;border-radius:12px;text-align:center;max-width:420px}
#busy .spin{width:26px;height:26px;border:3px solid var(--edge);border-top-color:var(--acc);border-radius:50%;
  margin:0 auto 12px;animation:r 1s linear infinite}
@keyframes r{to{transform:rotate(360deg)}}
#err{background:#2d1517;border:1px solid var(--bad);color:#f2a8a5;border-radius:10px;padding:10px 13px;margin-bottom:10px;display:none}
.freetext-wrap textarea{min-height:120px}
.tiny{font:11px var(--mono);color:var(--dim)}
</style></head><body>
<header>
  <h1>decision-fileqa · webui</h1>
  <span class="chip" id="st-resident">no model resident</span>
  <span class="chip">MemAvail <b id="st-mem">–</b></span>
  <span class="spacer"></span>
  <button class="ghost" id="stopbtn" title="Stop the resident llama-server to free unified memory">Free memory</button>
</header>
<main>
<section>
  <h2>1 · Content</h2>
  <div id="drop"><b>Drop files</b> or click to browse<br>
    <span class="tiny">text · pdf · images — or paste below</span></div>
  <input type="file" id="fileinp" multiple hidden>
  <div class="freetext-wrap" style="margin-top:10px">
    <textarea id="paste" placeholder="…or paste text and press Return" rows="3"></textarea>
  </div>
  <div id="items"></div>
  <label class="sel">PDF handling
    <select id="pdfmode" style="margin-left:6px">
      <option value="text">extract text (pdftotext -layout)</option>
      <option value="pages">render pages (first 4, 150 dpi)</option>
    </select>
  </label>
</section>

<section>
  <h2>2 · Model</h2>
  <div class="models" id="models"></div>

  <h2 style="margin-top:16px">3 · Questions</h2>
  <div class="tabs">
    <div class="tab sel" data-m="typed">Typed · probabilities</div>
    <div class="tab" data-m="free">Free text · prose</div>
  </div>

  <div id="typed-editor">
    <div id="qlist"></div>
    <div style="display:flex;gap:8px;flex-wrap:wrap">
      <button id="addq">+ question</button>
      <button class="ghost" id="tpl-yn">template: yes/no</button>
      <button class="ghost" id="tpl-choice">template: choice</button>
    </div>
  </div>
  <div id="free-editor" style="display:none" class="freetext-wrap">
    <textarea id="fq" placeholder="Ask anything about the content. One or more questions, as prose."></textarea>
    <div class="hint tiny" style="margin-top:6px">answered by the generative control (gemma4-e4b); select it above — the tab switches the model automatically</div>
  </div>

  <div style="margin-top:14px">
    <button class="primary" id="askbtn">Ask</button>
    <span class="tiny" id="asknote"></span>
  </div>
</section>
</main>

<div style="max-width:1280px;margin:-6px auto 30px;padding:0 16px">
  <section>
    <h2>4 · Answers</h2>
    <div id="err"></div>
    <div id="results"><span class="tiny">Nothing asked yet.</span></div>
  </section>
</div>

<div id="busy"><div class="box"><div class="spin"></div>
  <div id="busymsg">Working…</div>
  <div class="tiny" style="margin-top:8px">loading a cold model can take a minute; the first ask on this machine usually wins the page-cache lottery</div>
</div></div>

<script>
const MODELS = /*__MODELS__*/null;
const KINDS = {decision:"decision model", generative:"generative control"};
let items = [], model = null, mode = "typed", asking = false;

function $(id){return document.getElementById(id)}

/* --- status ------------------------------------------------------------ */
async function pollStatus(){
  try{
    const s = await (await fetch("/api/status")).json();
    $("st-mem").textContent = s.mem_available_gb + " GB";
    $("st-resident").textContent = s.resident ? ("resident: " + s.resident) : "no model resident";
    let warm = Object.entries(s.ports).filter(([k,v])=>v).map(([k,v])=>k);
    document.querySelectorAll(".model").forEach(el=>{
      const w = s.ports[el.dataset.m];
      el.classList.toggle("warm", !!w);
      const ds = el.querySelector(".ds");
      ds.textContent = el.dataset.ds + (w ? ("  ·  ● warm on :"+MODELS[el.dataset.m].port) : "");
    });
  }catch(e){}
}
setInterval(pollStatus, 3000); pollStatus();

function modelCard(n){
  const s = MODELS[n];
  const el = document.createElement("div");
  el.className = "model"; el.dataset.m = n;
  el.dataset.ds = s.params + " · " + s.origin;
  el.innerHTML = `<div class="nm">${n}</div><div class="ds"></div>`;
  el.onclick = ()=>setModel(n);
  return el;
}
for(const n of Object.keys(MODELS)) $("models").appendChild(modelCard(n));

function setModel(n){
  model = n;
  document.querySelectorAll(".model").forEach(e=>e.classList.toggle("sel", e.dataset.m===n));
  if(MODELS[n].kind!=="generative" && mode==="free") setMode("typed");
  note();
}
setModel(Object.keys(MODELS)[0]);

function setMode(m){
  mode = m;
  document.querySelectorAll(".tab").forEach(t=>t.classList.toggle("sel", t.dataset.m===m));
  $("typed-editor").style.display = m==="typed"?"":"none";
  $("free-editor").style.display = m==="free"?"":"none";
  if(m==="free" && MODELS[model].kind!=="generative") setModel("gemma4-e4b");
 }
document.querySelectorAll(".tab").forEach(t=>t.onclick=()=>setMode(t.dataset.m));

/* --- content ----------------------------------------------------------- */
$("drop").onclick = ()=>$("fileinp").click();
$("fileinp").onchange = e=>{for(const f of e.target.files) upload(f); e.target.value="";};
$("paste").addEventListener("keydown", e=>{
  if(e.key==="Enter" && !e.shiftKey){
    e.preventDefault();
    const t = $("paste").value.trim(); if(!t) return;
    $("paste").value="";
    uploadRaw(t, `pasted-${new Date().toISOString().slice(11,19).replaceAll(":","")}.txt`);
  }});
for(const ev of ["dragover","dragenter"]) $("drop").addEventListener(ev, e=>{e.preventDefault();$("drop").classList.add("over")});
for(const ev of ["dragleave","drop"]) $("drop").addEventListener(ev, e=>{e.preventDefault();$("drop").classList.remove("over")});
$("drop").addEventListener("drop", e=>{for(const f of e.dataTransfer.files) upload(f)});

async function upload(f){
  busy(`reading ${f.name}…`); 
  const buf = await f.arrayBuffer();
  let bin = ""; const bytes = new Uint8Array(buf), CH = 0x8000;
  for(let i=0;i<bytes.length;i+=CH) bin += String.fromCharCode.apply(null, bytes.subarray(i,i+CH));
  const b64 = btoa(bin);
  const r = await (await fetch("/api/upload",{method:"POST",
    headers:{"Content-Type":"application/json"},
    body:JSON.stringify({name:f.name,data_b64:b64})})).json();
  done();
  if(r.ok){ items.push(r.item); renderItems(); } else err(r.error);
}
function uploadRaw(text, name){
  const b64 = btoa(String.fromCharCode(...new TextEncoder().encode(text)));
  fetch("/api/upload",{method:"POST",headers:{"Content-Type":"application/json"},
    body:JSON.stringify({name,data_b64:b64})}).then(r=>r.json()).then(r=>{
      if(r.ok){items.push(r.item);renderItems()} else err(r.error)});
}
function renderItems(){
  const box = $("items"); box.innerHTML = "";
  if(!items.length){box.innerHTML = `<span class="tiny">no content yet</span>`; return}
  for(const it of items){
    const el = document.createElement("div"); el.className="item";
    const kb = (it.size>1048576? (it.size/1048576).toFixed(1)+" MB" : Math.max(1,Math.round(it.size/1024))+" KB");
    el.innerHTML = `<span class="k">${it.kind}</span><span class="n" title="${it.name}">${it.name}</span>
      <span class="s">${kb}</span><button class="mini">remove</button>`;
    el.querySelector("button").onclick = async()=>{
      await fetch("/api/remove",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({id:it.id})});
      items = items.filter(x=>x.id!==it.id); renderItems();
    };
    box.appendChild(el);
  }
}

/* --- question builder -------------------------------------------------- */
function qRow(q={text:"",type:"noul",options:"",levels:""}){
  const el = document.createElement("div"); el.className="q";
  el.innerHTML = `
    <div class="row">
      <input type="text" placeholder="Question: e.g. Is this document an invoice?" value="${q.text.replace(/"/g,"&quot;")}">
      <select>
        <option value="noul">yes / no</option>
        <option value="choice">choice</option>
        <option value="score">score 2–10</option>
      </select>
      <button class="mini">✕</button>
    </div>
    <textarea class="opts" style="display:none" placeholder="one option per line:&#10;people — One or more people&#10;scenery — Outdoor scene"></textarea>
    <textarea class="lvls" style="display:none" placeholder="level descriptions, LOWEST first:&#10;Not at all formal&#10;Mixed&#10;Strict formal correspondence"></textarea>
    <div class="hint"></div>`;
  const [inp, sel, del] = el.querySelectorAll(".row > *");
  const opts = el.querySelector(".opts"), lvls = el.querySelector(".lvls"), hint = el.querySelector(".hint");
  inp.value = q.text; opts.value = q.options; lvls.value = q.levels;
  sel.value = q.type;
  const show = ()=>{
    opts.style.display = sel.value==="choice"?"":"none";
    lvls.style.display = sel.value==="score"?"":"none";
    hint.textContent = {noul:"answered yes/no with P(yes)",
      choice:"one option per line; add ' — description' so the option has meaning",
      score:"2–10 level descriptions, LOWEST LEVEL FIRST"}[sel.value];
  };
  sel.onchange = show; show();
  del.onclick = ()=>el.remove();
  el._get = ()=>({text:inp.value, type:sel.value, options:opts.value, levels:lvls.value});
  return el;
}
$("addq").onclick = ()=>$("qlist").appendChild(qRow());
$("tpl-yn").onclick = ()=>$("qlist").appendChild(qRow({text:"Is this document an invoice or a bill?",type:"noul"}));
$("tpl-choice").onclick = ()=>$("qlist").appendChild(qRow({text:"What kind of document is this?",type:"choice",
  options:"invoice — A bill for goods or services\nletter — Personal or business correspondence\nreceipt — Acknowledgment of payment\nother — Something else"}));
$("qlist").appendChild(qRow({text:"Does this content mention a deadline or due date?",type:"noul"}));

function collectQuestions(){
  return [...$("qlist").children].filter(el=>el._get).map(el=>el._get());
}

/* --- ask --------------------------------------------------------------- */
function note(){
  const names = items.map(i=>i.kind);
  let t = [];
  if(!items.length && !$("paste").value.trim()) t.push("add content first");
  if(MODELS[model].kind==="decision") t.push("decision models answer typed questions with probabilities");
  $("asknote").textContent = t.join(" · ");
}
$("paste").addEventListener("input", note);
items && renderItems();

$("askbtn").onclick = async ()=>{
  err("");
  const content = items.map(i=>i.id);
  const pasted = $("paste").value.trim();
  if(!content.length && !pasted){err("no content: upload a file or paste text"); return}
  const payload = {model, mode, content, pasted_text:pasted,
                   pdf_mode:$("pdfmode").value};
  if(mode==="typed"){
    const qs = collectQuestions();
    if(!qs.length){err("no questions"); return}
    payload.questions = qs;
  } else {
    payload.freetext = $("fq").value;
    if(!payload.freetext.trim()){err("type a question first"); return}
  }
  asking = true; $("askbtn").disabled = true;
  const ctrl = new AbortController();
  const timer = setTimeout(()=>ctrl.abort(), 15*60*1000);
  busy(mode==="free" ? "Answering…" : ("Loading "+model+" / asking…"));
  const t0 = performance.now();
  try{
    const r = await fetch("/api/ask",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify(payload),signal:ctrl.signal});
    const d = await r.json();
    if(!d.ok) err(d.error||("ask failed ("+r.status+")"));
    else render(payload,d,(performance.now()-t0)/1000);
  }catch(e){
    err(e.name==="AbortError" ? "timed out (15 min)" : String(e));
  }finally{
    clearTimeout(timer); done(); pollStatus();
  }
};
$("stopbtn").onclick = async ()=>{ busy("Stopping resident model…");
  const r = await fetch("/api/stop",{method:"POST"}).then(r=>r.json()).catch(e=>({ok:false,error:String(e)}));
  done(); if(!r.ok) err(r.error); pollStatus(); };

/* --- results ----------------------------------------------------------- */
function bar(label,p,best){
  const w = Math.max(1,Math.round((p??0)*100));
  return `<div class="bar${best?" best":""}"><span class="lbl">${esc(label)}</span>
    <div class="t"><div class="f" style="width:${w}%"></div></div>
    <span class="p">${(p??0).toFixed(2)}</span></div>`;
}
function esc(s){return String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]))}
function fmtBool(a){ if(a===true) return ["yes","yes"]; if(a===false) return ["no","no"]; return [a===null?"–":String(a),""]; }

function render(payload,d,wall){
  const box = $("results"); box.innerHTML = "";
  const head = document.createElement("div");
  head.className="meta"; head.innerHTML =
    `<span class="badge">${esc(d.model)}</span><span class="badge">${esc(d.mode)}</span>`+
    `<span class="badge">${d.ms} ms (ask)</span><span class="badge">wall ${wall.toFixed(1)} s</span>`+
    `<span class="badge">${d.reused ? "warm server reused" : "cold start"}</span>`+
    (d.retried_after_server_error ? '<span class="badge warn">recovered after server retry</span>' : "");
  box.appendChild(head);
  const notes = d.content_notes||{};
  let nn = [];
  if(notes.state_chars) nn.push(`state ${notes.state_chars} chars`);
  if(notes.n_images) nn.push(notes.n_images+" image(s)");
  if(notes.pages_rendered) nn.push(notes.pages_rendered+" PDF page(s) rendered");
  if(notes.truncated) nn.push('<span class="badge warn">state truncated to cap</span>');
  if(nn.length){const m=document.createElement("div");m.className="meta";m.innerHTML=nn.join(" ");box.appendChild(m)}

  if(payload.mode==="free"){
    const a = d.answers.reply;
    const el = document.createElement("div"); el.className="ans";
    el.innerHTML = `<div class="freeprose">${esc(a.content)}</div>`+
      (a.reasoning && a.reasoning.trim() ? `<details class="reasoning"><summary>reasoning</summary><div style="white-space:pre-wrap">${esc(a.reasoning)}</div></details>`:"");
    box.appendChild(el);
  } else {
    for(const [qname,a] of Object.entries(d.answers||{})){
      const el = document.createElement("div"); el.className="ans";
      let inner = `<div class="qh"><span class="qn">${esc(qname)}</span>`;
      if(a.type==="noul"){
        const [txt,cls] = fmtBool(a.answer);
        inner += `<span class="abig ${cls}">${txt}</span><span class="qn">${a.prob_true!=null?("P(yes)="+a.prob_true.toFixed(3)):""}</span></div>`;
        inner += `<div class="bars">${bar("yes", a.prob_true, a.answer===true)}${bar("no", a.prob_true==null?null:1-a.prob_true, a.answer===false)}</div>`;
      } else if(a.type==="choice"){
        inner += `<span class="abig">${esc(a.answer??"–")}</span><span class="qn">${a.confidence!=null?("conf="+a.confidence.toFixed(2)):""}</span></div>`;
        const probs = Object.entries(a.probabilities||{}).sort((x,y)=>y[1]-x[1]);
        inner += `<div class="bars">` + probs.map(([o,p])=>bar(o,p,String(o)===String(a.answer))).join("") + `</div>`;
      } else if(a.type==="score"){
        const lv = a.legend?.[a.answer] ?? "";
        inner += `<span class="abig">${a.answer??"–"}</span><span class="qn">${esc(typeof lv==="string"?lv:JSON.stringify(lv))}</span></div>`;
        const probs = Object.entries(a.probabilities||{}).sort((x,y)=>y[1]-x[1]);
        inner += `<div class="bars">` + probs.map(([o,p])=>bar(o,p,false)).join("") + `</div>`;
      }
      if(a.parse) inner += `<div class="meta"><span class="badge ${a.parse==="missing"?"bad":""}">control parse: ${esc(a.parse)}</span></div>`;
      if(a.raw && typeof a.raw==="object" && Object.keys(a.raw).length) inner += `<details class="reasoning"><summary>raw envelope fields</summary><code style="font-size:11px;white-space:pre-wrap">${esc(JSON.stringify(a.raw,null,1))}</code></details>`;
      el.innerHTML = inner;
      box.appendChild(el);
    }
  }
  const tail = document.createElement("div"); tail.className="meta";
  let u = d.usage||{};
  tail.innerHTML = `<span>in ${u.input_tokens??"?"} · out ${u.output_tokens??"?"} tok</span>`+
    (d.control? `<span>reply from: ${esc(d.control.control_reply_source)}</span>`:"");
  box.appendChild(tail);
}

/* --- chrome ------------------------------------------------------------ */
function busy(msg){$("busymsg").textContent=msg;$("busy").style.display="flex"}
function done(){$("busy").style.display="none";$("askbtn").disabled=false;asking=false}
function err(m){const e=$("err");if(!m){e.style.display="none";e.textContent="";return}e.style.display="block";e.textContent=m}
</script>
</body></html>
"""

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0].strip())
    ap.add_argument("--port", type=int, default=9855)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--models-dir", default=DEFAULT_MODELS_DIR)
    ap.add_argument("--llama-server", default=None, help="override dqa_common's llama-server path")
    args = ap.parse_args()

    global MODELS_DIR
    MODELS_DIR = args.models_dir
    if args.llama_server:
        from dqa_common import get_llama_server
        get_llama_server(args.llama_server)

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    PAGES_DIR.mkdir(parents=True, exist_ok=True)
    load_index()
    adopt_live_server()

    try:  # honest logs under backgrounding/nohup, not just when run on a tty
        sys.stdout.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):
        pass

    import atexit
    atexit.register(stop_all)
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True  # a hung client thread must not block Ctrl-C
    print(f"[webui] serving on http://{args.host}:{args.port}  (Ctrl-C stops it and any "
          "llama-server this session started)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


MODELS_DIR = DEFAULT_MODELS_DIR

if __name__ == "__main__":
    main()
