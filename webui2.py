#!/usr/bin/env python3
"""Web UI v2 for decision-fileqa: settings-driven endpoint testing over multipart.

THIS IS THE V2 VARIANT. `webui.py` (v1: question builder, free-text chat, JSON
uploads) is kept untouched for reference; this file is the endpoint-centric
rewrite requested on 2026-12-12:

  SETTINGS (⚙, persisted to webui2/settings.json)
      endpoint   the URL the Submit button POSTs arbitrary content to, as
                 multipart/form-data. Defaults to this app's own
                 /api/process; point it anywhere else and drag+submit becomes
                 a live test harness for that endpoint (the relay is
                 server-side, so browser CORS never gets involved).
      attach     optional URL of an ALREADY-RUNNING llama-server, for
                 environments where llama-server can't be started or managed
                 locally (remote GPU box, restricted containers). When set,
                 /api/process posts to it through dqa_common's attach mode:
                 nothing is started, stopped or loaded here, no llama.cpp
                 checkout is needed, wrong-kind/wrong-weights servers are
                 rejected loudly before the first question, and the registry
                 listeners are left alone. Empty (default) = manage locally.
      model      which registry model answers locally (d1-3B by default)
      question   text + type (noul / choice / score) + options or levels
                 + optional short guidance for that question, validated with
                 dqa_common.sanitize_question before saving
      reference_top_k / reference_max_chars
                 cap how much retrieved reference text is injected per question

  MULTIPART IS THE WIRE FORMAT (not JSON-in-base64 like v1):
      curl -F file=@invoice.pdf -F 'question=Is this an invoice?' \
           -F model=d1-3B http://<this-app-host>:9856/api/process
      # repeat -F file=@ for more files; -F text=... for pasted content;
      # -F questions_json='{"q1": {...}}' overrides the single-question path
      # (batched; each question may carry its own "guidance");
      # repeat -F reference=@rules.md for per-question retrieved snippets

      POST /api/process  always processes locally through the SAME machinery
                         as the ask_* scripts and v1 (registry ports, one model
                         resident, /v1/systemone, control_ask for gemma).
      POST /api/submit   sends to the configured endpoint: to itself it
                         dispatches locally with one hop less; to any other URL
                         it relays the raw multipart body and wraps the reply.

  CONTENT. Files arrive as multipart file parts (repeatable), pasted text as
  the `text` field; PDFs go through pdftotext -layout or pdftoppm pages (same
  two passes as ask_pdf.py), .docx through stdlib OOXML extraction
  (docx_text: paragraphs and tables in document order), images through the
  shared encoder, everything capped as in v1. Uploads are de-duplicated by content hash under webui2/uploads/.

  ONE MODEL RESIDENT, NOW ACROSS PROCESSES. v1 enforced it per-process; v2
  additionally retires any OTHER registry-port listener before a fresh load, so
  v1 and v2 running side by side cannot double-load unified memory.

  WHAT IS WRITTEN. One JSONL row per request in results/webui2.jsonl. The
  v1/app sidecars are untouched.

RUN:

    python webui2.py                       # :9856
    python webui2.py --host 0.0.0.0        # LAN + loopback
"""

import argparse, shutil, base64, hashlib, re, json, os, re, signal, socket, subprocess, sys, threading, time, urllib.parse, urllib.request, xml.etree.ElementTree as ET, zipfile
from email import policy as email_policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

from dqa_common import (DEFAULT_MODELS_DIR, pdf_stack, MODELS, DiscoveredModel, Server, control_ask, chat_question, require_pdf_tools,
                        pdf_pages as dqa_pdf_pages, pdf_text as dqa_pdf_text,
                        discover_all, discover_backend, encode_image, free_gb, image_system_one, import_pil, backend_image_urls, 
                        normalize_server_url, pdf_tools_missing, pillow_available, probe_backends, remote_spec, system_one,
                        normalize_systemone_answers, sanitize_question,
                        ReferenceIndex, apply_references)
from webui import build_question_set  # shared question validator

APP_DIR = REPO / "webui2"
UPLOADS_DIR = APP_DIR / "uploads"
PAGES_DIR = APP_DIR / "pages"
SETTINGS_PATH = APP_DIR / "settings.json"
JSONL_PATH = REPO / "results" / "webui2.jsonl"

TEXT_EXTS = {".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".yaml", ".yml",
             ".log", ".xml", ".html", ".htm", ".srt", ".vtt", ".py", ".sh", ".toml"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
DOCX_EXTS = {".docx"}
MAX_BODY = 256 * 1024 * 1024
TEXT_EXT_LIMIT = 0.6

DEFAULT_SETTINGS = {
    "endpoint": None,  # filled with our own /api/process once the host is known
    "model": "d1-3B",
    # attach: URL of an EXTERNALLY managed llama-server for /api/process, e.g.
    # "http://gpu-box:8080". When set, nothing is started, stopped or loaded
    # here and no llama.cpp checkout is needed (dqa_common Server attach mode
    # validates the server's own metadata against the chosen model). None keeps
    # the registry-port machinery: llama-server started and managed by this app.
    "attach": None,
    # backends: extra discovery URLs (comma or newline separated). Empty =
    # defaults only ($DQA_BACKEND_URL, Ollama :11434, llama-server :8080,
    # registry ports). Fill this in when Ollama runs on another box: e.g.
    # "http://192.168.1.20:11434".
    "backends": None,
    "pdf_mode": "text",
    "question": {"text": "Is this document an invoice or a bill?", "type": "noul",
                 "options": "", "levels": "", "guidance": ""},
    "reference_top_k": 2,
    "reference_max_chars": 500,
}

LOCK = threading.Lock()
RESIDENT = {"model": None, "srv": None, "attach": None}
ARGS = None        # set in main(); status/relay helpers read the bind config
BIND_HOST = None
SETTINGS = dict(DEFAULT_SETTINGS)
SELF_ENDPOINT = ""


def docx_text(path):
    """stdlib .docx extraction: `word/document.xml` paragraphs and tables in
    document order (zipfile + ElementTree, no external binaries -- same spirit
    as pdftotext/pdftoppm usage but dependency-free). Style fidelity is beyond
    what a 12k-char decision state can carry; tab and br become whitespace and
    table cells join as `cell | cell` rows."""
    W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

    def para_text(p):
        parts = []
        for node in p.iter():
            if node.tag == W + "t" and (node.text or ""):
                parts.append(node.text)
            elif node.tag == W + "tab":
                parts.append("\t")
            elif node.tag == W + "br":
                parts.append("\n")
        return "".join(parts)

    try:
        with zipfile.ZipFile(path) as z:
            xml_bytes = z.read("word/document.xml")
    except (zipfile.BadZipFile, KeyError, OSError) as e:
        raise RuntimeError(f"docx extraction failed for {path}: {e.__class__.__name__}: {e}")
    try:
        body = ET.fromstring(xml_bytes).find(W + "body")
    except ET.ParseError as e:
        raise RuntimeError(f"docx extraction failed for {path}: malformed document.xml: {e}")
    if body is None:
        return ""
    out = []
    for child in body:
        if child.tag == W + "p":
            out.append(para_text(child))
        elif child.tag == W + "tbl":
            for tr in child.iter(W + "tr"):
                cells = []
                for tc in tr.findall(W + "tc"):
                    cells.append(" ".join(t for t in (para_text(p) for p in tc.iter(W + "p")) if t))
                if cells:
                    out.append(" | ".join(cells))
    return "\n".join(out).strip()


def kind_for(name, raw):
    ext = Path(name).suffix.lower()
    if ext in IMAGE_EXTS:
        return "image"
    if ext == ".pdf":
        return "pdf"
    if ext in DOCX_EXTS:
        return "docx"
    if ext in TEXT_EXTS:
        return "text"
    try:
        t = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    printable = sum(c.isprintable() or c in "\t\n\r" for c in t[:4000]) / max(1, len(t[:4000]))
    return "text" if printable >= TEXT_EXT_LIMIT and t else None


def stage_upload(name, raw):
    """Persist one uploaded part de-duplicated by content; returns (kind, path, id)."""
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    kind = kind_for(name, raw)
    if kind is None:
        raise ValueError(f"unsupported upload type for {name!r}")
    hid = hashlib.sha256(name.encode() + raw).hexdigest()[:16]
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name) or "upload"
    path = UPLOADS_DIR / f"{hid[:8]}-{safe}"[-150:]
    if not path.exists() or path.stat().st_size != len(raw):
        path.write_bytes(raw)
    return kind, path, hid


# --- content -> state (same passes as the ask_* scripts, v1's build_parts) -----
def pdf_text(pdf):
    """Delegates to dqa_common pdf_text (poppler first, PDFium fallback)."""
    return dqa_pdf_text(pdf, max_chars=12000).strip()


def pdf_pages(path, hid, dpi, max_pages):
    """Rasterize (cached) through dqa_common pdf_pages (poppler or PDFium)."""
    out_dir = PAGES_DIR / hid[:16]
    out_dir.mkdir(parents=True, exist_ok=True)
    cached = sorted(out_dir.glob("page-*.jpg"))
    if cached:
        return cached[:max_pages]
    pages = dqa_pdf_pages(path, dpi=dpi, max_pages=max_pages, workdir=out_dir)
    out = []
    for i, src in enumerate(pages, 1):
        target = out_dir / f"page-{i}.jpg"
        shutil.copyfile(src, target)
        out.append(target)
    return out[:max_pages]


def build_state_parts(uploads, pasted, *, pdf_mode, dpi, max_pages, text_chars,
                      image_max_side):
    """uploads: list of (name, kind, path, hid). Same proportional 12k cap as v1."""
    Image = import_pil()
    texts, urls = [], []
    notes = {"pages_rendered": 0, "truncated": False}
    for name, kind, path, hid in uploads:
        if kind == "image":
            urls.append(encode_image(Image.open(path), image_max_side))
        elif kind == "pdf" and pdf_mode == "pages":
            pages = pdf_pages(path, hid, dpi, max_pages)
            for p in pages:
                urls.append(encode_image(Image.open(p), image_max_side))
            notes["pages_rendered"] += len(pages)
        elif kind == "pdf":
            texts.append((name, pdf_text(path)))
        elif kind == "docx":
            texts.append((name, docx_text(path)))
        else:
            texts.append((name, Path(path).read_text(errors="replace")))
    if pasted and pasted.strip():
        texts.append(("pasted", pasted))

    state = None
    if texts:
        budget = max(0, text_chars - sum(len(f"\n\n===== {n} =====\n") for n, _ in texts))
        total = max(1, sum(len(t) for _, t in texts))
        chunks = []
        for n, t in texts:
            cap = max(80, int(budget * len(t) / total))
            if len(t) > cap:
                t, notes["truncated"] = t[:cap], True
            chunks.append(f"===== {n} =====\n{t}")
        state = "\n\n".join(chunks)
        if len(state) > text_chars:
            state, notes["truncated"] = state[:text_chars], True
        notes["state_chars"] = len(state)
    notes["n_images"] = len(urls)
    return state, urls, notes


# --- multipart -----------------------------------------------------------------
def parse_multipart(ctype, body):
    """stdlib multipart/form-data parser (cgi is gone in 3.12). Returns
    (fields: {name: str}, files: [(fieldname, filename, raw bytes)])."""
    msg = BytesParser(policy=email_policy.default).parsebytes(
        b"Content-Type: " + ctype.encode() + b"\r\nMIME-Version: 1.0\r\n\r\n" + body)
    fields, files = {}, []
    if not msg.is_multipart():
        return fields, files
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        payload = part.get_payload(decode=True) or b""
        fname = part.get_filename()
        if fname:
            files.append((name or "file", Path(fname).name, payload))
        elif name:
            fields[name] = payload.decode("utf-8", "replace")
    return fields, files


# --- model lifecycle (v1's rules + cross-process enforcement) --------------------
def _port_open(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.4)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _port_pid(port):
    try:
        out = subprocess.run(["ss", "-ltnp", f"sport = :{port}"], capture_output=True,
                             text=True, timeout=10).stdout
        m = re.search(r"pid=(\d+)", out)
        return int(m.group(1)) if m else None
    except Exception:
        return None


def _kill_listener(name):
    port = MODELS[name]["port"]
    pid = _port_pid(port)
    if not pid:
        return print(f"[webui2] no listener for {name} on :{port}")
    print(f"[webui2] stopping {name} on :{port} (pid {pid})")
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


def retire(resident):
    name, srv = resident
    if not name:
        return
    if getattr(srv, "attached", False):
        # an attached backend is a foreign process: this app never stops it and
        # must not touch its model's registry port either, which may hold an
        # unrelated local listener from a different experiment
        return
    if srv is not None and getattr(srv, "owns", False):
        srv.stop()
    else:
        _kill_listener(name)
    print(f"[webui2] retired {name}")


def retire_all_others(model_name):
    """v2 addition: registry ports belonging to OTHER models must be quiet before
    a fresh load, even when another process (v1, a previous v2 session) started
    them. Without this, two UIs could double-load unified memory."""
    for name in MODELS:
        if name != model_name and _port_open(MODELS[name]["port"]):
            _kill_listener(name)


def adopt_live_server():
    if SETTINGS.get("attach"):
        # nothing on the registry ports is our backend while an external server
        # is attached; adopting local listeners would only set up an exit path
        # that kills processes this app never owned
        return
    for name in MODELS:
        port = MODELS[name]["port"]
        if not _port_open(port):
            continue
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as r:
                d = json.loads(r.read().decode())
            model_id = (d.get("data") or [{}])[0].get("id") or ""
        except Exception:
            continue
        expect = MODELS[name]["model"].removesuffix(".gguf")
        if model_id and expect not in model_id:
            print(f"[webui2] :{port} serves {model_id!r}, not {name}; leaving it alone")
            continue
        srv = Server(name, MODELS_DIR)  # matching live server: reuse, no start
        RESIDENT["model"], RESIDENT["srv"] = name, srv
        print(f"[webui2] adopted warm {name} on :{port}")
        return


def ensure_server(model_name):
    if model_name not in MODELS:
        # a discovered id: the backend is foreign and already serving; nothing
        # local is involved beyond building the handle
        d = next((d for d in discovered_models() if d["id"] == model_name), None)
        if d is None:
            time.sleep(0.2)  # the background refresher may be mid-sweep
            d = next((d for d in discovered_models() if d["id"] == model_name), None)
        if d is None:
            raise RuntimeError(f"unknown model {model_name!r}: not in the registry and not on any "
                               "reachable backend (see /api/status 'discovered')")
        if RESIDENT["model"] == model_name and RESIDENT["srv"]:
            return RESIDENT["srv"], True
        srv = DiscoveredModel(model_name, d)
        RESIDENT.update(model=model_name, srv=srv, attach=None)
        print(f"[webui2] backend {model_name} -> {d['base']} (discovered, {d['kind']})")
        return srv, True
    attach = SETTINGS.get("attach")
    if attach:
        # an attached backend is someone else's process: no weights check, no
        # memory floor, no retirement of local listeners. dqa_common's Server
        # attach mode validates the server's metadata against the model spec
        # and fails loudly on a wrong kind or wrong family.
        if (RESIDENT["model"] == model_name and RESIDENT["attach"] == attach
                and RESIDENT["srv"] and RESIDENT["srv"]._ready()):
            return RESIDENT["srv"], True
        try:
            srv = Server(model_name, MODELS_DIR, server_url=normalize_server_url(attach))
        except SystemExit as e:
            # the classic --server-vs-ollama tangle: attach URL speaks like a
            # multi-model backend (no llama.cpp architecture metadata, or a
            # family mismatch with the canned default). Steer to a decision
            # model actually discovered there, persisted, and say so.
            base = normalize_server_url(attach)
            pool = [d for d in discovered_models()
                    if d["base"] == base and d["kind"] == "decision"]
            vision_first = sorted(pool, key=lambda d: not d.get("vision"))
            if not vision_first:
                raise RuntimeError(f"{str(e)}\n    and no decision-capable model was discovered on "
                                   f"{base}: pull one (ollama pull d3:2b / tev1 / nimble / clef-flash)")
            d = vision_first[0]
            try:
                save_settings({"model": d["id"]})
            except Exception as e:
                print(f"[webui2] WARNING: steering to {d['id']} could not be persisted to "
                      f"settings.json ({e.__class__.__name__}: {e}); it applies to this session only")
            srv = DiscoveredModel(d["id"], d)
            RESIDENT.update(model=d["id"], srv=srv, attach=attach)
            print(f"[webui2] attach answered: {attach} does not serve {model_name!r}; "
                  f"steered to discovered {d['id']} (decision{'+vision' if d.get('vision') else ''})")
            return srv, True
        RESIDENT.update(model=model_name, srv=srv, attach=attach)
        print(f"[webui2] attached {model_name} -> {attach}")
        return srv, True
    if RESIDENT["model"] == model_name and RESIDENT["srv"] and RESIDENT["srv"]._ready():
        return RESIDENT["srv"], True  # reusing this session's own warm resident
    retire((RESIDENT["model"], RESIDENT["srv"]))
    RESIDENT.update(model=None, srv=None, attach=None)
    if not _port_open(MODELS[model_name]["port"]):
        retire_all_others(model_name)
        spec = MODELS[model_name]
        needed = sum((Path(MODELS_DIR) / f).stat().st_size for f in (spec["model"], spec["mmproj"])) / 1024 ** 3
        have = free_gb()
        if have < needed + 12:
            raise RuntimeError(f"MemAvailable {have:.1f} GB is too tight for {model_name} "
                               f"(~{needed:.1f} GB + overhead). Free memory first, then retry.")
    srv = Server(model_name, MODELS_DIR)
    RESIDENT.update(model=model_name, srv=srv, attach=None)
    print(f"[webui2] ready {model_name} on :{srv.port} "
          f"({'reused' if srv.reused else f'loaded in {srv.started_us:.0f}s'})")
    return srv, srv.reused


def stop_all():
    if SETTINGS.get("attach"):
        RESIDENT.update(model=None, srv=None, attach=None)
        return  # an attached backend belongs to whoever runs it; never kill on exit
    retire((RESIDENT["model"], RESIDENT["srv"]))
    RESIDENT.update(model=None, srv=None, attach=None)


# --- settings -------------------------------------------------------------------
def load_settings():
    global SETTINGS
    SETTINGS = dict(DEFAULT_SETTINGS)
    if SETTINGS_PATH.exists():
        try:
            saved = json.loads(SETTINGS_PATH.read_text())
            for k in DEFAULT_SETTINGS:
                if k in saved:
                    SETTINGS[k] = saved[k]
        except Exception as e:
            print(f"[webui2] settings ignored ({e.__class__.__name__}); using defaults")
    q_saved = SETTINGS.get("question") if isinstance(SETTINGS.get("question"), dict) else {}
    SETTINGS["question"] = {**DEFAULT_SETTINGS["question"], **q_saved}
    if not SETTINGS.get("endpoint"):
        SETTINGS["endpoint"] = SELF_ENDPOINT or "http://127.0.0.1:9856/api/process"
    else:
        # a persisted endpoint can silently outlive its own bind: launched
        # --host 0.0.0.0 once (endpoint recorded as a LAN IP), now bound
        # loopback-only on another port -> the browser's Submit POSTs to an
        # address that refuses connections and dies with "failed to fetch".
        # Self-shaped endpoints (this app's own path pattern on any local
        # address) are re-anchored to the current bind; genuine remote
        # endpoints are left exactly as saved.
        u = urllib.parse.urlparse(str(SETTINGS["endpoint"]))
        if (u.path or "/").rstrip("/") == "/api/process":
            from dqa_common import normalize_server_url
            try:
                resolved = socket.getaddrinfo(u.hostname, None)
                uhost = {h[4][0] for h in resolved}
            except Exception:
                uhost = set()
            local = {a for a in local_addresses() if a not in ("localhost",)} | {"127.0.0.1", "localhost"}
            if (uhost & local) or u.hostname in ("localhost", "127.0.0.1"):
                if str(SETTINGS["endpoint"]) != SELF_ENDPOINT:
                    print(f"[webui2] endpoint re-anchored from '{SETTINGS['endpoint']}' "
                          f"to '{SELF_ENDPOINT}' (stale self-bind from a previous run)")
                    SETTINGS["endpoint"] = SELF_ENDPOINT


def validate_question_fields(q):
    """Round-trip a settings question through the real validator before saving."""
    try:
        build_question_set([{k: q.get(k, "") for k in ("text", "type", "options", "levels", "guidance")}])
    except ValueError as e:
        return str(e)
    return None


def parse_questions_json(raw_text):
    """Validate a questions_json payload into (sanitized qset, preview rows).
    Accepts a uniform question set, a {"questions": {...}} wrapper, or a
    per-file spec with a "default" rule (used for this single state). Each
    question may carry its own short "guidance" string; sanitize_question
    folds that guidance into the question's instructions before dispatch."""
    try:
        spec = json.loads(raw_text)
    except json.JSONDecodeError as e:
        raise ValueError(f"questions_json is not valid JSON: {e}")
    if not isinstance(spec, dict) or not spec:
        raise ValueError("questions_json must be a non-empty JSON object")
    if ("questions" in spec and isinstance(spec["questions"], dict)
            and "type" not in spec["questions"]):
        spec = spec["questions"]
    elif not all(isinstance(v, dict) and "type" in v for v in spec.values()):
        entry = spec.get("default")
        if isinstance(entry, dict) and "type" not in entry and isinstance(entry.get("questions"), dict):
            entry = entry["questions"]
        if not isinstance(entry, dict) or not all(
                isinstance(v, dict) and "type" in v for v in entry.values()):
            raise ValueError("questions_json must be a uniform question set "
                             "(name -> {type, instructions, ...}) or contain a default rule")
        spec = entry
    qset, preview = {}, []
    for name, q in spec.items():
        if not isinstance(q, dict):
            raise ValueError(f"questions_json[{name}] must be an object")
        try:
            sanitized = sanitize_question(q, name, f"questions_json[{name}]")
        except SystemExit as e:
            raise ValueError(str(e))
        qset[name] = sanitized
        preview.append({"name": name, "type": sanitized["type"],
                        "instructions": q.get("instructions", ""),
                        "guidance": q.get("guidance", "") or "",
                        "criteria": sanitized.get("criteria")})
    if not qset:
        raise ValueError("questions_json contains no questions")
    return qset, preview


def save_settings(new):
    for k, v in new.items():
        if k not in DEFAULT_SETTINGS:
            raise ValueError(f"unknown setting {k!r}")
    if "model" in new and new["model"] not in model_choices():
        backend_probe_rows_blocking()  # one on-demand sweep: ollama ids are
        # never in the cold cache, and --server steering legitimately names one
        if new["model"] not in model_choices():
            raise ValueError(f"unknown model {new['model']!r}; known: {', '.join(model_choices())}")
    if "endpoint" in new and new["endpoint"]:
        ep = str(new["endpoint"]).strip()
        u = urllib.parse.urlparse(ep)
        if not (u.scheme in ("http", "https") and u.netloc):
            raise ValueError(f"endpoint must be an http(s) URL, got {ep!r}")
        new["endpoint"] = ep
    if "pdf_mode" in new and new["pdf_mode"] not in ("text", "pages"):
        raise ValueError("pdf_mode must be 'text' or 'pages'")
    if "attach" in new:
        a = new["attach"]
        a = str(a).strip() if a else None
        if a:
            u = urllib.parse.urlparse(normalize_server_url(a))
            if not (u.scheme in ("http", "https") and u.netloc):
                raise ValueError(f"attach must be an http(s) URL of a running llama-server, got {a!r}")
            a = normalize_server_url(a)
        new["attach"] = a  # None = manage the llama-server here, as always
    if "backends" in new:
        b = new["backends"]
        if b is None or not str(b).strip():
            new["backends"] = None
        else:
            parts = [u.strip() for u in re.split(r"[,;\s]+", str(b)) if u.strip()]
            bad = [u for u in parts if urllib.parse.urlparse(normalize_server_url(u)).scheme
                   not in ("http", "https")]
            if bad:
                raise ValueError(f"backends: not http(s) URLs: {bad}")
            new["backends"] = ", ".join(normalize_server_url(u) for u in parts) or None
    q = new.get("question")
    if q is not None:
        if not isinstance(q, dict):
            raise ValueError("question must be an object")
        merged = {**DEFAULT_SETTINGS["question"], **{k: q.get(k, "") for k in q}}
        err = validate_question_fields(merged)
        if err:
            raise ValueError(f"question invalid: {err}")
        new["question"] = merged
    for key in ("reference_top_k", "reference_max_chars"):
        if key in new:
            try:
                val = int(new[key])
            except (TypeError, ValueError):
                raise ValueError(f"{key} must be a positive integer")
            if val < 1:
                raise ValueError(f"{key} must be >= 1")
            new[key] = val
    SETTINGS.update(new)
    APP_DIR.mkdir(parents=True, exist_ok=True)
    SETTINGS_PATH.write_text(json.dumps(SETTINGS, indent=1))
    return dict(SETTINGS)


# --- the local processing path ---------------------------------------------------
def process_multipart(fields, files, via):
    """The one dispatch both /api/process and self-targeted /api/submit use."""
    model_name = fields.get("model") or SETTINGS["model"]
    if model_name not in MODELS and model_name not in [d["id"] for d in discovered_models()]:
        raise ValueError(f"unknown model {model_name!r}; known: {', '.join(model_choices())}")
    spec = MODELS.get(model_name)  # canned spec; discovered models get theirs remote
    if spec is None:
        disc = next((d for d in discovered_models() if d["id"] == model_name), None)
        if disc is None:
            raise ValueError(f"{model_name!r} vanished between discovery and dispatch; retry")
        spec = remote_spec(disc)
    pdf_mode = fields.get("pdf_mode") or SETTINGS["pdf_mode"]

    uploads, names, ref_docs, ref_names = [], [], [], []
    for fieldname, fname, raw in files:
        if not raw:
            continue
        if fieldname in ("reference", "references", "reference_file", "reference_files"):
            ref_docs.append((fname, raw.decode("utf-8", "replace")))
            ref_names.append(fname)
            continue
        kind, path, hid = stage_upload(fname, raw)
        uploads.append((fname, kind, path, hid))
        names.append(fname)
    pasted = fields.get("text") or ""
    if not uploads and not pasted.strip():
        raise ValueError("no content: attach file parts or pass text=<pasted text>")

    if fields.get("questions_json"):
        qset, _preview = parse_questions_json(fields["questions_json"])
    else:
        q = SETTINGS["question"]
        question_text = fields.get("question") or q.get("text") or ""
        guidance = fields.get("guidance") if fields.get("guidance") is not None else q.get("guidance", "")
        qset = build_question_set([{ "text": question_text,
                                     "type": fields.get("type") or q.get("type") or "noul",
                                     "options": fields.get("options") if fields.get("options") is not None else q.get("options", ""),
                                     "levels": fields.get("levels") if fields.get("levels") is not None else q.get("levels", ""),
                                     "guidance": guidance or ""}])

    ref_meta = {}
    if ref_docs:
        try:
            ref_index = ReferenceIndex.from_documents(ref_docs)
            top_k = int(fields.get("reference_top_k") or SETTINGS.get("reference_top_k", 2))
            max_chars = int(fields.get("reference_max_chars") or SETTINGS.get("reference_max_chars", 500))
            qset, ref_meta = apply_references(qset, ref_index, top_k=top_k, max_chars=max_chars)
        except SystemExit as e:
            raise ValueError(str(e))

    state, urls, notes = build_state_parts(uploads, pasted, pdf_mode=pdf_mode,
                                           dpi=150, max_pages=4, text_chars=12000,
                                           image_max_side=1024)
    if state is None and not urls:
        raise ValueError("content resolved to an empty state")
    t0 = time.time()
    srv, reused = ensure_server(model_name)
    model_name = getattr(srv, "loaded_id", model_name)
    spec = srv.spec  # the behavioral spec of whatever answered (canned or discovered)
    if urls and state is not None and spec.get("img_one_question_per_request"):
        raise ValueError(f"{model_name} + mixed text/image state is untested in this build; "
                         "use text-only or image-only content for this model.")

    out = {"model": model_name, "kind": spec["kind"], "via": via, "reused": reused}
    base = srv.base

    if spec["kind"] == "decision":
        mid = None
        if srv.loaded_id:
            mid = srv.loaded_id
        if urls and state:
            def call():
                # shaped here too: the mixed text+photo path sends to ollama
                # in its bare-base64 form (llama.cpp keeps its data URLs)
                env = system_one(base, state, backend_image_urls(srv, urls), qset, model=mid)
                return normalize_systemone_answers(env["answers"]), env.get("usage") or {}
        elif urls:
            def call():
                return image_system_one(srv, urls, qset)
        else:
            def call():
                env = system_one(base, state, None, qset, model=mid)
                return normalize_systemone_answers(env["answers"]), env.get("usage") or {}
        (answers, usage), retried = ask_with_recovery(model_name, call, out, ", ".join(names))
        if retried:
            out["retried_after_server_error"] = True
        out.update(answers=answers, questions=qset, usage=usage)
    else:
        (answers, usage, meta), retried = ask_with_recovery(
            model_name, lambda: control_ask(base, urls or [], qset, state=state,
                                            model=getattr(srv, "loaded_id", None)), out,
            ", ".join(names))
        if retried:
            out["retried_after_server_error"] = True
        out.update(answers=answers, questions=qset, usage=usage, control=meta)
    out["ms"] = round((time.time() - t0) * 1000, 1)
    out["content_notes"] = notes
    out["files"] = names
    if ref_docs:
        out["reference_files"] = ref_names
        out["references_used"] = ref_meta
    return out


def relay_multipart(ctype, body, endpoint):
    """Server-side relay to the configured endpoint (no CORS, curl parity).
    The raw multipart body passes through untouched."""
    req = urllib.request.Request(endpoint, data=body,
                                 headers={"Content-Type": ctype, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
    except Exception as e:
        raise RuntimeError(f"relay to {endpoint} failed: {e.__class__.__name__}: {e}")


def log_row(row):
    try:
        JSONL_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(JSONL_PATH, "a") as f:
            f.write(json.dumps(row) + "\n")
    except Exception as e:
        print(f"[webui2] jsonl row failed: {e.__class__.__name__}: {e}")


def local_addresses():
    """Every IPv4 address this box answers on (loopback, LAN, Tailscale...)."""
    addrs = {"127.0.0.1", "localhost"}
    if sys.platform == "linux" and shutil.which("ip"):
        # `ip addr` enumerates every interface (tailscale0 included) but only
        # exists on Linux; macOS and Windows have neither the command nor a
        # need for it -- the socket fallback below enumerates fine there, and
        # an absent `ip` is an expected condition, not an error, so no warning.
        try:
            out = subprocess.run(["ip", "-4", "-o", "addr", "show"],
                                 capture_output=True, text=True, timeout=10).stdout
            for m in re.finditer(r"inet (\d+\.\d+\.\d+\.\d+)", out):
                addrs.add(m.group(1))
        except Exception as e:
            print(f"[webui2] 'ip addr' failed ({e.__class__.__name__}); falling back "
                  "to socket-based address discovery")
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect_ex(("8.8.8.8", 80))  # no packet sent; reveals the primary route
        addrs.add(s.getsockname()[0])
        s.close()
        addrs.update(socket.gethostbyname_ex(socket.gethostname())[1])
    except Exception as e:
        print(f"[webui2] socket address discovery failed ({e.__class__.__name__}); "
              "SELF_ENDPOINT falls back to loopback")
    return addrs


def primary_address():
    try:
        return sorted(local_addresses() - {"127.0.0.1", "localhost"})[0]
    except IndexError:
        return "127.0.0.1"


_DISCO = {"at": 0.0, "models": []}


_PROBE = {"at": 0.0, "rows": []}

_SWEEP_LOCK = threading.Lock()
BOOT_AT = 0.0
BOOT_AT = 0.0


def backend_probe_rows(max_age=30.0, block=False):
    """Backend diagnostics for the settings modal. The sweep takes seconds
    (per-URL timeouts add up, especially on Windows connection handling), so a
    request path must never pay it: callers in request threads use block=False,
    which kicks the background refresher and returns the last known rows plus
    their age — instant, eventually-correct. Only the startup banner and the
    background refresher call this with block=True."""
    now = time.time()
    age = now - _PROBE["at"]
    if not block and age < max_age:
        if age > 0 and _PROBE.get("stale") is None:
            _PROBE["stale"] = False
        return _PROBE["rows"]
    if not block:
        if _SWEEP_LOCK.locked():
            threading.Thread(target=backend_probe_rows_blocking, daemon=True).start()
        _PROBE["stale"] = age > 0.5
        return _PROBE["rows"]
    return backend_probe_rows_blocking()


def discovery_scope():
    """Backends to probe. Explicit URLs (the 'Discovery backends' setting and
    the attach URL) win outright: the user named their servers, so the sweep is
    exactly those -- no llama.cpp/registry candidates, no default-port guesses.
    With nothing configured, the defaults apply in their order."""
    urls = []
    for u in re.split(r"[,;\s]+", SETTINGS.get("backends") or ""):
        if u.strip():
            urls.append(normalize_server_url(u.strip()))
    if SETTINGS.get("attach"):
        a = normalize_server_url(SETTINGS["attach"])
        if a not in urls:
            urls.append(a)
    return urls, bool(urls)


def backend_probe_rows_blocking():
    """The synchronous sweep — startup banner and the background refresher."""
    with _SWEEP_LOCK:
        try:
            # scope first: explicit URLs win outright (no registry guessing,
            # no default-port noise); only an unconfigured app falls back to
            # the defaults
            urls, explicit = discovery_scope()
            rows = probe_backends(urls, include_registry=not explicit)
        except Exception as e:
            print(f"[webui2] backend probe failed: {e.__class__.__name__}: {e}")
            _PROBE["error"] = f"{e.__class__.__name__}: {e}"
            _PROBE["rows"] = _PROBE.get("last_good_rows", [])
        else:
            if rows:
                _PROBE.pop("error", None)
                _PROBE["rows"] = rows
                _PROBE["last_good_rows"] = [dict(r) for r in rows]
            elif _PROBE.get("last_good_rows"):
                _PROBE["error"] = ("refresh found no models; keeping the previous list "
                                   f"({len(_PROBE['last_good_rows'])} models) instead of blanking the chip")
                _PROBE["rows"] = _PROBE["last_good_rows"]
            else:
                _PROBE.pop("error", None)
        _PROBE["at"] = time.time()
        _PROBE["stale"] = False
        return _PROBE["rows"]


def discovered_models(max_age=120.0):
    """The chip/dropdown's model list. This USED to have its own probing path
    (discover_all) that worked on one box and silently returned [] on another
    while the boot banner's newer probe_backends walk found everything — a
    two-probe-implementation divergence you can't debug from the console.

    There is now exactly one probe implementation: backend_probe_rows() (the
    same one the boot banner prints), flattened into descriptors here; the
    older TTL body below it was unreachable dead code and is gone."""
    out, seen = [], set()
    for row in backend_probe_rows(max_age=max_age, block=False):
        for m in row["models"]:
            key = (m["id"], row["base"])
            if key in seen:
                continue
            seen.add(key)
            # the row carries the server kind ("ollama"/"llamacpp"/"openai");
            # without it in the flipped descriptor, webui2's specs misclassify
            # ollama models (batching off, data-URL payloads 400ing)
            out.append({**m, "base": row["base"], "server": row.get("server")})
    if not out and _PROBE.get("error"):
        out = []  # empty but explainable; status carries the reason
    return out


def model_choices():
    """What the model dropdown serves: canned registry names plus every
    discovered id, which may include the same d1 on a remote backend."""
    out = list(MODELS)
    for d in discovered_models():
        if d["id"] not in out:
            out.append(d["id"])
    return out


def status_snapshot():
    ports = {}
    for name, s in MODELS.items():
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{s['port']}/v1/models", timeout=2) as r:
                d = json.loads(r.read().decode())
                ports[name] = (d.get("data") or [{}])[0].get("id") or "listening"
        except Exception:
            ports[name] = None
    return {"resident": RESIDENT["model"], "mem_available_gb": round(free_gb(), 1),
            "ports": ports, "settings": SETTINGS, "self_endpoint": SELF_ENDPOINT,
            "attached": RESIDENT["attach"] or SETTINGS.get("attach"),
            "discovered": discovered_models(),
            "probe": _PROBE["rows"],
            "probe_stale": bool(_PROBE.get("stale")),
            "probe_age_s": round(time.time() - _PROBE["at"], 1) if _PROBE["at"] else None,
            "uptime_s": round(time.time() - BOOT_AT, 1) if BOOT_AT else 0,
            "scope": discovery_scope()[0] or "defaults",
            "port": ARGS.port,
            "local_ips": sorted(a for a in local_addresses() if a not in ("localhost",)),
            "listen_all": BIND_HOST in ("0.0.0.0", "::")}


# --- HTTP -----------------------------------------------------------------------
def _is_self_endpoint(endpoint):
    """Self = the process path on this box's own port, by ANY address this box
    answers on. Matters now that 0.0.0.0 binding makes LAN, Tailscale and
    loopback URLs all describe the same app."""
    try:
        u = urllib.parse.urlparse(endpoint.strip())
        if u.scheme not in ("http", "https") or not u.netloc:
            return False
        if (u.path or "/").rstrip("/") != "/api/process":
            return False
        port = u.port or (443 if u.scheme == "https" else 80)
        return port == ARGS.port and u.hostname in local_addresses()
    except ValueError:
        return False


def ask_with_recovery(model_name, call, out, files_desc=""):
    """Local model call with staged recovery for the llama.cpp 1.1.0-dev
    slot-manager bug. An image chunk can fail outright ("failed to prepare
    attention ubatches" -> "failed to process mtmd chunk") when the prompt
    prefix sits on a polluted KV slot -- and the failure is DETERMINISTIC,
    because the retry LCP-selects the same slot every time (observed
    2026-12-12: three identical failures at chunk idx=520). Stages:
      1. one retry after a short purge delay (handles the transient case);
      2. restart the model server for clean slots -- seconds with a hot page
         cache, then the ask lands fresh. The persistent case always comes
         back green from stage 2."""
    try:
        return call(), False
    except RuntimeError as e:
        if "returned 5" not in str(e):  # 500/503/504-class only
            raise
        print(f"[webui2] server 5xx ({str(e)[:80]}); retrying after purge delay")
        time.sleep(1.0)
        try:
            return call(), True
        except RuntimeError as e2:
            if "returned 5" not in str(e2):
                raise RuntimeError(f"{e}; retry failed with: {e2}")
            print(f"[webui2] persistent 5xx; restarting {model_name} for clean KV slots "
                  f"(content: {files_desc or 'n/a'})")
            retire((RESIDENT["model"], RESIDENT["srv"]))
            RESIDENT["model"], RESIDENT["srv"] = None, None
            ensure_server(model_name)
            out["recovered_by_server_restart"] = True
            return call(), True


class Handler(BaseHTTPRequestHandler):
    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY:
            raise ValueError(f"body too large ({n} bytes)")
        return self.rfile.read(n)

    def log_message(self, fmt, *args):
        if args and "/api/status" in str(args[0]):
            return
        print(f"[http] {args[0]}")

    def do_GET(self):
        try:
            if self.path in ("/", "/index.html"):
                body = HTML.replace("/*__MODELS__*/null", json.dumps(
                    {n: {k: s[k] for k in ("kind", "params", "origin", "port")}
                     for n, s in MODELS.items()})).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/status":
                try:
                    self._json(200, status_snapshot())
                except Exception as e:
                    print(f"[webui2] /api/status failed: {e.__class__.__name__}: {e}")
                    self._json(500, {"ok": False, "error": f"{e.__class__.__name__}: {e}",
                                     "hint": "the webui2 console has the traceback"})
            elif self.path == "/api/settings":
                self._json(200, {"ok": True, "settings": SETTINGS})
            elif self.path == "/favicon.ico":
                self._json(404, {"ok": False})
            else:
                self._json(404, {"ok": False, "error": f"no route {self.path}"})
        except Exception as e:
            self._json(500, {"ok": False, "error": f"{e.__class__.__name__}: {e}"})

    def do_POST(self):
        try:
            body = self._read_body()
            ctype = self.headers.get("Content-Type", "")
            if self.path == "/api/settings":
                self._json(200, {"ok": True, "settings": save_settings(json.loads(body.decode()))})
            elif self.path == "/api/questions/validate":
                payload = json.loads(body.decode())
                qset, preview = parse_questions_json(payload.get("questions_json", ""))
                self._json(200, {"ok": True, "count": len(preview), "questions": preview,
                                 "sanitized": qset})
            elif self.path == "/api/stop":
                with LOCK:
                    stop_all()
                self._json(200, {"ok": True, "status": status_snapshot()})
            elif self.path in ("/api/process", "/api/submit"):
                if "multipart/form-data" not in ctype:
                    raise ValueError(f"{self.path} takes multipart/form-data "
                                     "(curl -F ...); JSON is not accepted in v2")
                fields, files = parse_multipart(ctype, body)

                def logged_process(via):
                    """process_multipart with the row always landing -- errors
                    used to vanish from webui2.jsonl, which made the mtmd
                    failures undiagnosable from the results file."""
                    try:
                        out = process_multipart(fields, files, via=via)
                    except Exception as e:
                        log_row({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "via": via,
                                 "model": fields.get("model") or SETTINGS["model"],
                                 "files": [f[1] for f in files],
                                 "question": fields.get("question") or SETTINGS["question"]["text"],
                                 "pdf_mode": fields.get("pdf_mode"),
                                 "error": f"{e.__class__.__name__}: {e}"})
                        raise
                    log_row({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **{
                        k: out.get(k) for k in ("via", "model", "files", "reference_files",
                                                "references_used")}, "ms": out.get("ms"),
                        "answers": out.get("answers"), "usage": out.get("usage"),
                        "notes": out.get("content_notes"),
                        "retried": out.get("retried_after_server_error"),
                        "recovered_by_restart": out.get("recovered_by_server_restart")})
                    return out

                if self.path == "/api/process":
                    with LOCK:
                        out = logged_process("process")
                    self._json(200, {"ok": True, **out})
                    return
                # /api/submit: local when the configured endpoint is ours, else relay
                endpoint = (fields.get("endpoint") or SETTINGS["endpoint"]).strip()
                is_self = _is_self_endpoint(endpoint)
                if is_self:
                    with LOCK:
                        out = logged_process("submit")
                    self._json(200, {"ok": True, **out})
                else:
                    status, rbody = relay_multipart(ctype, body, endpoint)
                    parsed = None
                    parsed, raw_note = None, ""
                    try:
                        parsed = json.loads(rbody)
                    except Exception as e:
                        raw_note = f" (reply was not JSON: {e.__class__.__name__}; first 200 chars: {rbody[:200]!r})"
                        print(f"[webui2] relay reply not JSON: {raw_note}")
                    log_row({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "via": "relay",
                             "endpoint": endpoint, "http_status": status,
                             "files": [f[1] for f in files],
                             "body_chars": len(rbody)})
                    self._json(200, {"ok": status < 400, "via": "relay", "endpoint": endpoint,
                                     "http_status": status, "body": rbody, "parsed": parsed})
            else:
                self._json(404, {"ok": False, "error": f"no route {self.path}"})
        except json.JSONDecodeError:
            self._json(400, {"ok": False, "error": "bad JSON body"})
        except ValueError as e:
            self._json(400, {"ok": False, "error": str(e)})
        except RuntimeError as e:
            self._json(503, {"ok": False, "error": str(e)})
        except BrokenPipeError:
            pass
        except Exception as e:
            self._json(500, {"ok": False, "error": f"{e.__class__.__name__}: {e}"})


# --- the page -------------------------------------------------------------------
HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>decision-fileqa · webui2</title>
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
main{max-width:1280px;margin:0 auto;padding:16px;display:grid;gap:16px;
  grid-template-columns:minmax(340px,5fr) minmax(420px,7fr)}
@media(max-width:960px){main{grid-template-columns:1fr}}
section{background:var(--panel);border:1px solid var(--edge);border-radius:12px;padding:14px 16px}
h2{font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:var(--dim);margin:2px 0 10px}
textarea,input[type=text],select{width:100%;background:#0b0e13;color:var(--tx);border:1px solid var(--edge);
  border-radius:8px;padding:8px 10px;font:13px/1.5 var(--mono)}
textarea:focus,input:focus,select:focus{outline:none;border-color:var(--acc)}
label{display:block;font:12px var(--mono);color:var(--dim);margin:10px 0 4px}
#drop{border:1.5px dashed var(--edge);border-radius:10px;padding:22px 10px;text-align:center;color:var(--dim);cursor:pointer}
#drop.over{border-color:var(--acc);color:var(--acc)}
#drop b{color:var(--tx)}
#items{display:flex;flex-direction:column;gap:6px;margin-top:10px}
.item{display:flex;align-items:center;gap:9px;background:#0b0e13;border:1px solid var(--edge);
  border-radius:8px;padding:6px 9px;font-size:13px}
.item .k{font:10px/1 var(--mono);padding:3px 6px;border-radius:4px;background:#1d2430;color:var(--dim)}
.item .n{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.item .s{color:var(--dim);font:11px var(--mono)}
button.mini{padding:3px 8px;font-size:12px;border-radius:5px;color:var(--bad);background:transparent;
  border-color:transparent}
button.mini:hover{border-color:var(--bad)}
.tiny{font:11px var(--mono);color:var(--dim)}
.config{background:#0b0e13;border:1px solid var(--edge);border-radius:10px;padding:11px 12px}
.config .rw{display:flex;gap:8px;align-items:baseline;margin-bottom:6px}
.config .k{font:11px var(--mono);color:var(--dim);min-width:74px}
.config .v{font:12px var(--mono);color:var(--tx);word-break:break-all}
.badge{font:10px var(--mono);padding:2px 7px;border-radius:4px;background:#1d2430;color:var(--dim)}
.badge.bad{color:var(--bad)} .badge.warn{color:var(--warn)} .badge.okc{color:var(--ok)}
.qcard{background:#0b0e13;border:1px solid var(--edge);border-radius:8px;padding:8px 10px;margin-bottom:6px}
.qcard .qh{display:flex;gap:8px;align-items:baseline;flex-wrap:wrap}
.qcard .qn{font:11px var(--mono);color:var(--acc)}
.qcard .qt{font-size:13px;margin-top:4px;white-space:pre-wrap}
.qcard .qg{font:11px/1.4 var(--mono);color:var(--dim);margin-top:5px;white-space:pre-wrap}
#results .ans{border:1px solid var(--edge);border-radius:10px;padding:11px 13px;margin-bottom:10px;background:#0b0e13}
.ans .qh{display:flex;gap:8px;align-items:baseline;margin-bottom:7px}
.ans .qn{font:11px var(--mono);color:var(--dim);word-break:break-all}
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
pre.raw{background:#0b0e13;border:1px solid var(--edge);border-radius:8px;padding:10px;
  font:12px/1.5 var(--mono);overflow:auto;max-height:340px;white-space:pre-wrap}
#modal{position:fixed;inset:0;background:rgba(10,12,16,.72);display:none;align-items:center;justify-content:center;z-index:9}
#modal .box{background:var(--panel);border:1px solid var(--edge);padding:18px 20px;border-radius:12px;
  width:min(620px,94vw);max-height:92vh;overflow:auto}
#busy{position:fixed;inset:0;background:rgba(10,12,16,.72);display:none;align-items:center;justify-content:center;z-index:10;backdrop-filter:blur(2px)}
#busy .box{background:var(--panel);border:1px solid var(--edge);padding:22px 30px;border-radius:12px;text-align:center;max-width:440px}
#busy .spin{width:26px;height:26px;border:3px solid var(--edge);border-top-color:var(--acc);border-radius:50%;
  margin:0 auto 12px;animation:r 1s linear infinite}
@keyframes r{to{transform:rotate(360deg)}}
#err{background:#2d1517;border:1px solid var(--bad);color:#f2a8a5;border-radius:10px;padding:10px 13px;margin-bottom:10px;display:none}
.row{display:flex;gap:10px}
.row>*{flex:1}
</style></head><body>
<header>
  <h1>decision-fileqa · webui2</h1>
  <span class="chip" id="st-resident">no model resident</span>
  <span class="chip">MemAvail <b id="st-mem">–</b></span>
  <span class="chip" id="st-disco" title="model ids discovered on reachable backends (Ollama :11434, llama-server :8080, this app's registry)">no backends discovered</span>
  <span class="spacer"></span>
  <button class="ghost" id="cfgbtn" title="API endpoint, model, question">⚙ Settings</button>
  <button class="ghost" id="stopbtn" title="Stop the resident llama-server to free unified memory">Free memory</button>
</header>
<main>
<section>
  <h2>1 · Content</h2>
  <div id="drop"><b>Drop files</b> or click to browse<br>
    <span class="tiny">text · pdf · docx · images — sent as multipart on submit</span></div>
  <input type="file" id="fileinp" multiple hidden>
  <div id="items"></div>
  <label>Pasted text (optional)</label>
  <textarea id="paste" placeholder="paste anything; rides the same multipart POST as the files" rows="4"></textarea>
  <label>PDF handling
    <select id="pdfmode" style="margin-top:4px">
      <option value="text">extract text (pdftotext -layout)</option>
      <option value="pages">render pages (first 4, 150 dpi)</option>
    </select>
  </label>
</section>

<section>
  <h2>2 · Target &amp; question</h2>
  <div class="config" id="cfgview"></div>
  <label style="margin-top:14px">Question set JSON (optional — overrides the configured single question; batched questions with per-question guidance)</label>
  <div class="row">
    <input type="file" id="qjsonfile" accept=".json,application/json" style="flex:2">
    <button id="qjsonclear" class="ghost" style="flex:0 0 auto">Clear JSON</button>
  </div>
  <div class="tiny" id="qjsonstatus" style="margin-top:5px">No JSON selected — using the question configured in Settings.</div>
  <div id="qpreview" style="margin-top:8px"></div>
  <label style="margin-top:12px">Reference documents (optional — .md / .markdown / .txt; short matching snippets are retrieved per question)</label>
  <input type="file" id="refinp" multiple accept=".md,.markdown,.txt,text/markdown,text/plain">
  <div id="refitems" style="margin-top:6px"></div>
  <div style="margin-top:14px">
    <button class="primary" id="submitbtn" style="padding:9px 22px">Submit</button>
    <span class="tiny" id="note"></span>
  </div>
</section>
</main>

<div style="max-width:1280px;margin:-6px auto 30px;padding:0 16px">
  <section>
    <h2>3 · Response</h2>
    <div id="err"></div>
    <div id="results"><span class="tiny">Nothing submitted yet.</span></div>
  </section>
</div>

<div id="modal"><div class="box">
  <h2 style="margin-top:0">Settings</h2>
  <label>API endpoint (multipart POST target)</label>
  <input type="text" id="s-endpoint" placeholder="http://<this-app-host>:9856/api/process">
  <div class="tiny" style="margin-top:4px">the Submit button posts files+text here as multipart/form-data; this app's own endpoint is the default</div>
  <label style="margin-top:12px">Backend llama-server (attach; optional)</label>
  <input type="text" id="s-attach" placeholder="http://gpu-box:8080  -- empty = managed here">
  <div class="tiny" style="margin-top:4px">point /api/process at an already-running llama-server instead of starting one, for environments where llama-server can't be managed locally. The model above must match the server's weights; nothing is started or stopped here while this is set</div>
  <label style="margin-top:12px">Discovery backends (optional, comma-separated)</label>
  <input type="text" id="s-backends" placeholder="http://192.168.1.20:11434, http://gpu-box:8080">
  <div class="tiny" style="margin-top:4px">extra /v1/systemone backends to auto-discover models from (Ollama on another box, llama-servers anywhere); empty = defaults only (local Ollama :11434, :8080, registry)</div>
  <label style="margin-top:12px">Backend diagnostics</label>
  <div class="tiny" id="s-disco-diag" style="white-space:pre-wrap;font-family:ui-monospace,monospace;margin-top:4px">probing backend candidates...</div>
  <label>Model</label>
  <select id="s-model"></select>
  <label>Question</label>
  <input type="text" id="s-qtext" placeholder="e.g. Is this document an invoice or a bill?">
  <label>Answer type</label>
  <select id="s-qtype">
    <option value="noul">yes / no (probability)</option>
    <option value="choice">choice (pick options below)</option>
    <option value="score">score (2–10 level descriptions)</option>
  </select>
  <div id="s-opts-wrap"><label>Options — one per line, "name — description"</label>
    <textarea id="s-qopts" rows="4" placeholder="invoice — A bill for goods or services&#10;letter — Correspondence"></textarea></div>
  <div id="s-lvls-wrap"><label>Levels — LOWEST level first (2–10 lines)</label>
    <textarea id="s-qlvls" rows="3" placeholder="not at all&#10;mixed&#10;strictly"></textarea></div>
  <label>Short guidance for this question (optional)</label>
  <textarea id="s-qguide" rows="2" placeholder="e.g. count only individually identifiable health information"></textarea>
  <label>PDF handling default</label>
  <select id="s-pdfmode">
    <option value="text">extract text</option>
    <option value="pages">render pages</option>
  </select>
  <div class="row">
    <div><label>Reference chunks per question</label><input type="text" id="s-reftopk" placeholder="2"></div>
    <div><label>Max reference chars per question</label><input type="text" id="s-refchars" placeholder="500"></div>
  </div>
  <div class="meta" style="margin-top:14px">
    <button class="primary" id="s-save">Save</button>
    <button id="s-close">Close</button>
    <span class="tiny" id="s-msg"></span>
  </div>
</div></div>

<div id="busy"><div class="box"><div class="spin"></div>
  <div id="busymsg">Submitting…</div>
  <div class="tiny" style="margin-top:8px">a cold model load can take a minute on this box</div>
</div></div>

<script>
const MODELS = /*__MODELS__*/null;
let staged = [], settings = null, lastDisco = [], selfEndpoint = "", localIps = [], selfPort = 0;
let refStaged = [], questionSpecText = "", questionSpecName = "", questionPreview = [], questionSpecError = "";

function $(id){return document.getElementById(id)}
function esc(s){return String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]))}
let lastProbe = [];

function renderBackendDiag(rows){
  const el = $("s-disco-diag");
  if(!el) return;
  if(!rows){ el.textContent = "probing..."; return; }
  if(!rows.length){ el.textContent = "no candidate backends answered"; return; }
  el.textContent = rows.map(function(r){
    let s = r.base + " -- " + (r.reachable
      ? (r.server + ", " + r.models.length + " model(s)"
         + (r.models.length ? ": " + r.models.slice(0,6).map(function(m){
              return m.id + (m.kind==="decision" ? " [decision]" : "")
                   + (m.vision ? " [vision]":"");}).join(", ")
              + (r.models.length>6 ? " ..." : "") : ""))
      : ("unreachable: " + (r.detail || "")));
    if(r.reachable && r.models.length){
      const mark = r.systemone === true ? "decision-capable"
                 : r.systemone === "endpoint" ? "route present, model refuses" : "absent";
      s += "\n    /v1/systemone via " + (r.models[0]||{}).id + ": " + mark
         + (r.detail ? "  (" + r.detail + ")" : "");
    }
    return s;
  }).join("\n");
}

function isSelfEndpoint(ep){
  try{
    const u = new URL(ep);
    if(u.pathname.replace(/\/+$/,"") !== "/api/process") return false;
    return (localIps||[]).includes(u.hostname) && (u.port ? +u.port : 80) === (selfPort||80);
  }catch(e){ return false }
}

/* --- status ------------------------------------------------------------ */
async function pollStatus(){
  try{
    const s = await (await fetch("/api/status")).json();
    lastDisco = s.discovered || [];
    $("st-mem").textContent = s.mem_available_gb + " GB";
    $("st-resident").textContent = s.resident ? ((s.settings && s.settings.attach) ? "attached: " + s.resident : "resident: " + s.resident)
                                              : ((s.settings && s.settings.attach) ? "backend attached: " + s.settings.attach : "no model resident");
    selfEndpoint = s.self_endpoint || ""; localIps = s.local_ips || []; selfPort = s.port;
    const dd = s.discovered || [];
    const chips = dd.slice(0, 4).map(function(d){
        return esc(d.id) + (d.vision ? "👁" : "") + (d.kind === "decision" ? " ·D" : "") + " @" + (d.base||"").replace("http://127.0.0.1:", ":");
    });
    const reason = (!dd.length && s.disco_error) ? (s.disco_error) : null;
    const scoped = (typeof s.scope === "object" && s.scope && s.scope.length) ? true : false;
    if(!dd.length && !reason && (s.uptime_s < 25 || s.probe_stale)){
        $("st-disco").textContent = scoped
          ? ("discovering " + s.scope.join(", ") + " ...")
          : "probing default backends (Ollama :11434 / llama-server :8080)...";
        return;
    }
    $("st-disco").textContent = dd.length ? ("discovered: " + chips.join(", ") + (dd.length > 4 ? " +" + (dd.length - 4) : ""))
        : reason ? ("discovery error: " + reason)
        : "no backends discovered - is Ollama running? (ollama serve, then ollama pull d3:2b)";
    lastProbe = s.probe || [];
    if(!settings){ settings = s.settings; renderConfig(); fillModal(lastDisco); }
    const diagEl = $("s-disco-diag");
    if(diagEl && diagEl.textContent.indexOf("--") !== -1 || (diagEl && diagEl.textContent.indexOf("no candidate") !== -1)){
        renderBackendDiag(lastProbe);
    }
  }catch(e){}
}
setInterval(pollStatus, 3000); pollStatus();

function renderConfig(){
  const m = MODELS[settings.model] || {};
  const ep = settings.endpoint || "";
  const at = settings.attach || "";
  const isSelf = isSelfEndpoint(ep);
  const q = settings.question || {};
  $("cfgview").innerHTML = `
    <div class="rw"><span class="k">backend</span>
      <span class="v">${at ? esc(at) : "llama-server managed here"}</span>
      ${at ? '<span class="badge warn">attached</span>' : '<span class="badge okc">local</span>'}</div>
    <div class="rw"><span class="k">endpoint</span>
      <span class="v">${esc(ep)}</span>
      ${isSelf ? '<span class="badge okc">self</span>' : '<span class="badge warn">remote</span>'}</div>
    <div class="rw"><span class="k">model</span>
      <span class="v">${esc(settings.model)}</span>
      <span class="badge">${esc(m.params||"")}</span>
      <span class="badge">${esc(m.kind||"")}</span></div>
    <div class="rw"><span class="k">question</span>
      <span class="v">${esc(q.text||"")} <span class="tiny">[${esc(q.type||"noul")}]</span></span></div>`;
  $("note").textContent = isSelf ? "" : "submit posts multipart to the remote endpoint above";
}

function renderQuestionPreview(){
  const box = $("qpreview"), st = $("qjsonstatus");
  if(!box || !st) return;
  if(!questionSpecText){
    st.textContent = "No JSON selected — using the question configured in Settings.";
    box.innerHTML = "";
    return;
  }
  if(questionSpecError){
    st.textContent = "Loaded " + questionSpecName + " — invalid";
    box.innerHTML = `<div class="ans" style="border-color:var(--bad);color:var(--bad)">${esc(questionSpecError)}</div>`;
    return;
  }
  st.textContent = "Loaded " + questionSpecName + " — " + questionPreview.length + " question(s), batched into one request";
  box.innerHTML = questionPreview.map(function(q){
    let crit = "";
    if(q.type === "choice" && q.criteria && typeof q.criteria === "object"){
      crit = `<div class="qg">options: ${esc(Object.keys(q.criteria).join(", "))}</div>`;
    } else if(q.type === "score" && Array.isArray(q.criteria)){
      crit = `<div class="qg">levels: ${esc(q.criteria.map(function(x,i){ return i + "=" + x; }).join(" | "))}</div>`;
    }
    const g = q.guidance ? `<div class="qg">guidance: ${esc(q.guidance)}</div>` : "";
    return `<div class="qcard"><div class="qh"><span class="qn">${esc(q.name)}</span>
      <span class="badge">${esc(q.type)}</span></div>
      <div class="qt">${esc(q.instructions || "")}</div>${g}${crit}</div>`;
  }).join("") || `<div class="tiny">No questions in JSON.</div>`;
}

async function loadQuestionSpecFile(file){
  questionSpecName = file.name; questionSpecText = ""; questionPreview = []; questionSpecError = "";
  try{
    questionSpecText = await file.text();
    const r = await (await fetch("/api/questions/validate", {method:"POST",
      headers:{"Content-Type":"application/json"},
      body:JSON.stringify({questions_json: questionSpecText})})).json();
    if(!r.ok) throw new Error(r.error || "invalid questions JSON");
    questionPreview = r.questions || [];
  }catch(e){
    questionPreview = []; questionSpecError = String(e.message || e);
  }
  renderQuestionPreview();
}
renderQuestionPreview();

function renderRefItems(){
  const box = $("refitems");
  if(!box) return;
  box.innerHTML = "";
  if(!refStaged.length){
    box.innerHTML = `<span class="tiny">no reference documents selected</span>`;
    return;
  }
  for(const f of refStaged){
    const el = document.createElement("div"); el.className = "item";
    el.innerHTML = `<span class="k">ref</span><span class="n" title="${esc(f.name)}">${esc(f.name)}</span>
      <button class="mini">remove</button>`;
    el.querySelector("button").onclick = ()=>{ refStaged = refStaged.filter(x=>x!==f); renderRefItems(); };
    box.appendChild(el);
  }
}
renderRefItems();

/* --- modal ------------------------------------------------------------- */
function fillModal(disco){
  if(!settings) return;
  $("s-endpoint").value = settings.endpoint || "";
  $("s-attach").value = settings.attach || "";
  $("s-backends").value = settings.backends || "";
  renderBackendDiag(lastProbe);
  let ids = Object.keys(MODELS);
  (disco||[]).forEach(function(d){ if(ids.indexOf(d.id)<0) ids.push(d.id); });
  $("s-model").innerHTML = ids.map(function(n){
      const d = (disco||[]).find(function(x){return x.id===n;});
      const tag = d ? (d.kind + (d.vision ? "+vision" : "") + " · " + d.server) : "";
      const sel = (n===settings.model) ? " selected" : "";
      const cannedParams = (MODELS[n] && MODELS[n].params) ? " — " + MODELS[n].params : "";
      return "<option value=\"" + n.replace(/"/g,"&quot;") + "\"" + sel + ">" + n + (tag ? "  ·  " + tag : cannedParams) + "</option>";
  }).join("");
  const q = settings.question || {};
  $("s-qtext").value = q.text || ""; $("s-qtype").value = q.type || "noul";
  $("s-qopts").value = q.options || ""; $("s-qlvls").value = q.levels || "";
  $("s-qguide").value = q.guidance || "";
  $("s-reftopk").value = settings.reference_top_k ?? 2;
  $("s-refchars").value = settings.reference_max_chars ?? 500;
  $("s-pdfmode").value = settings.pdf_mode || "text"; showEditors();
}
function showEditors(){
  $("s-opts-wrap").style.display = $("s-qtype").value==="choice" ? "" : "none";
  $("s-lvls-wrap").style.display = $("s-qtype").value==="score" ? "" : "none";
}
$("s-qtype").onchange = showEditors;
$("cfgbtn").onclick = ()=>{ fillModal(lastDisco); $("modal").style.display="flex"; $("s-msg").textContent=""; };
$("s-close").onclick = ()=>{ $("modal").style.display="none"; };
$("s-save").onclick = async ()=>{
  $("s-msg").textContent = "saving…"; $("s-msg").style.color = "";
  const body = { endpoint:$("s-endpoint").value.trim(), model:$("s-model").value,
    attach:$("s-attach").value.trim() || null,
    backends:$("s-backends").value.trim() || null,
    pdf_mode:$("s-pdfmode").value,
    reference_top_k:$("s-reftopk").value.trim(),
    reference_max_chars:$("s-refchars").value.trim(),
    question:{ text:$("s-qtext").value.trim(),
               type:$("s-qtype").value,
               options:$("s-qtype").value==="choice" ? $("s-qopts").value : "",
               levels:$("s-qtype").value==="score" ? $("s-qlvls").value : "",
               guidance:$("s-qguide").value.trim() } };
  try{
    const r = await (await fetch("/api/settings",{method:"POST",
      headers:{"Content-Type":"application/json"},
      body:JSON.stringify(body)})).json();
    if(!r.ok){ $("s-msg").textContent = r.error || "invalid"; $("s-msg").style.color="var(--bad)"; return }
    settings = r.settings; renderConfig();
    $("s-msg").textContent = "saved"; $("s-msg").style.color="var(--ok)";
  }catch(e){ $("s-msg").textContent = String(e); $("s-msg").style.color="var(--bad)" }
};

/* --- question JSON + reference uploads --------------------------------- */
$("qjsonfile").onchange = async e=>{
  const f = e.target.files[0]; e.target.value = "";
  if(f) await loadQuestionSpecFile(f);
};
$("qjsonclear").onclick = ()=>{
  questionSpecText = ""; questionSpecName = ""; questionPreview = []; questionSpecError = "";
  $("qjsonfile").value = ""; renderQuestionPreview();
};
$("refinp").onchange = e=>{
  for(const f of e.target.files){
    if(!refStaged.some(x=>x.name===f.name && x.size===f.size)) refStaged.push(f);
  }
  e.target.value = ""; renderRefItems();
};

/* --- staging ----------------------------------------------------------- */
$("drop").onclick = ()=>$("fileinp").click();
$("fileinp").onchange = e=>{ addFiles(e.target.files); e.target.value=""; };
for(const ev of ["dragover","dragenter"]) $("drop").addEventListener(ev, e=>{e.preventDefault();$("drop").classList.add("over")});
for(const ev of ["dragleave","drop"]) $("drop").addEventListener(ev, e=>{e.preventDefault();$("drop").classList.remove("over")});
$("drop").addEventListener("drop", e=>addFiles(e.dataTransfer.files));
window.addEventListener("dragover", e=>e.preventDefault());
window.addEventListener("drop", e=>e.preventDefault());

function addFiles(list){
  for(const f of list){
    if([...staged].some(s=>s.name===f.name && s.size===f.size)) continue;
    staged.push(f);
  }
  renderItems();
}
function renderItems(){
  const box = $("items"); box.innerHTML = "";
  if(!staged.length){ box.innerHTML = `<span class="tiny">nothing staged — files ride the next submit as multipart parts</span>`; return }
  const head = document.createElement("div");
  head.style.cssText = "display:flex;align-items:center;justify-content:space-between";
  head.innerHTML = `<span class="tiny">${staged.length} file(s) staged</span>
    <button class="mini" id="clearbtn" title="remove all staged files">Clear</button>`;
  head.querySelector("#clearbtn").onclick = ()=>{ staged = []; renderItems(); };
  box.appendChild(head);
  for(const f of staged){
    const el = document.createElement("div"); el.className="item";
    const kb = f.size>1048576 ? (f.size/1048576).toFixed(1)+" MB" : Math.max(1,Math.round(f.size/1024))+" KB";
    el.innerHTML = `<span class="k">${esc((f.name.split(".").pop()||"?").slice(0,5))}</span>
      <span class="n" title="${esc(f.name)}">${esc(f.name)}</span><span class="s">${kb}</span>
      <button class="mini">remove</button>`;
    el.querySelector("button").onclick = ()=>{ staged = staged.filter(x=>x!==f); renderItems(); };
    box.appendChild(el);
  }
}
renderItems();

/* --- submit ------------------------------------------------------------ */
$("submitbtn").onclick = async ()=>{
  err("");
  if(!staged.length && !$("paste").value.trim()){ err("nothing to submit: drop files or paste text"); return }
  if(questionSpecText && questionSpecError){ err("questions JSON is invalid: " + questionSpecError); return }
  const fd = new FormData();
  for(const f of staged) fd.append("file", f, f.name);
  if($("paste").value.trim()) fd.append("text", $("paste").value.trim());
  fd.append("pdf_mode", $("pdfmode").value);
  if(questionSpecText) fd.append("questions_json", questionSpecText);
  for(const f of refStaged) fd.append("reference", f, f.name);
  asking(true, !isSelfEndpoint(settings.endpoint||"")
      ? `POSTing ${staged.length} file(s) to ${settings.endpoint}…` : "Processing…");
  const t0 = performance.now();
  try{
    const r = await fetch("/api/submit",{method:"POST",body:fd,signal:AbortSignal.timeout(20*60*1000)});
    const d = await r.json();
    if(d.ok===false && d.error) err(d.error);
    else render(d,(performance.now()-t0)/1000);
  }catch(e){
    const msg = String(e.name==="TimeoutError" ? "timed out" : e);
    err(msg + " — POST target: " + (settings.endpoint||"") +
        " unreachable from this browser. Settings → API endpoint should be this app's own /api/process (default) or a reachable relay URL; and reload the page if the app was rebound.");
  }finally{ asking(false); pollStatus(); }
};
function asking(on,msg){ $("busymsg").textContent=msg||"Submitting…"; $("busy").style.display=on?"flex":"none";
  $("submitbtn").disabled=on }

/* --- results ----------------------------------------------------------- */
function bar(label,p,best){
  const w = Math.max(1,Math.round((p??0)*100));
  return `<div class="bar${best?" best":""}"><span class="lbl">${esc(label)}</span>
    <div class="t"><div class="f" style="width:${w}%"></div></div>
    <span class="p">${(p??0).toFixed(2)}</span></div>`;
}
function answerHtml(qname, a, qdef, ref){
  let inner = "";
  if(qdef && qdef.instructions)
    inner += `<div class="tiny" style="margin-bottom:6px;white-space:pre-wrap">${esc(qdef.instructions)}</div>`;
  inner += `<div class="qh"><span class="qn">${esc(qname)}</span>`;
  if(a.type==="noul"){
    const txt = a.answer===true ? "yes" : (a.answer===false ? "no" : "–");
    const cls = a.answer===true ? "yes" : (a.answer===false ? "no" : "");
    inner += `<span class="abig ${cls}">${txt}</span><span class="qn">${a.prob_true!=null?("P(yes)="+a.prob_true.toFixed(3)):""}</span></div>`;
    inner += `<div class="bars">${bar("yes",a.prob_true,a.answer===true)}${bar("no",a.prob_true==null?null:1-a.prob_true,a.answer===false)}</div>`;
  } else if(a.type==="choice"){
    inner += `<span class="abig">${esc(a.answer??"–")}</span><span class="qn">${a.confidence!=null?("conf="+a.confidence.toFixed(2)):""}</span></div>`;
    inner += `<div class="bars">` + Object.entries(a.probabilities||{}).sort((x,y)=>y[1]-x[1])
      .map(([o,p])=>bar(o,p,String(o)===String(a.answer))).join("") + `</div>`;
  } else if(a.type==="score"){
    const lv = a.legend?.[a.answer] ?? "";
    inner += `<span class="abig">${a.answer??"–"}</span><span class="qn">${esc(typeof lv==="string"?lv:JSON.stringify(lv))}</span></div>`;
    inner += `<div class="bars">` + Object.entries(a.probabilities||{}).sort((x,y)=>y[1]-x[1])
      .map(([o,p])=>bar(o,p,false)).join("") + `</div>`;
  }
  if(ref && Array.isArray(ref.chunks) && ref.chunks.length){
    const ids = ref.chunks.map(c=>c.id).join(", ");
    inner += `<div class="meta"><span class="badge">refs: ${esc(ids)}</span><span>${ref.injected_chars} chars</span></div>`;
  }
  if(a.parse) inner += `<div class="meta"><span class="badge ${a.parse==="missing"?"bad":""}">control parse: ${esc(a.parse)}</span></div>`;
  return inner;
}

function render(d,wall){
  const box = $("results"); box.innerHTML = "";
  const isRelay = d.via === "relay";
  const head = document.createElement("div"); head.className = "meta";
  head.innerHTML = isRelay
    ? `<span class="badge">${esc(d.endpoint)}</span>
       <span class="badge ${d.http_status<400?"okc":"bad"}">HTTP ${d.http_status}</span>
       <span class="badge">relay ${(wall).toFixed(1)} s</span>`
    : `<span class="badge">${esc(d.model)}</span><span class="badge">${d.ms} ms (ask)</span>
       <span class="badge">wall ${wall.toFixed(1)} s</span>
       <span class="badge">${d.reused ? "warm server reused" : "cold start"}</span>`+
      (d.retried_after_server_error ? '<span class="badge warn">recovered after server retry</span>' : "")+
      (d.recovered_by_server_restart ? '<span class="badge warn">recovered by model restart</span>' : "");
  box.appendChild(head);

  const payload = isRelay ? d.parsed : d;
  if(!isRelay && payload && payload.answers){
    const notes = payload.content_notes||{}; let nn = [];
    if(notes.state_chars) nn.push(`state ${notes.state_chars} chars`);
    if(notes.n_images) nn.push(notes.n_images+" image(s)");
    if(notes.pages_rendered) nn.push(notes.pages_rendered+" PDF page(s) rendered");
    if(notes.truncated) nn.push('<span class="badge warn">state truncated to cap</span>');
    if(nn.length){ const m=document.createElement("div"); m.className="meta"; m.innerHTML=nn.join(" "); box.appendChild(m) }
    if(payload.reference_files && payload.reference_files.length){
      const m = document.createElement("div"); m.className = "meta";
      m.innerHTML = `<span class="badge">reference docs: ${esc(payload.reference_files.join(", "))}</span>`;
      box.appendChild(m);
    }
    const qdefs = payload.questions || {}, refUsed = payload.references_used || {};
    for(const [qname,a] of Object.entries(payload.answers)){
      const el = document.createElement("div"); el.className="ans";
      el.innerHTML = answerHtml(qname, a, qdefs[qname], refUsed[qname]);
      box.appendChild(el);
    }
    const u = payload.usage||{}; const tail=document.createElement("div"); tail.className="meta";
    tail.innerHTML = `<span>in ${u.input_tokens??"?"} · out ${u.output_tokens??"?"} tok</span>`;
    box.appendChild(tail);
  } else if(isRelay && d.parsed && d.parsed.answers){
    /* a relayed reply shaped like our own process responses renders as answers */
    const p = d.parsed, qdefs = p.questions || {}, refUsed = p.references_used || {};
    if(p.reference_files && p.reference_files.length){
      const m = document.createElement("div"); m.className = "meta";
      m.innerHTML = `<span class="badge">reference docs: ${esc(p.reference_files.join(", "))}</span>`;
      box.appendChild(m);
    }
    for(const [qname,a] of Object.entries(p.answers)){
      const el = document.createElement("div"); el.className="ans";
      el.innerHTML = answerHtml(qname, a, qdefs[qname], refUsed[qname]);
      box.appendChild(el);
    }
  } else {
    const text = isRelay ? (d.body || "(empty response)") : JSON.stringify(d, null, 1);
    const el = document.createElement("div"); el.className="ans";
    el.innerHTML = `<pre class="raw">${esc(text)}</pre>`;
    box.appendChild(el);
  }
}

/* --- chrome ------------------------------------------------------------ */
$("stopbtn").onclick = async ()=>{ asking(true,"Stopping resident model…");
  const r = await fetch("/api/stop",{method:"POST"}).then(r=>r.json()).catch(e=>({ok:false,error:String(e)}));
  asking(false); if(!r.ok) err(r.error); pollStatus();
  if(r.ok){ settings = r.status.settings; renderConfig(); } };
function err(m){const e=$("err");if(!m){e.style.display="none";e.textContent="";return}e.style.display="block";e.textContent=m}
</script>
</body></html>
"""

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0].strip())
    ap.add_argument("--port", type=int, default=9856)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--models-dir", default=DEFAULT_MODELS_DIR)
    ap.add_argument("--llama-server", default=None)
    ap.add_argument("--server", metavar="[MODEL@]URL", default=None,
                    help="attach to an ALREADY-RUNNING llama-server instead of starting one: "
                         "e.g. 'd1-2B@gpu-box:8080' or a bare 'http://gpu-box:8080' (model then "
                         "stays as configured in settings). Persisted to settings as 'attach'"
                         "+ 'model'; pass an empty string to clear a saved attach. Mutually "
                         "exclusive with --llama-server.")
    args = ap.parse_args()

    if args.server and args.llama_server:
        raise SystemExit("--server and --llama-server are opposite sides of the same choice; give one only")

    global MODELS_DIR, SELF_ENDPOINT, BIND_HOST, ARGS, BOOT_AT
    BOOT_AT = time.time()
    MODELS_DIR = args.models_dir
    ARGS, BIND_HOST = args, args.host
    if args.llama_server:
        from dqa_common import get_llama_server
        get_llama_server(args.llama_server)
    # with 0.0.0.0 the app answers on every interface; the SELF endpoint for
    # settings/relay decisions uses the primary routed address for readability
    display_host = primary_address() if args.host in ("0.0.0.0", "::") else args.host
    SELF_ENDPOINT = f"http://{display_host}:{args.port}/api/process"

    APP_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    PAGES_DIR.mkdir(parents=True, exist_ok=True)
    load_settings()

    prows = backend_probe_rows(block=True)
    if prows:
        for row in prows:
            state = (row["server"] + ", " + str(len(row["models"])) + " model(s)") if row["reachable"] \
                else "unreachable"
            decision_ids = [m["id"] for m in row["models"] if m["kind"] == "decision"]
            print(f"[webui2] backend {row['base']}: {state}"
                  + (f" (decision-capable) models: " + ", ".join(
                      m["id"] + " [" + m["kind"] + "]" for m in row["models"][:6])
                     if row["reachable"] and row["models"] else "")
                  + (f"  /v1/systemone: {row['systemone']} "
                     f"({(row.get('detail') or '')[:80]})" if row["reachable"] and row["models"] else ""))
            if row["reachable"] and not decision_ids:
                print("[webui2]   ^ reachable, but no decision-capable models there; pull one "
                      "(ollama pull d3:2b / tev1 / nimble / clef-flash) - Liquid d1 entries on "
                      "Ollama are MLX/Apple-silicon only; on NVIDIA/Windows hosts the same "
                      "weights run via llama.cpp GGUFs (fetch.sh + this attach flow)")
    else:
        print("[webui2] no backend candidates reachable - 'no backends discovered' is then "
              "accurate; check the URL/port, or set 'Discovery backends' in the settings")
    if args.server is not None:
        arg = args.server.strip()
        if not arg:
            save_settings({"attach": None})
            print("[webui2] --server '': attach cleared in settings (local management again)")
        else:
            url, model_override = arg, None
            head, sep, rest = arg.partition("@")
            if sep and "://" not in head:  # MODEL@URL form: also pin the model
                model_override, url = head, rest
                if model_override not in MODELS:
                    raise SystemExit(f"--server {url}: unknown model {model_override!r}; "
                                     f"known: {', '.join(MODELS)}")
            new = {"attach": normalize_server_url(url)}
            if model_override:
                new["model"] = model_override
            # persisted on purpose: the UI's own Save overwrites it from then on,
            # and a deliberate CLI choice should not evaporate at first reload
            be = discover_backend(new["attach"])
            if model_override is None and be and be.get("models"):
                dec = [d for d in be["models"] if d["kind"] == "decision"]
                if dec and SETTINGS.get("model") not in [d["id"] for d in be["models"]]:
                    steering = sorted(dec, key=lambda d: not d.get("vision"))[0]
                    new["model"] = steering["id"]
                    # the canned default (d1-3B) is not served there; the ollama
                    # library model ids differ from the canned registry names
                    print(f"[webui2] --server: {be['server']} backend serves "
                          f"{', '.join(d['id'] + ('*decision' if d['kind'] == 'decision' else '') for d in be['models'][:6])}; "
                          f"model steered to {new['model']} (decision-capable, saved in settings)")
            save_settings(new)
            print(f"[webui2] --server: backend {new['attach']}"
                  + (f", model {new['model']}" if model_override else "")
                  + " (persisted to settings.json)")

    try:
        sys.stdout.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):
        pass

    if not pillow_available():
        print("[webui2] DEPENDENCY MISSING: Pillow. Text-only questions work, but image "
              "uploads and PDF page rendering will answer with an error until you install it:")
        print("[webui2]     py -m pip install pillow")
        print("[webui2] (restart this app afterwards; nothing else is needed)")
    missing_tools = pdf_tools_missing()
    if missing_tools:
        print(f"[webui2] DEPENDENCY MISSING: poppler ({' and '.join(missing_tools)}). PDF uploads of "
              "new documents will answer with an error until installed:")
        print("[webui2]     Linux: sudo apt install poppler-utils  |  macOS: brew install poppler  |  "
              "Windows: scoop install poppler (bin/ on PATH)")
        print("[webui2] text, .docx and image questions are unaffected.")
    route = pdf_stack()
    if route is None:
        print("[webui2] DEPENDENCY MISSING: no PDF route (pip path:  py -m pip install pypdfium2  "
              "or install poppler: Linux apt poppler-utils / macOS brew / Windows scoop). "
              "PDF uploads will error; text, .docx and images are unaffected.")
    else:
        print(f"[webui2] PDF route: {route}"
              + (" (poppler preferred; pip path: pypdfium2)" if route == "poppler" else ""))
    import atexit
    atexit.register(stop_all)
    adopt_live_server()

    # the boot banner answers "why does the UI see nothing?" before the user
    # has to open anything: every candidate backend probed, verdict attached
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True

    def _refresh_loop():
        while True:
            time.sleep(10)
            try:
                backend_probe_rows_blocking()
            except Exception as e:
                print(f"[webui2] refresh loop: {e.__class__.__name__}: {e}")

    threading.Thread(target=_refresh_loop, daemon=True).start()
    urls = " · ".join(f"http://{a}:{args.port}" for a in
                      sorted(local_addresses() - {"localhost"}, key=lambda x: (x == "127.0.0.1", x)))
    print(f"[webui2] serving {urls}  (endpoint: {SELF_ENDPOINT}; "
          "Ctrl-C stops it and any llama-server this session started)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


MODELS_DIR = DEFAULT_MODELS_DIR

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except SystemExit:
        raise  # argparse/usage errors print themselves; just make them loud
    except Exception:
        # Windows consoles close on the traceback, which turns "fails silently"
        # into a mode of operation; pause so the reason is readable
        import traceback
        traceback.print_exc()
        try:
            input("\n[webui2] press Enter to close")
        except (EOFError, KeyboardInterrupt):
            pass
        sys.exit(1)
