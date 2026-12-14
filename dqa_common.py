#!/usr/bin/env python3
"""Shared plumbing for the decision-fileqa experiment.

WHAT IS BEING COMPARED. Native decision models that answer typed questions
(``noul`` / ``choice`` / ``score``) about a state in one forward pass with zero
output tokens, versus a generative model of similar visual competence asked the
same questions as free text that is parsed back into the same schema. The
decision side uses llama.cpp's TypeSafe-compatible ``/v1/systemone`` endpoint;
the generative side uses ordinary ``/v1/chat/completions`` with the questions
rendered into a strict-JSON instruction. Both faces of the experiment are served
by the same llama-server binary, so architecture is not a variable that changes
under the runtime -- the models are.

WHY ONE PROCESS AT A TIME. Unified-memory machines (e.g. an NVIDIA GB10
DGX Spark box) share one memory pool; four resident servers
compete with every other GPU workload on the box for it, and the failure mode of
over-allocating such a machine is worse than a clean OOM: the driver can wedge
the whole box rather than returning one allocation failure. Each model pass starts the server it
needs, runs every item, and stops it, unless a server with the same model is
already answering on its registry port, in which case the pass reuses it.

WHY A FIXED PORT PER MODEL. Repeatability over cleverness: the registry port is
part of the experiment's published contract, a rerun answers the same question
into the same place, and a stale-but-matching server on that port is a feature
(warm model) rather than a bug. Anything else is recorded as an error in the run
sidecar instead of silently switching ports.

WHAT IS WRITTEN. One result JSON per (task, model) under results/, plus one
append-only JSONL line per (task, model, file) one sidecar per run: request, load, timings, answers, the versions that matter.
"""

import atexit, base64, contextlib, io, json, os, shutil, signal, socket, statistics, subprocess, sys, time, urllib.request, urllib.error
from pathlib import Path

REPO = Path(__file__).resolve().parent
RESULT_DIR = REPO / "results"
SAMPLES_DIR = REPO / "samples"
DEFAULT_LLAMA_SERVER = shutil.which("llama-server")  # or export DQA_LLAMA_SERVER=<path>
DEFAULT_MODELS_DIR = os.path.expanduser("~/models/decision-fileqa")
LLAMA_SERVER_BIN = None  # resolved in get_llama_server()

# --- models -----------------------------------------------------------------
# Ports live in the 98xx range, away from the 808x/81xx band most other
# services on a box tend to occupy, and from the 9931 the llama.cpp docs use
# for curl snippets nobody ever runs for real.
MODELS = {
    "d1-3B": dict(
        repo="LiquidAI/d1-3B-GGUF", model="d1-3B-Q8_0.gguf", mmproj="mmproj-d1-3B-F16.gguf",
        port=9831, decision_type="lfm2-d1", kind="decision",
        origin="Liquid AI", params="3.1B", released="2026-10",
        ngl=99, ctx=8192, batch=1024, ubatch=1024, jinja=False),
    "d1-2B": dict(
        repo="LiquidAI/d1-2B-GGUF", model="d1-2B-Q8_0.gguf", mmproj="mmproj-d1-2B-F16.gguf",
        port=9835, decision_type="lfm3-d1", kind="decision",
        origin="Liquid AI (LFM3 generation)", params="1.92B", released="2026-10-27",
        # lfm3-d1 evaluates its whole prompt in one batch (llama.cpp README), so
        # batch/ubatch are sized for the largest state this experiment sends
        # (pdf text at --max-chars 12000 is a few thousand tokens plus questions)
        ngl=99, ctx=16384, batch=16384, ubatch=16384, jinja=False),
    "d1-omni-600M": dict(
        repo="LiquidAI/d1-omni-600M-GGUF", model="d1-omni-600M-F16.gguf", mmproj="mmproj-d1-omni-600M-F16.gguf",
        port=9832, decision_type="lfm2-d1-omni", kind="decision",
        origin="Liquid AI", params="0.59B", released="2026-10 (early research release)",
        ngl=99, ctx=16384, batch=2048, ubatch=4096, jinja=False),
    "t-decision-1.4b": dict(
        repo="zaharinea/T-Decision-1-4B-SystemOne-GGUF",
        model="T-Decision-1-4B-SystemOne-Q4_K_M.gguf", mmproj="mmproj-T-Decision-1-4B-BF16.gguf",
        port=9833, decision_type="pplx-decider", kind="decision",
        origin="t-tech (T-Bank), GGUF by zaharinea", params="4.2B", released="2026-12",
        ngl=99, ctx=16384, batch=4096, ubatch=4096, jinja=False,
        # build bug 2026-12-12: any multi-question request over an IMAGE state
        # trips GGML_ASSERT(n_tokens_shared == 0) in server-context.cpp:4765
        # (single-question image requests and multi-question text states are
        # fine). The image path below splits questions to dodge it, at N
        # requests per image instead of one.
        img_one_question_per_request=True),
    "gemma4-e4b": dict(
        repo="ggml-org/gemma-4-E4B-it-GGUF", model="gemma-4-E4B-it-Q8_0.gguf",
        mmproj="mmproj-gemma-4-E4B-it-BF16.gguf",
        port=9834, decision_type=None, kind="generative",
        origin="Google DeepMind via ggml-org", params="4.5B (effective)", released="2026-04",
        ngl=99, ctx=16384, batch=2048, ubatch=512, jinja=True),
}
DEFAULT_MODEL_ORDER = "d1-3B,d1-2B,d1-omni-600M,t-decision-1.4b,gemma4-e4b"


def get_llama_server(explicit=None):
    """Resolve the llama-server binary: the --llama-server argument wins, then
    $DQA_LLAMA_SERVER, then a `llama-server` on PATH. Only ever consulted on
    the local path; --server attach mode runs without any binary at all."""
    global LLAMA_SERVER_BIN
    chosen = explicit or os.environ.get("DQA_LLAMA_SERVER") or DEFAULT_LLAMA_SERVER
    if not chosen:
        raise SystemExit("no llama-server found: put it on PATH or export DQA_LLAMA_SERVER, "
                         "or use --server to attach to a running one")
    LLAMA_SERVER_BIN = Path(chosen)
    if not LLAMA_SERVER_BIN.exists():
        raise SystemExit(f"llama-server not found at {LLAMA_SERVER_BIN}; pass --llama-server "
                         f"or export DQA_LLAMA_SERVER")
    return LLAMA_SERVER_BIN


def llama_server_version():
    try:
        out = subprocess.run([str(LLAMA_SERVER_BIN), "--version"], capture_output=True, text=True, timeout=20)
        return (out.stdout + out.stderr).strip().splitlines()[0].strip()
    except Exception as e:  # record it, do not fail the run for a missing banner
        return f"unknown ({e.__class__.__name__})"


# --- memory -----------------------------------------------------------------
def free_gb():
    """MemAvailable; on unified memory this is what both CPU and GPU draw from."""
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024 ** 2
    return float("inf")


def preflight_gb(needed_gb, label):
    have = free_gb()
    if have < needed_gb * 1.2:  # generous margin; the cost of getting this wrong over-allocates the driver
        print(f"!! MemAvailable {have:.1f} GB is tight for {label} (~{needed_gb:.1f} GB). "
              f"Stop other services first or run with fewer --models.", file=sys.stderr)


# --- server lifecycle ---------------------------------------------------------
def normalize_server_url(url):
    """--server accepts bare `host:port` because that is what one copies out of
    a `ps` line; the scheme and trailing slash are not the user's problem."""
    url = url.strip()
    if "://" not in url:
        url = "http://" + url
    return url.rstrip("/")


def parse_attachment(server_arg, models):
    """Resolve --server="[NAME@]URL" to (model_name, base_url) or None.

    The NAME@ prefix selects whose SPEC the attached server is graded against
    (question shapes, image-state handling, ground truth); without one, --models
    must name exactly one model. The URL says where to connect and nothing
    else: nothing is started, stopped or loaded there."""
    if not server_arg:
        return None
    url, name = server_arg, None
    head, sep, rest = server_arg.partition("@")
    if sep and "://" not in head:
        name, url = head, rest
    if name is not None and name not in MODELS:
        raise SystemExit(f"--server NAME@...: unknown model name {name!r}; known: {', '.join(MODELS)}")
    if name is None:
        if len(models) != 1:
            raise SystemExit(f"--server without a NAME@ prefix needs exactly one --models "
                             f"entry (got: {', '.join(models)}); pass "
                             f"--server {models[0]}@{server_arg} to be explicit")
        name = models[0]
    if set(models) != {name}:
        raise SystemExit(f"--server {name}@...: restrict --models to {name!r}. The attached server "
                         "serves one model; other names would only mislabel the results.")
    return name, normalize_server_url(url)


class Server:
    """One llama-server for one model. Reuses a live matching server on the port."""

    def __init__(self, model_name, models_dir, llama_server=None, fresh=False, server_url=None):
        self.name = model_name
        self.spec = MODELS[model_name]
        self.dir = Path(models_dir)
        self.proc = None
        self.started_us = 0.0
        self.owns = False  # True only when this process actually started llama-server
        self.attached = False  # True only for --server backends (never stopped by us)
        self.modalities, self.reused = [], False
        self.loaded_id = None
        self.weight_gb = None
        if server_url:
            self.port = 0
            self.base = server_url
            self._attach()
            return
        get_llama_server(llama_server)
        self.port = self.spec["port"]
        self.base = f"http://127.0.0.1:{self.port}"
        self._existing_is_matching()
        if self.reused:
            print(f"[serve] reusing live {model_name} on :{self.port} "
                  f"modalities={self.modalities}")
            if fresh:
                print("[serve] --fresh given but server matches; leaving it alone "
                      "(a matching server is warm, not stale)")
            return
        if self._port_open():
            raise SystemExit(f"port {self.port} is busy but is not serving {model_name}; "
                             f"stop whatever answers there (registry port is fixed) or stop "
                             f"the stale process holding it")
        self._start()

    def _expected_stem(self):
        """The model id a llama-server reports for this spec, modulo its quant
        suffix: d1-2B-Q8_0.gguf -> d1-2B, gemma-4-E4B-it-Q8_0.gguf -> gemma-4-E4B-it."""
        import re
        return re.sub(r"-(Q[0-9](?:_(?:0|K_[MSU]))?|F16|BF16|F32)$", "", Path(self.spec["model"]).stem)

    def _attach(self):
        """Adopt an already-running server as this model's backend. Nothing is
        spawned and no local llama.cpp checkout is needed; the spec is graded
        against the server's own metadata, and anything it disagrees with is
        either a loud error (wrong kind, wrong model family — results labeled
        after the wrong weights carry no value) or a recorded fact."""
        self.reused = True
        self.attached = True
        if not self._ready():
            if not self._http(f"{self.base}/v1/models", timeout=15):
                raise SystemExit(f"--server {self.base} is not answering: /health and /v1/models "
                                 "both failed. Check the URL and whether the server is up.")
            print(f"[serve] attached {self.name} -> {self.base} (no /health; older server build)")
        info = self._arch()
        self.modalities = info.get("output_modalities") or []
        self.loaded_id = self._loaded_id()
        kind = self.spec["kind"]
        if self.modalities:
            wanted = "decisions" if kind == "decision" else "text"
            if wanted not in self.modalities:
                raise SystemExit(f"{self.base} serves output_modalities={self.modalities}, but the "
                                 f"'{self.name}' spec is a {kind} model; point --server at a matching "
                                 "server or fix the NAME@ prefix")
        else:
            print(f"[serve] {self.base} carries no architecture metadata; trusting its model id")
        if self.loaded_id and self._expected_stem() not in self.loaded_id:
            raise SystemExit(f"--server {self.base} is serving {self.loaded_id!r}, but the "
                             f"'{self.name}' spec is {self.spec['model']!r}. Attaching would label "
                             "results after the wrong weights; fix the NAME@ prefix or --models.")
        print(f"[serve] attached {self.name} -> {self.base}"
              + (f" (id={self.loaded_id}, modalities={self.modalities})" if self.loaded_id else ""))

    def _http(self, url, timeout=30):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except Exception:
            return None

    def _port_open(self):
        with contextlib.closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
            s.settimeout(0.4)
            return s.connect_ex(("127.0.0.1", self.port)) == 0

    def _loaded_id(self):
        d = self._http(f"{self.base}/v1/models", timeout=10)
        try:
            return d["data"][0]["id"]
        except Exception:
            return None

    def _arch(self):
        """GET /v1/models carries the architecture object; decisions is what we need."""
        d = self._http(f"{self.base}/v1/models", timeout=10)
        try:
            return d["data"][0].get("architecture") or {}
        except Exception:
            return {}

    def _existing_is_matching(self):
        if not self._port_open():
            return False
        info = self._arch()
        mods = info.get("output_modalities") or []
        model_id = self._loaded_id()
        # Match on the loaded model id when the build exposes it, so a server
        # started for another experiment's weights on the same port is rejected.
        expect = self.spec["model"].removesuffix(".gguf")
        matches = (bool(info) or bool(model_id)) and (
            expect in str(model_id) or not model_id)
        if not matches:
            return False
        self.reused = True
        self.modalities = mods
        return True

    def _weights(self):
        mpath = self.dir / self.spec["model"]
        if not mpath.exists():
            raise SystemExit(f"{mpath} missing. Run fetch.sh first (downloads into {self.dir}), "
                             f"or point --models-dir elsewhere.")
        mmproj = self.dir / self.spec["mmproj"]
        if not mmproj.exists():
            raise SystemExit(f"--mmproj file missing: {mmproj} (images need the projector; fetch.sh gets it)")
        return mpath, mmproj

    def _ready(self):
        """llama-server answers /health with 200 only after the weights (and the
        mmproj) are resident; /v1/models can exist earlier on some builds."""
        try:
            with urllib.request.urlopen(f"{self.base}/health", timeout=10) as r:
                return r.status == 200
        except urllib.error.HTTPError as e:
            return e.code != 503
        except Exception:
            return False

    def _start(self):
        mpath, mmproj = self._weights()
        s = self.spec
        needed = (mpath.stat().st_size + mmproj.stat().st_size) / 1024 ** 3
        preflight_gb(needed, self.name)
        cmd = [
            str(LLAMA_SERVER_BIN),
            "-m", str(mpath), "--mmproj", str(mmproj),
            "--port", str(self.port), "-ngl", str(s["ngl"]),
            "-c", str(s["ctx"]), "-b", str(s["batch"]), "-ub", str(s["ubatch"]),
            "--cache-ram", "0",
            "--no-webui",
        ]
        if s["jinja"]:
            cmd.append("--jinja")
        print(f"[serve] starting {self.name}: {' '.join(cmd)}")
        assert self.proc is None  # one instance, one life
        t0 = time.time()
        log_path = RESULT_DIR / f"serve-{self.name}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._logf = open(log_path, "a")
        self._logf.write(f"\n==== {time.strftime('%a %T')} ====\n")
        self._logf.flush()
        self.proc = subprocess.Popen(cmd, stdout=self._logf, stderr=subprocess.STDOUT)
        self.owns = True
        atexit.register(self.stop)
        deadline = t0 + 300  # cold GB10 page cache can make the first load slow
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise SystemExit(f"llama-server for {self.name} exited (rc={self.proc.returncode}); "
                                 f"see {log_path}")
            if self._ready():
                break
            time.sleep(0.5)
        if not self._ready():
            raise SystemExit(f"llama-server for {self.name} never became ready; see {log_path}")
        info = self._arch()
        self.modalities = info.get("output_modalities") or []
        if self.spec["kind"] == "decision" and "decisions" not in self.modalities:
            raise SystemExit(f"server at :{self.port} reports output_modalities={self.modalities}; this build "
                             f"does not know the {self.spec['decision_type']} decision type (needs llama.cpp "
                             f"with server-decision.cpp). Rebuild the same tree with the decision backend.")
        if self.spec["kind"] == "generative" and self.modalities and "text" not in self.modalities:
            raise SystemExit(f"server at :{self.port} reports output_modalities={self.modalities}; expected text.")
        self.started_us = time.time() - t0
        self.weight_gb = needed
        self.loaded_id = self._loaded_id()
        print(f"[serve] ready {self.name} in {self.started_us:.1f}s modalities={self.modalities}")

    def stop(self):
        if getattr(self, "_stopped", False) or not self.owns:
            return
        self._stopped = True
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.send_signal(signal.SIGKILL)
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            self._logf.close()
            print(f"[serve] stopped {self.name} on :{self.port}")


@contextlib.contextmanager
def serving(model_name, models_dir, llama_server=None, keep=False, server_url=None):
    """Start (or attach to) the backend for a pass, run the body, stop it --
    unless --keep or the backend was attached. An attached server belongs to
    whoever manages it; stopping is not ours to do."""
    srv = Server(model_name, models_dir, llama_server, server_url=server_url)
    try:
        metadata = env_metadata(srv)
        yield srv, metadata
    finally:
        if keep:
            atexit.unregister(srv.stop)
            print(f"[serve] --keep: {model_name} left running on :{srv.port} "
                  f"(pid {srv.proc.pid if srv.proc else 'n/a'})")
        else:
            srv.stop()


def env_metadata(srv):
    meta = {
        "server_url": srv.base,
        "modalities": getattr(srv, "modalities", []),
        "remote_model_id": srv.loaded_id,
        "weight_gb": round(srv.weight_gb, 2) if srv.weight_gb else None,
        "load_seconds": round(getattr(srv, "started_us", 0.0), 1) if getattr(srv, "owns", False) else None,
        "attached_external": not getattr(srv, "owns", False),
        "reused_live_server": srv.reused,
    }
    if getattr(srv, "owns", False):
        meta["llama_server"] = llama_server_version()
        meta["llama_server_bin"] = str(LLAMA_SERVER_BIN)
    return meta


# --- encode helpers -----------------------------------------------------------
def encode_image(img, max_side, quality=88):
    """PIL image -> jpeg data URL. The systemone and chat APIs both take images
    as base64 data URLs; jpeg because png of rendered PDF pages is 10x the bytes
    for no benefit at decision-question sizes."""
    buf = io.BytesIO()
    im = img.convert("RGB")
    if max(img.size) > max_side:
        from PIL import Image
        try:
            resample = Image.Resampling.LANCZOS
        except AttributeError:  # Pillow < 9.1: flat constant
            resample = Image.LANCZOS
        im.thumbnail((max_side, max_side), resample)
    im.save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/jpeg;base64,{b64}"


def import_pil():
    try:
        from PIL import Image
    except ImportError:
        raise SystemExit("this script needs Pillow (pip install pillow)")
    return Image


# --- the two API faces ----------------------------------------------------------
QUESTION_TYPES = ("noul", "choice", "score")


def sanitize_question(q, name, where):
    """Keep only the fields the /v1/systemone wire schema defines, validated
    loudly rather than discovered by a 400 from a spinning-down server. The
    extra keys a spec may carry (expected, comments) never reach the wire."""
    if not isinstance(q, dict):
        raise SystemExit(f"{where}: question {name!r} must be an object")
    t = q.get("type")
    if t not in QUESTION_TYPES:
        raise SystemExit(f"{where}: {name!r} has type={t!r}; expected one of {', '.join(QUESTION_TYPES)}")
    ins = q.get("instructions")
    if not isinstance(ins, str) or not ins.strip():
        raise SystemExit(f"{where}: {name!r} needs a non-empty string \"instructions\"")
    crit = q.get("criteria")
    if t == "choice":
        if not isinstance(crit, dict) or not crit:
            raise SystemExit(f"{where}: choice {name!r} needs \"criteria\" as an object of "
                             f"options, e.g. {{\"yes\": \"what yes means\"}}")
        crit = dict(crit)
        for k, v in crit.items():
            if v is not None and not isinstance(v, str):
                raise SystemExit(f"{where}: option {k!r} of {name!r}: descriptions must be strings or null")
    elif t == "score":
        if not isinstance(crit, list) or not (2 <= len(crit) <= 10):
            raise SystemExit(f"{where}: score {name!r} needs \"criteria\" as 2 to 10 level "
                             "descriptions, lowest level first")
    else:  # noul
        if crit is not None and not (isinstance(crit, dict) and set(crit) <= {"true", "false"}):
            raise SystemExit(f"{where}: noul {name!r} criteria may be omitted or "
                             '{"true": "...", "false": "..."}')
    if crit is not None and len(crit) > 255:
        raise SystemExit(f"{where}: {name!r} has {len(crit)} options; the models cap at 255 (openjev is lower)")
    return {"type": t, "instructions": ins, "criteria": crit}


def validate_questions(qset, where):
    if not isinstance(qset, dict) or not qset:
        raise SystemExit(f"{where}: a question set must be a non-empty object of "
                         f'name -> {{"type", "instructions", "criteria"}}')
    return {name: sanitize_question(q, name, where) for name, q in qset.items()}


def load_question_spec(spec_path, files, aliases=None):
    """Turn --questions JSON into {str(file): {"questions": qset, "expected": {...}|None}}
    aligned with `files`.

    TWO SHAPES, told apart by the keys:

      1. UNIFORM -- a plain question set, the same questions for every file:

         {
           "has_text":  {"type": "noul", "instructions": "Does the image contain lettering?"},
           "subject":   {"type": "choice", "instructions": "What is the subject?",
                         "criteria": {"people": "People together", "object": "A single object"}},
           "brightness":{"type": "score", "instructions": "How bright is it?",
                         "criteria": ["dark", "dim", "balanced", "bright"]}
         }

      2. PER-FILE -- rules with "default", matched by full path then basename.
         Each rule is either {"questions": {...}, "expected": {name: answer}}
         (expected answers become the ✓/✗ marks in RESULTS.md) or a shorthand
         that is itself a plain question set:

         {
           "default": {"questions": {"red": {"type": "noul", "instructions": "Is there red?"}}},
           "shapes/syn.png": {"questions": {"red": {...}}, "expected": {"red": true}}
         }

    `aliases` maps file -> an alternative path (ask_pdf's page items carry the
    source PDF) whose path and basename are tried as rule keys too.
    """
    p = Path(spec_path)
    if not p.exists():
        raise SystemExit(f"--questions file not found: {p}")
    spec = json.loads(p.read_text())
    if not isinstance(spec, dict) or not spec:
        raise SystemExit(f"{p}: expected a JSON object")
    aliases = aliases or {}
    uniform = all(isinstance(v, dict) and "type" in v for v in spec.values())
    if uniform:
        qset = validate_questions(spec, str(p))
        return {str(f): {"questions": qset, "expected": None} for f in files}

    out = {}
    for f in files:
        alias = aliases.get(str(f), "")
        entry, rule_key = None, None
        for candidate in (str(f), str(Path(f)), Path(f).name,
                          str(alias) if alias else None, Path(alias).name if alias else None):
            if candidate and candidate in spec:
                entry, rule_key = spec[candidate], candidate
                break
        if entry is None:
            entry = spec.get("default")
            rule_key = "default"
        if entry is None:
            known = ", ".join(k for k in spec if k != "default")
            raise SystemExit(f"{p}: no rule for {f} and no \"default\" (rules: {known})")
        if isinstance(entry, dict) and "type" not in entry and "questions" in entry:
            qset = validate_questions(entry["questions"], f"{p}/{rule_key}")
            expected = entry.get("expected") or None
        else:
            qset = validate_questions(entry, f"{p}/{rule_key}")
            expected = None
        if expected:
            unknown = [k for k in expected if k not in qset]
            if unknown:
                raise SystemExit(f"{p}/{rule_key}: expected answers for unknown questions: {unknown}")
        out[str(f)] = {"questions": qset, "expected": expected}
    return out


def system_one(base, state, images, questions, timeout=180):
    """POST /v1/systemone. `state` is str / dict / None (None only for
    image-only states, which lfm2-d1 and lfm2-d1-omni accept). Returns the full
    JSON envelope (answers + usage). Raises with the server's own error text."""
    body = {"questions": questions}
    if state is not None:
        body["state"] = state
    if images:
        body["images"] = images
    return _post_json(f"{base}/v1/systemone", body, timeout=timeout, what="/v1/systemone")


def chat_question(base, images, prompt, timeout=240, max_tokens=2048):
    """POST /v1/chat/completions for the generative control. All images first,
    then the prompt. Greedy decoding: the control measured here is a parser
    feeding on the reply, so sampling noise on top of that is pure damage.

    Thinking templates (Gemma 4) return the reasoning separately from the
    answer; returning both lets a control that reasons before it answers still
    be parsed from its eventual content, with the reasoning recorded so nobody
    has to guess where a reply came from. max_tokens is sized for a reasoning
    pass of this class: at 512 the thought channel consumed the budget before
    any content existed, and every answer parsed as missing."""
    content = [{"type": "image_url", "image_url": {"url": u}} for u in images]
    content.append({"type": "text", "text": prompt})
    body = {"messages": [{"role": "user", "content": content}],
            "temperature": 0.0, "max_tokens": max_tokens, "stream": False}
    env = _post_json(f"{base}/v1/chat/completions", body, timeout=timeout, what="/v1/chat/completions")
    msg = env["choices"][0]["message"]
    usage = env.get("usage") or {}
    return msg.get("content") or "", msg.get("reasoning_content") or msg.get("reasoning") or "", usage


def control_ask(base, images, questions, timeout=240, state=None):
    """One control request for a question set: prompt render (with the text
    state folded in when there is one), chat call, parse. Returns
    (answers, usage, control_meta) so each script's make_request merges its own
    state description with the reply provenance. The text state MUST reach the
    control the same way it reaches the decision models — an earlier version
    left it out, and the control's topic answers were blind guesses."""
    prompt = control_render(questions, state)
    content, reasoning, usage = chat_question(base, images, prompt, timeout)
    if content.strip():
        src, raw = "content", content
    elif reasoning.strip():
        src, raw = "reasoning", reasoning  # JSON may sit inside the thought channel
    else:
        src, raw = "empty", ""
    answers, _ = control_extract(questions, raw, usage)
    meta = {"control_reply": raw, "control_reply_source": src,
            "control_chars": {"content": len(content), "reasoning": len(reasoning)},
            "n_questions": len(questions)}
    return answers, usage, meta


def _post_json(url, body, timeout, what):
    data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = json.loads(e.read().decode()).get("error", {}).get("message", "")
        except Exception:
            pass
        raise RuntimeError(f"{what} returned {e.code}: {detail or '(no detail; see results/serve-*.log)'}")


def parse_json_reply(text):
    """Pull the first JSON object the control model produced. Models decorate
    JSON with prose and fences no matter what the prompt says; raw_decode gets
    the honest object including one that ends in the last closing brace."""
    dec = json.JSONDecoder()
    s = text.strip()
    # fast path first, because the common case is the model behaving
    try:
        return json.loads(s), None
    except Exception:
        pass
    fence = s.find("`")
    if fence != -1:
        try:
            return dec.raw_decode(s[fence:].lstrip("` \n\r\t").removeprefix("json").lstrip(), 0)[0], "fenced"
        except Exception:
            pass
    start = min([p for p in (s.find("{"),) if p != -1], default=-1)
    if start != -1:
        try:
            return dec.raw_decode(s[start:], 0)[0], "salvaged"
        except Exception:
            return None, "unparseable"
    return None, "unparseable"


# --- control prompt ----------------------------------------------------------
def control_render(questions, state=None):
    """Render the same typed schema as a strict-JSON instruction for the control.
    noul -> boolean, choice -> one of the option names, score -> index as int.
    A text state rides inside <state> tags; images go out of band as chat parts,
    so the prompt wording differs between the two media."""
    schema = {}
    guide = []
    for name, q in questions.items():
        if q["type"] == "noul":
            schema[name] = "true|false"
            guide.append(f'- "{name}": {q["instructions"]} Answer true or false.')
        elif q["type"] == "choice":
            opts = ", ".join(q["criteria"].keys())
            schema[name] = "<one of: %s>" % opts
            guide.append(f'- "{name}": {q["instructions"]} Options: {opts}.')
        elif q["type"] == "score":
            schema[name] = "<integer>"
            levels = " | ".join(f"{i}={d}" for i, d in enumerate(q["criteria"]))
            schema[name] = "<integer 0..%d>" % (len(q["criteria"]) - 1)
            guide.append(f'- "{name}": {q["instructions"]} Levels: {levels}. Answer the index as int.')
        else:
            raise ValueError(f"unknown question type {q['type']!r}")
    if state is None:
        pre = ("Answer the questions below about the attachment(s) in this message, using only "
               "the attachment(s) and what you can see or read in them.\n")
    else:
        pre = ("Answer the questions below about the STATE, which is the text inside the <state> "
               "tags in this message, using only that state.\n\n<state>\n" + state + "\n</state>\n")
    return (
        pre
        + "\n".join(guide)
        + '\n\nReply with ONLY a JSON object whose keys are exactly: '
        + ", ".join(f'"{n}"' for n in questions)
        + "\nUse these types: " + json.dumps(schema, indent=None) + "\nNo commentary, no markdown."
    )


def control_extract(questions, reply_text, usage):
    """Shape the control's free text into the same answer form the systemone
    envelope gives, so results files stay comparable. Probabilities are only
    present for decision models; for the control they are recorded as None."""
    got, how = parse_json_reply(reply_text)
    answers, misses = {}, []
    for name, q in questions.items():
        if got is None or name not in got:
            answers[name] = {"type": q["type"], "answer": None, "raw": reply_text, "parse": "missing"}
            misses.append(name)
            continue
        v = got[name]
        if q["type"] == "noul":
            if isinstance(v, bool):
                a = v
            elif isinstance(v, str):
                a = v.strip().lower() in ("true", "yes", "1")
            else:
                a = bool(v)
            answers[name] = {"type": "noul", "answer": a, "prob_true": None, "parse": how}
        elif q["type"] == "choice":
            opts = list(q["criteria"].keys())
            a = v if v in opts else (str(v).strip().lower() if str(v).strip().lower() in map(str.lower, opts) else str(v))
            answers[name] = {"type": "choice", "answer": a, "probabilities": None, "parse": how}
        elif q["type"] == "score":
            try:
                a = int(v)
            except (TypeError, ValueError):
                try:
                    a = int(round(float(v)))
                except Exception:
                    a = None
            hi = len(q["criteria"]) - 1
            if isinstance(a, int) and not (0 <= a <= hi):
                a = None
            answers[name] = {"type": "score", "answer": a, "parse": how}
    return answers, usage


# --- results sidecars ---------------------------------------------------------
def result_path(task, model):
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    return RESULT_DIR / f"{task}.{model}.json"


def normalize_systemone_answers(raw):
    """llama.cpp /v1/systemone and transformers' system_one answer names differ
    slightly; both are reshaped here into one form used everywhere downstream:

        noul   -> {"answer": bool, "prob_true": P(yes)}
        choice -> {"answer": option, "confidence": c, "probabilities": {...}}
        score  -> {"answer": expected level, "probabilities": {...}}

    The model's own fields that survive this are kept under "raw" so nothing the
    server sent is silently lost; nothing is invented to fill the control's
    missing probabilities, those stay None in control_extract.
    """
    out = {}
    for name, a in (raw or {}).items():
        t = a.get("type")
        keep = {k: v for k, v in a.items() if k not in ("type", "noul", "choice", "score",
                                                        "probabilities", "confidence", "legend", "answer")}
        if t == "noul":
            p = a.get("noul")
            out[name] = {"type": "noul", "answer": bool(isinstance(p, (int, float)) and p >= 0.5),
                         "prob_true": p, "raw": keep}
        elif t == "choice":
            out[name] = {"type": "choice", "answer": a.get("choice"),
                         "confidence": a.get("confidence"), "probabilities": a.get("probabilities"),
                         "raw": keep}
        elif t == "score":
            out[name] = {"type": "score", "answer": a.get("score"),
                         "confidence": a.get("confidence"),
                         "probabilities": a.get("probabilities"), "legend": a.get("legend"),
                         "raw": keep}
        else:
            out[name] = a if isinstance(a, dict) else {"type": None, "answer": a}
    return out


def decision_state_for_images():
    """Images as the whole state, for all three image-capable decision types
    under test. This llama.cpp build rejects `state: null` outright ("state"
    must be provided), so the state is an EMPTY STRING with the images in the
    images field — byte-for-byte verified working (and correctly answered) for
    lfm2-d1, lfm2-d1-omni and pplx-decider on 2026-12-12. The HF transformers
    API takes None here; llama.cpp wants a provided state."""
    return ""


def image_system_one(srv, urls, questions):
    """POST /v1/systemone over image(s), normalizing answers. Raises as-is; the
    pass runner records per-item failures. Returns (normalized answers, usage).

    Models flagged img_one_question_per_request (pplx-decider, because of the
    n_tokens_shared assert) get one request per question, usage summed; lfm2
    models answer every question in one request as trained."""
    if len(questions) > 1 and srv.spec.get("img_one_question_per_request"):
        raw, usage = {}, {"input_tokens": 0, "output_tokens": 0}
        for qname, q in questions.items():
            env = system_one(srv.base, "", urls, {qname: q})
            raw[qname] = env["answers"][qname]
            u = env.get("usage") or {}
            usage["input_tokens"] += u.get("input_tokens", 0)
            usage["output_tokens"] += u.get("output_tokens", 0)
            usage["requests"] = usage.get("requests", 0) + 1
        return normalize_systemone_answers(raw), usage
    env = system_one(srv.base, "", urls, questions)
    return normalize_systemone_answers(env["answers"]), env.get("usage") or {}


def model_card(name):
    s = MODELS[name]
    return {"name": name, "kind": s["kind"], "decision_type": s["decision_type"],
            "repo": s["repo"], "weights": s["model"], "mmproj": s["mmproj"],
            "origin": s["origin"], "params": s["params"], "released": s["released"]}


def parse_models(spec):
    names = [m.strip() for m in spec.split(",") if m.strip()]
    for n in names:
        if n not in MODELS:
            raise SystemExit(f"unknown model {n!r}; known: {', '.join(MODELS)}")
    return names


def run_pass(model, task, items, models_dir=DEFAULT_MODELS_DIR, llama_server=None,
             keep=False, make_request=None, extra_request=None, server_url=None):
    """One model over one task's items.

    items are already-prepared dicts with the fields make_request needs. Per
    item this records one JSONL row (the granular, sidecar-style record) and the
    (task, model) level result JSON at the end. make_request(srv, item) returns
    (answers, ms, usage, request_meta); a raised exception is recorded as an
    error row for that item instead of aborting the pass. With server_url, the
    backend is an already-running server and nothing is started locally.
    """
    with serving(model, models_dir, llama_server, keep, server_url) as (srv, metadata):
        t0 = time.time()
        per_item, times, usage_all = [], [], {}
        for item in items:
            file_path = item["file"]
            matched = None  # ground-truth marks; None when the try fails or no truth exists
            try:
                answers, ms, usage, req_meta = make_request(srv, item)
                # ground truth, in priority order: a --questions spec may carry
                # per-file "expected" answers directly; otherwise the bundled
                # samples' table (a PDF page image inherits its source PDF's
                # expectations); arbitrary inputs get no marks at all
                gt = item.get("expected") or gt_for(item.get("gt_file") or file_path)
                if gt:
                    matched = {}
                    for qname in item.get("question_ids", []):
                        if qname in gt and isinstance(answers, dict) and qname in answers:
                            a = answers[qname]
                            if a.get("type") == "noul":
                                matched[qname] = (a.get("answer") is True) == (gt[qname] is True)
                            elif a.get("type") == "choice":
                                matched[qname] = str(a.get("answer")).lower() == str(gt[qname]).lower()
                            elif a.get("type") == "score":
                                av, gv = a.get("answer"), gt[qname]
                                matched[qname] = (round(av) == gv) if isinstance(av, float) else (av == gv)
            except Exception as e:  # one bad item must not sink the model's whole pass
                answers, ms, usage, req_meta = {"error": str(e)}, None, {}, {"failed": True}
            if ms is not None:
                times.append(ms)
                if usage:
                    usage_all = usage  # per-request usage; last one stands for the envelope
            append_jsonl(model, task, file_path, answers, ms or 0, usage or {},
                         extra={"request_meta": req_meta, "matched": matched})
            per_item.append({"file": str(file_path), "answers": answers,
                             "ms": round(ms, 1) if ms is not None else None,
                             "request_meta": req_meta, "matched": matched})
            print(f"[{task}/{model}] {Path(file_path).name}: {summary_of(answers)}"
                  + (f" ({ms:.0f} ms)" if ms is not None else " [FAILED]"))
        save_result(task, model, model_card(model), metadata,
                    request={"n_items": len(items), "question_sets_are_per_file": True, **(extra_request or {})},
                    answers=per_item, total_s=time.time() - t0, per_request_ms=times,
                    usage=usage_all)
    return per_item


def summary_of(answers):
    """One-line-per-item printback, answer text truncated to stay single-line."""
    if isinstance(answers, dict) and "error" in answers:
        return f"ERROR: {answers['error'][:90]}"
    def fround(x):
        try:
            return round(float(x), 2)
        except (TypeError, ValueError):
            return x
    out = []
    for name, a in (answers or {}).items():
        v = a.get("answer", a)
        if isinstance(v, bool):
            v = "yes" if v else "no"
        elif a.get("type") == "score":
            v = fround(v)
        s = str(v)
        shown = f'"' + s + f'"' if a.get("type") == "choice" else s
        out.append(f"{name}={shown}")
        extra = None
        if a.get("type") == "noul" and a.get("prob_true") is not None:
            extra = f"P(yes)={a['prob_true']:.2f}"
        elif a.get("type") == "noul" and isinstance(a.get("noul"), (int, float)):
            extra = f"P(yes)={a['noul']:.2f}"
        elif a.get("type") == "choice" and a.get("confidence") is not None:
            extra = f"conf={a['confidence']:.2f}"
        if extra:
            out[-1] += f" [{extra}]"
    return ", ".join(out) or "(no answers)"


def append_jsonl(model, task, file_path, answers, seconds, usage, extra=None):
    p = RESULT_DIR / "runs.jsonl"
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    row = {"task": task, "model": model, "file": str(file_path), "ms": round(seconds, 1),
           "answers": answers, "usage": usage}
    if extra:
        row.update(extra)
    with open(p, "a") as f:
        f.write(json.dumps(row) + "\n")


def save_result(task, model, model_card, metadata, request, answers, total_s, per_request_ms, usage, note=None):
    rec = {
        "task": task,
        "model": model_card,
        "env": metadata,
        "request": request,
        "answers": answers,
        "seconds": {
            "total": round(total_s, 1),
            "n_requests": len(per_request_ms),
            # The systemone path answers every question of a state in ONE request,
            # so "requests" are states, not questions; the first request also pays
            # any first-load kernel selection, so the median excludes it.
            "warmup_ms": per_request_ms[0] if per_request_ms else None,
            "median_ms": round(statistics.median(per_request_ms[1:]), 1) if len(per_request_ms) > 1 else None,
            "per_request_ms": [round(x, 1) for x in per_request_ms],
        },
        "usage": usage,
    }
    if note:
        rec["note"] = note
    p = result_path(task, model)
    p.write_text(json.dumps(rec, indent=2) + "\n")
    print(f"[results] wrote {p}")
    return p


# --- ground truth -------------------------------------------------------------
# Expected answers for the bundled, self-made samples only. Arbitrary inputs are
# recorded unchecked; a wrong expectation for someone else's photo would be a
# bug in the experiment, not in the model.
EXPECTED = {
    "samples/synthetic-shapes.png": {
        "background": "blue", "red_objects": "three", "green_square": True,
    },
    "samples/synthetic-shapes.pdf": {
        "photograph": False, "people": "nobody", "cows": False,
    },
    "samples/doc_invoice.ps.pdf": {
        "doc_kind": "invoice", "money": True, "due_date": True, "line_items": True,
        "tone": 1, "photograph": False, "people": "nobody", "cows": False,
    },
    "samples/greenhouse-notes.md": {
        "topic": "greenhouse-gardening", "mentions_seed": True, "mentions_llm": False,
        "mentions_version": False, "formality": 1,
    },
    "samples/changelog-1.4.2.txt": {
        "topic": "software-changelog", "mentions_seed": False, "mentions_llm": False,
        "mentions_version": True, "formality": 2,
    },
}


def gt_for(file_path):
    rel = str(Path(file_path).resolve().relative_to(REPO)) if str(REPO) in str(file_path) else str(file_path)
    return EXPECTED.get(rel)
