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

import atexit, base64, contextlib, fnmatch, io, json, math, os, re, shutil, signal, socket, statistics, subprocess, sys, time, urllib.request, urllib.error

# Backend traffic is local-network by design (Ollama/llama-server on this box or
# the LAN), yet urllib honors HTTP(S)_PROXY environment variables — and on
# Windows a corporate or system proxy would happily intercept and break every
# 127.0.0.1/LAN probe while curl.exe (which ignores those env vars by default)
# keeps working "fine". Install a no-proxy opener for this process so all
# backend probes and decisions are direct connections.
urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))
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
    "d1-omni-2B": dict(
        repo="LiquidAI/d1-Omni-2B-GGUF", model="d1-Omni-2B-Q8_0.gguf", mmproj="mmproj-d1-Omni-2B-F16.gguf",
        port=9836, decision_type="lfm3-d1-omni", kind="decision",
        origin="Liquid AI (LFM3 generation, omni)", params="2.2B", released="2026-10-27",
        # audio-capable sibling of d1-2B: text + images (+ audio, which this
        # experiment does not exercise). Same one-ubatch serving as d1-2B.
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
DEFAULT_MODEL_ORDER = "d1-3B,d1-2B,d1-omni-2B,d1-omni-600M,t-decision-1.4b,gemma4-e4b"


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
    """MemAvailable; on unified memory this is what both CPU and GPU draw from.
    Windows' analog is GlobalMemoryStatusEx's available physical memory (the
    GPU there has its own pool, so the preflight is conservative, which is the
    right direction for a machine that wedges rather than OOMs)."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 ** 2
    except OSError:
        pass
    if sys.platform == "win32":
        try:
            import ctypes
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return stat.ullAvailPhys / 1024 ** 3
        except Exception:
            pass
    return float("inf")


def preflight_gb(needed_gb, label):
    have = free_gb()
    if have < needed_gb * 1.2:  # generous margin; the cost of getting this wrong over-allocates the driver
        print(f"!! MemAvailable {have:.1f} GB is tight for {label} (~{needed_gb:.1f} GB). "
              f"Stop other services first or run with fewer --models.", file=sys.stderr)


# --- server lifecycle ---------------------------------------------------------
def normalize_server_url(url):
    """--server accepts bare `host:port` because that is what one copies out of
    a `ps` line; the scheme and trailing slash are not the user's problem. A
    trailing `/v1` is stripped too: OpenAI client docs train everyone to append
    it, and it kills every probe here (/v1/v1/models and similar) while the
    root base serves all the routes we use."""
    url = url.strip()
    if "://" not in url:
        url = "http://" + url
    url = url.rstrip("/")
    if url.lower().endswith("/v1"):
        url = url[:-3]
    return url.rstrip("/")


def split_server_arg(server_arg):
    """--server [MODEL@]URL → (model_name|None, url|None). parse_attachment uses
    it; scripts that discover models on the attached URL use it directly, with
    the NAME@ form pinning a canned model and the bare URL meaning "discover
    there too"."""
    if not server_arg:
        return None, None
    url, name = server_arg, None
    head, sep, rest = server_arg.partition("@")
    if sep and "://" not in head:
        name, url = head, rest
    return name, normalize_server_url(url)


def parse_attachment(server_arg, models):
    """Resolve --server="[MODEL@]URL" to (model_name, base_url) or None.

    The NAME@ prefix selects whose SPEC the attached server is graded against
    (question shapes, image-state handling, ground truth); without one, --models
    must name exactly one model. The URL says where to connect and nothing
    else: nothing is started, stopped or loaded there."""
    if not server_arg:
        return None
    name, url = split_server_arg(server_arg)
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
    if getattr(srv, "desc", None):
        meta["discovered"] = True
        meta["backend"] = srv.desc.get("server")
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


def pdf_tools_missing():
    """Poppler-binary check, kept for diagnose/banner display."""
    return [t for t in ("pdftotext", "pdftoppm") if shutil.which(t) is None]


def pdfium_available():
    try:
        import pypdfium2  # noqa: F401
        return True
    except ImportError:
        return False


def pdf_stack():
    """'poppler' (both binaries present, the verified fast path), 'pdfium'
    (pip-installable pypdfium2, cross-platform, no system binaries), or None."""
    if not pdf_tools_missing():
        return "poppler"
    return "pdfium" if pdfium_available() else None


def require_pdf_tools():
    """PDF gate, same contract (catchable with actionable text, True on
    success). Two routes satisfy it: poppler's pdftotext/pdftoppm binaries, or
    the pip-installable pypdfium2. PDFium is the Windows answer -- no manual
    system installs."""

    def _require(route):
        if route == "poppler":
            missing = pdf_tools_missing()
            if missing:
                raise RuntimeError("the selected poppler route is broken: "
                                   "missing " + " and ".join(missing))
        elif route == "pdfium":
            if not pdfium_available():
                raise RuntimeError("the pdfium route is broken: pypdfium2 import failed")
        return route

    route = pdf_stack()
    if route is None:
        raise RuntimeError(
            "PDF support needs one of two routes. (1) pip-installable, no system "
            "packages:  py -m pip install pypdfium2   or (2) poppler binaries on PATH:  "
            "Linux: sudo apt install poppler-utils  |  macOS: brew install poppler  |  "
            "Windows: scoop install poppler  (Release zip: github.com/oschwartz10612/poppler-windows)")
    return _require(route)


def pdf_text(pdf, max_chars=12000):
    """Full-document text, poppler first, PDFium fallback. The three call sites
    (ask_pdf, webui, webui2) delegate here so the route logic lives once."""
    require_pdf_tools()
    if pdf_stack() == "poppler":
        out = subprocess.run(["pdftotext", "-layout", str(pdf), "-"],
                             check=True, capture_output=True, text=True,
                             timeout=60).stdout
        return out[:max_chars]
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(str(pdf))
    try:
        pages = []
        for page in doc:
            tp = page.get_textpage()
            pages.append(tp.get_text_range() or "")
    finally:
        doc.close()
    return "\n".join(pages)[:max_chars]


def pdf_pages(pdf, dpi=150, max_pages=2, workdir=Path("/tmp/opencode/decision-fileqa-pages")):
    """Render the first max_pages pages to JPEGs in workdir; returns paths.
    poppler pdftoppm first (verified), PDFium render fallback."""
    require_pdf_tools()
    pdf = Path(pdf)
    prefix = Path(workdir) / pdf.stem
    if pdf_stack() == "poppler":
        subprocess.run(["pdftoppm", "-jpeg", "-r", str(dpi),
                        "-f", "1", "-l", str(max_pages), str(pdf), str(prefix)],
                       check=True, capture_output=True, timeout=120)
        return sorted(Path(workdir).glob(f"{pdf.stem}-*.jpg"))
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(str(pdf))
    try:
        out = []
        scale = dpi / 72
        for i in range(min(len(doc), max_pages)):
            pil = doc[i].render(scale=scale).to_pil()
            target = Path(workdir) / f"{pdf.stem}-{i + 1}.jpg"
            pil.convert("RGB").save(target, format="JPEG", quality=88)
            out.append(target)
        return out
    finally:
        doc.close()


def import_pil():
    """Runtime dependency gate. Raises RuntimeError (not SystemExit) so request
    handlers catch it and answer the browser with the fix instead of leaving a
    dead thread and a hung request. Startup callers use pillow_available() to
    print a dependency banner instead of exiting."""
    try:
        from PIL import Image
    except ImportError:
        raise RuntimeError(
            "Pillow is not installed for this Python. Image questions and PDF "
            "page rendering need it. Install with:  py -m pip install pillow   "
            "(or: pip install pillow)")
    return Image


def pillow_available():
    try:
        from PIL import Image  # noqa: F401
        return True
    except ImportError:
        return False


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
    guidance = q.get("guidance")
    if guidance is not None:
        if not isinstance(guidance, str) or not guidance.strip():
            raise SystemExit(f"{where}: {name!r} \"guidance\" must be a non-empty string")
        ins = f"{ins.rstrip()} Guidance: {guidance.strip()}"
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


# --- compact reference retrieval ---------------------------------------------
# Long prompts hurt small decision models. Instead of cramming reference
# documents into the state, keep them as a local corpus and inject only the
# few chunks most relevant to each question's instructions/criteria. Reference
# text rides in the question's ``instructions`` field (never in the document
# state), so the same snippet reaches both the decision models and the
# generative control, and it works for image questions whose state is empty.

REFERENCE_EXTS = (".md", ".markdown", ".txt")
_REF_STOPWORDS = {
    "a", "about", "all", "an", "and", "any", "are", "as", "at", "be", "by", "can",
    "contain", "contains", "did", "do", "does", "document", "documents", "file",
    "files", "for", "from", "has", "have", "how", "in", "is", "it", "its", "of",
    "on", "or", "please", "question", "questions", "should", "state", "that",
    "the", "this", "to", "what", "when", "where", "which", "who", "why", "with",
    "yes", "no",
}


def _ref_terms(text):
    return [w for w in re.findall(r"[a-z0-9]+", str(text).lower())
            if len(w) >= 2 and w not in _REF_STOPWORDS]


def discover_reference_files(paths):
    """Expand --references paths (files and/or directories) into markdown/text
    files, preserving argument order and deduplicating."""
    out, seen = [], set()
    for raw in paths or []:
        p = Path(raw).expanduser()
        if not p.exists():
            raise SystemExit(f"reference path not found: {p}")
        if p.is_dir():
            files = sorted(q for q in p.rglob("*")
                           if q.is_file() and q.suffix.lower() in REFERENCE_EXTS)
            if not files:
                raise SystemExit(f"no reference documents ({', '.join(REFERENCE_EXTS)}) under {p}")
        elif p.is_file():
            files = [p]
        else:
            raise SystemExit(f"reference path is not a file or directory: {p}")
        for q in files:
            rp = q.resolve()
            if rp not in seen:
                seen.add(rp)
                out.append(q)
    if not out:
        raise SystemExit("no reference documents found")
    return out


def _split_reference_chunks(text, max_chars=320):
    """Split markdown/text into paragraph-sized chunks, carrying the nearest
    markdown heading as context. Long paragraphs are split at sentences/words.
    Returns [(heading, body)]."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []
    blocks, heading = [], ""
    for block in re.split(r"\n\s*\n", text):
        lines = block.strip().splitlines()
        while lines and lines[0].lstrip().startswith("#"):
            heading = lines[0].lstrip("#").strip() or heading
            lines.pop(0)
        body = "\n".join(lines).strip()
        if body:
            blocks.append((heading, body))

    chunks = []

    def push(h, s):
        s = re.sub(r"\s+", " ", s).strip()
        if s:
            chunks.append((h, s))

    for h, body in blocks:
        if len(body) <= max_chars:
            push(h, body)
            continue
        cur = ""
        for part in re.split(r"(?<=[.!?])\s+", body):
            if len(part) > max_chars:
                if cur:
                    push(h, cur)
                    cur = ""
                line = ""
                for word in part.split():
                    if len(line) + len(word) + 1 > max_chars:
                        push(h, line)
                        line = word
                    else:
                        line = f"{line} {word}".strip()
                if line:
                    push(h, line)
            elif len(cur) + len(part) + 1 > max_chars:
                if cur:
                    push(h, cur)
                cur = part
            else:
                cur = f"{cur} {part}".strip()
        if cur:
            push(h, cur)
    return chunks


class ReferenceIndex:
    """Small deterministic BM25 index over chunked reference documents. Stdlib
    only, no external embedding service; retrieval stays local and auditable."""

    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.sources = list(dict.fromkeys(c["source"] for c in self.chunks))
        self._tfs, self._lens = [], []
        df = {}
        for c in self.chunks:
            toks = _ref_terms(c.get("heading", "") + " " + c["text"])
            tf = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            self._tfs.append(tf)
            self._lens.append(len(toks))
            for t in tf:
                df[t] = df.get(t, 0) + 1
        self._df = df
        self._avgdl = (sum(self._lens) / len(self._lens)) if self._lens else 0.0

    @classmethod
    def from_documents(cls, documents, max_chunk_chars=320):
        """Build an index from in-memory (name, text) pairs (uploads/API)."""
        chunks = []
        for name, text in documents:
            label = Path(str(name)).name or "reference"
            stem = Path(label).stem
            for i, (heading, body) in enumerate(
                    _split_reference_chunks(str(text), max_chunk_chars), 1):
                full = f"{heading}: {body}" if heading else body
                chunks.append({"id": f"{stem}#{i}", "source": label,
                               "heading": heading, "text": full})
        if not chunks:
            raise SystemExit("reference documents are empty")
        return cls(chunks)

    @classmethod
    def from_paths(cls, paths, max_chunk_chars=320):
        files = discover_reference_files(paths)
        docs = [(str(p), p.read_text(errors="replace")) for p in files]
        try:
            return cls.from_documents(docs, max_chunk_chars=max_chunk_chars)
        except SystemExit:
            raise SystemExit("reference documents are empty: " + ", ".join(map(str, files)))

    def search(self, query, top_k=2, min_score=0.0):
        if not self.chunks or top_k < 1:
            return []
        qcounts = {}
        for t in _ref_terms(query):
            qcounts[t] = qcounts.get(t, 0) + 1
        if not qcounts:
            return []
        n = len(self.chunks)
        avg = self._avgdl or 1.0
        scored = []
        for chunk, tf, dl in zip(self.chunks, self._tfs, self._lens):
            score = 0.0
            for t, qf in qcounts.items():
                f = tf.get(t, 0)
                if not f:
                    continue
                df = self._df.get(t, 0)
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                denom = f + 1.5 * (1 - 0.75 + 0.75 * (dl / avg))
                score += (1 + 0.3 * (qf - 1)) * idf * (f * 2.5) / denom
            if score > min_score:
                scored.append({**chunk, "score": round(score, 3)})
        scored.sort(key=lambda r: (-r["score"], r["id"]))
        return scored[:top_k]


def load_reference_index(paths, max_chunk_chars=320):
    """Build a ReferenceIndex from --references paths."""
    return ReferenceIndex.from_paths(paths, max_chunk_chars=max_chunk_chars)


def apply_references(questions, index, top_k=2, max_chars=500):
    """Return (augmented_questions, meta). Each question keeps its name/type and
    gets at most ``max_chars`` of retrieved reference text appended to its
    instructions. The original question object is never mutated. Batched
    question sets stay batched: every question is augmented in the same dict
    and answered in the same request."""
    if top_k < 1:
        raise SystemExit("--reference-top-k must be >= 1")
    if max_chars < 1:
        raise SystemExit("--reference-max-chars must be >= 1")
    out, meta = {}, {}
    for name, q in questions.items():
        parts = [name, name, q.get("instructions", "")]
        crit = q.get("criteria")
        if isinstance(crit, dict):
            for k, v in crit.items():
                parts.extend([str(k), str(v or "")])
        elif isinstance(crit, list):
            parts.extend(str(v) for v in crit)
        hits = index.search(" ".join(parts), top_k=top_k)
        if not hits:
            out[name] = q
            continue
        picked, used, remaining = [], [], max_chars
        for h in hits:
            text = h["text"].strip()
            if len(text) > remaining:
                if remaining < 20:
                    break
                text = text[:remaining].rsplit(" ", 1)[0].rstrip() or text[:remaining]
            if not text:
                break
            picked.append(text)
            used.append({"id": h["id"], "source": h["source"],
                         "score": h["score"], "chars": len(text)})
            remaining -= len(text) + (2 if len(picked) > 1 else 0)
            if remaining <= 20:
                break
        if not picked:
            out[name] = q
            continue
        snippet = " | ".join(picked)
        new_q = dict(q)
        if isinstance(q.get("criteria"), dict):
            new_q["criteria"] = dict(q["criteria"])
        elif isinstance(q.get("criteria"), list):
            new_q["criteria"] = list(q["criteria"])
        instr = q["instructions"].strip()
        sep = " " if instr.endswith((".", "!", "?", ":")) else ". "
        new_q["instructions"] = f"{instr}{sep}Reference information: {snippet}"
        out[name] = new_q
        meta[name] = {"chunks": used, "injected_chars": len(snippet)}
    return out, meta


def add_reference_args(p):
    p.add_argument("--references", nargs="+", default=None, metavar="PATH",
                   help="reference docs (.md/.markdown/.txt files or directories) to retrieve "
                        "short per-question snippets from; whole files are never stuffed into "
                        "the prompt")
    p.add_argument("--reference-top-k", type=int, default=2, metavar="N",
                   help="maximum reference chunks retrieved per question (default: 2)")
    p.add_argument("--reference-max-chars", type=int, default=500, metavar="N",
                   help="maximum reference characters injected per question (default: 500)")


def system_one(base, state, images, questions, timeout=180, model=None):
    """POST /v1/systemone. `state` is str / dict / None; `model` is the model id
    Ollama requires (multi-model server) and llama.cpp tolerates — sending it
    is verified on both. Raises with the server's own error text."""
    body = {"questions": questions}
    if model:
        body["model"] = model
    if state is not None:
        body["state"] = state
    if images:
        body["images"] = images
    return _post_json(f"{base}/v1/systemone", body, timeout=timeout, what="/v1/systemone")


def chat_question(base, images, prompt, timeout=240, max_tokens=2048, model=None):
    """POST /v1/chat/completions for the generative control. All images first,
    then the prompt. Greedy decoding: the control measured here is a parser
    feeding on the reply, so sampling noise on top of that is pure damage.

    Thinking templates (Gemma 4) return the reasoning separately from the
    answer; returning both lets a control that reasons before it answers still
    be parsed from its eventual content, with the reasoning recorded so nobody
    has to guess where a reply came from. max_tokens is sized for a reasoning
    pass of this class: at 512 the thought channel consumed the budget before
    any content existed, and every answer parsed as missing. `model` is the
    id the discovered backend serves; llama.cpp ignores it, Ollama routes by it."""
    content = [{"type": "image_url", "image_url": {"url": u}} for u in images]
    content.append({"type": "text", "text": prompt})
    body = {"model": model} if model else {}
    body["messages"] = [{"role": "user", "content": content}]
    body["temperature"] = 0.0
    body["max_tokens"] = max_tokens
    body["stream"] = False
    env = _post_json(f"{base}/v1/chat/completions", body, timeout=timeout, what="/v1/chat/completions")
    msg = env["choices"][0]["message"]
    usage = env.get("usage") or {}
    return msg.get("content") or "", msg.get("reasoning_content") or msg.get("reasoning") or "", usage


def control_ask(base, images, questions, timeout=240, state=None, model=None):
    """One control request for a question set: prompt render (with the text
    state folded in when there is one), chat call, parse. Returns
    (answers, usage, control_meta) so each script's make_request merges its own
    state description with the reply provenance. The text state MUST reach the
    control the same way it reaches the decision models — an earlier version
    left it out, and the control's topic answers were blind guesses."""
    prompt = control_render(questions, state)
    content, reasoning, usage = chat_question(base, images, prompt, timeout, model=model)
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
        try:
            raw = e.read().decode(errors="replace")
            detail = ""
            try:
                parsed = json.loads(raw).get("error", "")
                detail = parsed.get("message", "") if isinstance(parsed, dict) else parsed
            except Exception:
                detail = ""
            if not detail and raw:
                detail = raw[:200].strip()
        except Exception:
            detail = f"(body unreadable: {e.__class__.__name__})"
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
def _slug(text):
    """Sidecar file names must survive NTFS/Windows checkouts: model ids carry
    ollama tags (d1-omni:2b) and user tags are free-form, so everything that is
    a Windows-reserved character or whitespace becomes an underscore. The true
    id stays in the sidecar's model card; only the file name is transliterated."""
    return re.sub(r'[\\/:*?"<>|]+', "_", str(text)).strip().replace(" ", "_") or "unnamed"


def result_path(task, model):
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    return RESULT_DIR / f"{_slug(task)}.{_slug(model)}.json"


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


def backend_image_urls(srv, urls):
    """Image payload shaping per backend, verified live: llama.cpp takes
    data:image/jpeg;base64 URLs on systemone and chat completions; Ollama's
    systemone wants BARE base64 (its clef example shows base64 strings) and
    400s on data URLs ('illegal base64 data'). chat/completions on BOTH take
    data URLs, so this shaping is for the systemone path only."""
    ollama = isinstance(getattr(srv, "desc", None), dict) \
        and srv.desc.get("server") == "ollama"
    return [u.split(",", 1)[1] if (ollama and u.startswith("data:")) else u for u in urls]


def image_system_one(srv, urls, questions):
    """POST /v1/systemone over image(s), normalizing answers. Raises as-is; the
    pass runner records per-item failures. Returns (normalized answers, usage).

    Models flagged img_one_question_per_request (pplx-decider, because of the
    n_tokens_shared assert) get one request per question, usage summed; lfm2
    models answer every question in one request as trained.

    Image encoding differs by backend, verified live: llama.cpp takes
    data:image/jpeg;base64 URLs on systemone and chat completions; Ollama's
    systemone wants BARE base64 (its own clef example shows base64 strings)
    and 400s on data URLs — the payload is shaped per backend."""
    urls = backend_image_urls(srv, urls)
    if len(questions) > 1 and srv.spec.get("img_one_question_per_request"):
        raw, usage = {}, {"input_tokens": 0, "output_tokens": 0}
        for qname, q in questions.items():
            env = system_one(srv.base, "", urls, {qname: q}, model=getattr(srv, "loaded_id", None))
            raw[qname] = env["answers"][qname]
            u = env.get("usage") or {}
            usage["input_tokens"] += u.get("input_tokens", 0)
            usage["output_tokens"] += u.get("output_tokens", 0)
            usage["requests"] = usage.get("requests", 0) + 1
        return normalize_systemone_answers(raw), usage
    env = system_one(srv.base, "", urls, questions, model=getattr(srv, "loaded_id", None))
    return normalize_systemone_answers(env["answers"]), env.get("usage") or {}


# --- backends + model discovery -------------------------------------------------
# The canned MODELS registry stays as the download manifest and the fallback;
# the preferred runtime path is discovering whatever a running backend serves.
# Ollama has used the same TypeSafe-compatible /v1/systemone wire format since
# v0.35 (Sept 2026) — with a top-level `model` field that llama.cpp accepts
# too, so one request body works on both.

DEFAULT_BACKEND_ORDER = ("http://127.0.0.1:11434", "http://127.0.0.1:8080")
_ID_HINTS_BATCH = ("d1-", "lfm", "openjev", "granite", "clef", "nimble", "tev")


def _http_json(url, timeout=4, data=None):
    """GET (data None) or POST a JSON body. HTTPError returns code + short body,
    which is how capability probes separate endpoint-absent (404/405) from
    request-invalid (400-with-schema-text) from model-refuses (501)."""
    try:
        req = urllib.request.Request(url)
        if data is not None:
            req.add_header("Content-Type", "application/json")
            req.data = json.dumps(data).encode()
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        try:
            raw = e.read().decode(errors="replace")
            try:
                detail = json.loads(raw).get("error", "")
                if isinstance(detail, dict):
                    detail = json.dumps(detail)
            except Exception:
                detail = ""
            if not detail:
                detail = raw[:200].strip()
        except Exception:
            detail = f"(body unreadable: {e.__class__.__name__})"
        return {"__error": e.code, "__body": (detail or "")[:400]}
    except Exception:
        return None


def backend_urls(explicit=None, include_registry=True):
    """Candidate backend URLs, most-preferred first: --backend arguments and
    $DQA_BACKEND_URL, then Ollama's default port, a local llama-server on 8080,
    finally this experiment's registry ports. Dedup is order-preserving."""
    urls = []
    if explicit:
        urls += [normalize_server_url(u) for u in explicit if u.strip()]
    env = os.environ.get("DQA_BACKEND_URL")
    if env:
        urls += [normalize_server_url(u) for u in env.split(",") if u.strip()]
    urls += list(DEFAULT_BACKEND_ORDER)
    if include_registry:
        urls += [f"http://127.0.0.1:{MODELS[n]['port']}" for n in DEFAULT_MODEL_ORDER.split(",")]
    seen, out = set(), []
    for u in urls:
        if u and u not in seen:
            seen.add(u)
            out.append(u)
    return out


def _probe_systemone(base, model_id, detail=False):
    """One minimal noul against /v1/systemone. True = decision-capable; False =
    endpoint absent or model refuses; "endpoint" = route exists, request was
    schema-rejected (vLLM-style servers that still speak systemone). With
    detail=True, returns (verdict, human text with the status/body that produced
    it) so 'absent' stops meaning three different things."""
    r = _http_json(f"{base}/v1/systemone", timeout=15,
                   data={"model": model_id, "state": "backend probe",
                         "questions": {"probe": {"type": "noul",
                                                 "instructions": "Return the probability of true."}}})
    def wrap(verdict, why):
        return (verdict, why) if detail else verdict
    if r is None:
        return wrap(None, "connection failed / no response")
    if isinstance(r, dict) and "answers" in r:
        return wrap(True, f"HTTP 200, answered: {json.dumps(r['answers'])[:140]}")
    code = r.get("__error", 0) if isinstance(r, dict) else 0
    body = str(r.get("__body", ""))[:200] if isinstance(r, dict) else ""
    if code in (404, 405):
        if model_id and "not found" in body.lower() and "model" in body.lower():
            return wrap("endpoint", f"HTTP {code}: route exists but reports the model missing: {body!r}")
        return wrap(False, f"HTTP {code}: no /v1/systemone route on this server")
    if code == 501:
        return wrap("endpoint", f"HTTP 501 (llama.cpp 'not a decision model'): {body!r}")
    if code == 400:
        low = body.lower()
        if any(w in low for w in ("json", "question", "model", "state", "option")):
            return wrap("endpoint", f"HTTP 400 schema-style rejection (route exists): {body!r}")
        return wrap(False, f"HTTP 400: {body!r}")
    if code == 0:
        return wrap(None, f"HTTP 200 but the body is not an answers envelope: {str(r)[:200]!r}")
    return wrap(None, f"HTTP {code}: {body!r}")


def discover_backend(base, timeout=4, probe_budget=6):
    """Probe ONE backend → {"base", "server", "models": [...]} or None when it
    does not answer. Ollama: /api/tags lists, /api/show yields capabilities
    ('decision', 'vision'). Other OpenAI-compatible servers: /v1/models —
    llama.cpp attaches a rich architecture object (output/input modalities);
    plain models get a bounded /v1/systemone probe for the decision kind.
    Probes are capped so a forty-model library cannot stall discovery."""
    base = normalize_server_url(base)
    tags = _http_json(f"{base}/api/tags", timeout=timeout)
    if isinstance(tags, dict) and tags.get("models"):
        models = []
        for m in tags["models"][:20]:
            mid = m.get("name") or m.get("model") or ""
            show = _http_json(f"{base}/api/show", timeout=timeout, data={"model": mid}) or {}
            caps = show.get("capabilities") or []
            size = m.get("size") or 0
            models.append({"id": mid, "server": "ollama",
                           "kind": "decision" if "decision" in caps else "generative",
                           "vision": "vision" in caps, "capabilities": caps,
                           "params": f"{size / 1024 ** 3:.1f}GB" if size else ""})
        return {"base": base, "server": "ollama", "models": models}
    v1 = _http_json(f"{base}/v1/models", timeout=timeout)
    data = v1.get("data") if isinstance(v1, dict) else None
    if not data:
        return None
    server = "llamacpp" if any(isinstance(m, dict) and m.get("architecture") for m in data) else "openai"
    models, probes = [], 0
    for m in data[:12]:
        if not isinstance(m, dict):
            continue
        mid = m.get("id") or ""
        if not mid:
            continue
        arch = m.get("architecture") or {}
        out_m = arch.get("output_modalities") or []
        in_m = arch.get("input_modalities") or ["text"]
        desc = {"id": mid, "server": "llamacpp" if arch else "openai",
                "kind": "decision" if "decisions" in out_m else "generative",
                "vision": "image" in in_m, "capabilities": out_m or in_m, "params": ""}
        if not arch and desc["kind"] != "decision" and probes < probe_budget:
            probes += 1
            verdict = _probe_systemone(base, mid)
            if verdict is True:
                desc["kind"] = "decision"
                desc["capabilities"] = ["systemone-probe"]
            elif verdict == "endpoint":
                desc["kind"] = "generative"
                desc["capabilities"] = ["systemone-route"]
        models.append(desc)
    return {"base": base, "server": server, "models": models}


def discover_all(urls=None, include_registry=True):
    """Probe every candidate backend; the ones that do not answer are skipped.
    Returns a flat, deduplicated descriptor list (each entry carries its base,
    so models with identical names on different backends stay distinct)."""
    out, seen = [], set()
    for base in backend_urls(urls, include_registry=include_registry):
        be = discover_backend(base)
        if not be or not be["models"]:
            continue
        for d in be["models"]:
            key = (d["id"], be["base"])
            if key not in seen:
                seen.add(key)
                out.append({**d, "base": be["base"]})
    return out


def _canned_match(discovered_id):
    """Registry provenance for a discovered id: d1-2B-Q8_0... matches the
    canned d1-2B entry, so origin/params/released survive discovery. Ollama
    ids use ':' between family and tag (d1-omni:2b); both spellings compare."""
    low = discovered_id.lower().replace(":", "-")
    for name in MODELS:
        stem = Path(MODELS[name]["model"]).stem.lower()
        for cut in ("-q8_0", "-f16", "-bf16", "-q4_k_m", "-q4_0"):
            stem = stem.replace(cut, "")
        if stem and (stem in low or name.lower().replace(":", "-") in low):
            return name
    return None


def remote_spec(desc):
    """The behavioral spec of a discovered model. One decision matters: image
    states batch all questions into one request on backends known to support
    it (Ollama documents multi-question requests for nimble/d3/clef; lfm-family
    ids on llama.cpp were verified here) and fall back to one question per
    request otherwise, because llama.cpp's pplx-decider path hard-aborts the
    whole server on a multi-question image request."""
    sid = desc["id"].lower()
    batch = desc.get("server") == "ollama" or any(h in sid for h in _ID_HINTS_BATCH)
    decision = desc["kind"] == "decision"
    return {"kind": desc["kind"],
            "decision_type": f"discovered@{desc.get('server')}:{desc['id']}",
            "img_one_question_per_request": decision and desc.get("vision") and not batch,
            "needs_model_field": True, "port": 0,
            "repo": f"discovered on {desc['base']}", "weights": desc["id"], "mmproj": None,
            "origin": f"{desc.get('server', 'backend')} backend",
            "params": desc.get("params", ""), "released": None,
            "canned_match": _canned_match(desc["id"]), "vision": desc.get("vision", False)}


class DiscoveredModel:
    """Attach-only handle to one discovered model on one backend. It mirrors
    the attributes scripts touch on Server (base, spec, loaded_id, attached,
    reused, owns, weight_gb, modalities, port) so run_pass has exactly one code
    path; it never owns a process, so stop() is a no-op and the backend belongs
    to whoever runs it."""

    def __init__(self, name, desc):
        self.name = name
        self.desc = {**desc, "canned_match": _canned_match(desc["id"])}
        self.spec = remote_spec(desc)
        self.base = desc["base"]
        self.port = 0
        self.loaded_id = desc["id"]
        self.attached = True
        self.reused = True
        self.owns = False
        self.proc = None
        self.weight_gb = None
        self.started_us = 0.0
        self.modalities = (["decisions"] if self.spec["kind"] == "decision" else ["text"])
        if self.spec["vision"]:
            self.modalities.append("image-input")
        self._logf = None

    def _ready(self):
        return _http_json(f"{self.base}/v1/models", timeout=8) is not None

    def stop(self):
        pass  # the backend is foreign; nothing here is ours to stop

    def __repr__(self):
        return f"<DiscoveredModel {self.name} @ {self.base}>"


def probe_backends(urls=None, include_registry=True):
    """Structured self-diagnostics for the web UI's settings modal. For every
    candidate backend (probed fresh, no TTL — this is the answer to 'why is my
    server not showing'): reachability, the discovery surface used, the
    discovered models, and the /v1/systemone verdict with its verbatim detail.
    Nothing here raises; whatever the backend says, the UI shows."""
    out = []
    for base in backend_urls(urls, include_registry=include_registry):
        base = normalize_server_url(base)
        row = {"base": base, "reachable": False, "server": None, "models": [],
               "systemone": None, "detail": "no /api/tags and no /v1/models data "
               "(wrong port, down, or a server that answers 404 for both)"}
        tags = _http_json(f"{base}/api/tags", timeout=4)
        v1 = _http_json(f"{base}/v1/models", timeout=4)
        if isinstance(tags, dict) and tags.get("models"):
            row["reachable"], row["server"] = True, "ollama"
            for m in tags["models"][:20]:
                mid = m.get("name") or m.get("model") or ""
                show = _http_json(f"{base}/api/show", timeout=4, data={"model": mid}) or {}
                caps = show.get("capabilities") or []
                row["models"].append({"id": mid,
                                      "kind": "decision" if "decision" in caps else "generative",
                                      "vision": "vision" in caps, "capabilities": caps})
        elif isinstance(v1, dict) and v1.get("data"):
            arch = any(isinstance(m, dict) and m.get("architecture") for m in v1["data"])
            row["reachable"], row["server"] = True, ("llamacpp" if arch else "openai")
            probes = 0
            for m in v1["data"][:12]:
                if not isinstance(m, dict) or not m.get("id"):
                    continue
                meta = m.get("architecture") or {}
                out_m = meta.get("output_modalities") or []
                in_m = meta.get("input_modalities") or []
                kind = "decision" if "decisions" in out_m else "generative"
                if not arch and row["models"] and probes < 4:
                    probes += 1
                    _one = _probe_systemone(base, m["id"])
                    kind = "decision" if _one is True else kind
                row["models"].append({"id": m["id"], "kind": kind,
                                      "vision": "image" in in_m, "capabilities": out_m or in_m})
        if row["reachable"] and row["models"]:
            model_id = next((m["id"] for m in row["models"] if m["kind"] == "decision"),
                            row["models"][0]["id"])
            verdict, why = _probe_systemone(base, model_id, detail=True)
            row["systemone"], row["detail"] = verdict, why
        out.append(row)
    return out


def resolve_selection(models_arg, backend_args=None, kinds=("decision", "generative"),
                      include_registry=True, verbose=False):
    """Turn a --models value into concrete handles. 'auto' (the default) asks
    every reachable backend and picks the first decision model plus, for
    control-bearing tasks, a generative one — vision-capable preferred, because
    the picture and PDF tasks need sight on both sides of the comparison.
    Explicit tokens match canned registry names first (they carry known
    flags), then discovered ids by exact/prefix/glob; several candidates under
    one prefix all come through, so 'd3' selects d3:2b and d3:9b together."""
    if isinstance(kinds, str):
        kinds = (kinds,)
    descs = discover_all(backend_args, include_registry=include_registry)
    if not descs and [m.strip() for m in models_arg.split(",") if m.strip()] == ["auto"]:
        print("[models] no reachable backend; falling back to the canned registry "
              "(fetch.sh will bring the weights)")
        return list(DEFAULT_MODEL_ORDER.split(",")), []
    if verbose:
        for d in descs:
            print(f"  {d['id']:<28} {d['kind']:<10} "
                  f"{'vision' if d.get('vision') else '':<7} "
                  f"[{d.get('server')}] {d.get('params') or ''} @ {d['base']}")
    tokens = [m.strip() for m in models_arg.split(",") if m.strip()]
    handles = []
    for tok in tokens:
        if tok == "auto":
            for want in kinds:
                pool = [d for d in descs if d["kind"] == ("decision" if want.startswith("d") else "generative")]
                if want.endswith("-vision") or want.endswith("vision"):
                    vpool = [d for d in pool if d.get("vision")]
                    pool = vpool + pool
                if pool:
                    handles.append(DiscoveredModel(pool[0]["id"], pool[0]))
            continue
        if tok in MODELS:
            handles.append(tok)  # canned: run through run_pass's Server path
            continue
        matches = [d for d in descs if d["id"] == tok]
        if not matches:
            matches = [d for d in descs if d["id"].startswith(tok)]
        if not matches:
            matches = [d for d in descs
                       if any(fnmatch.fnmatch(d["id"], g) for g in [tok, tok + "*"])]
        if not matches:
            raise SystemExit(f"no model matches {tok!r} on any backend; run --list-models to see "
                             "what the reachable backends serve (or fetch.sh for the canned set)")
        for d in matches[:4]:  # a prefix like 'd3' should not summon nine servers
            handles.append(DiscoveredModel(d["id"], d))
    # dedup handles by (id, base), canned entries pass through
    keyed, out = set(), []
    for h in handles:
        key = h if isinstance(h, str) else (h.loaded_id, h.base)
        if key not in keyed:
            keyed.add(key)
            out.append(h)
    return out, descs


def model_card(name, srv=None):
    """Sidecar card. Canned entries carry fetch.sh provenance; discovered
    models get their card from the descriptor, enriched by a canned match so
    origin/params/released survive discovery on an external backend."""
    if srv is not None and getattr(srv, "desc", None):
        canned = srv.desc.get("canned_match")
        card = {"name": name, "kind": srv.spec["kind"], "decision_type": srv.spec["decision_type"],
                "repo": srv.spec["repo"], "weights": srv.spec["weights"], "mmproj": None,
                "origin": srv.spec["origin"], "params": srv.spec["params"],
                "released": srv.spec["released"], "discovered": True,
                "backend": srv.desc.get("server"), "vision": srv.spec["vision"]}
        if canned and canned in MODELS:
            card["canned_match"] = canned
            card.update({k: MODELS[canned][k] for k in ("origin", "params", "released")
                         if MODELS[canned].get(k)})
            card["repo"] = MODELS[canned]["repo"]
        return card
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
             keep=False, make_request=None, extra_request=None, server_url=None, handle=None):
    """One model over one task's items.

    `model` is a canned registry name (Server path, started/attached per the
    usual rules) — or pass `handle`, a DiscoveredModel from resolve_selection,
    and only the attach path is used. items are already-prepared dicts with the
    fields make_request needs. Per item this records one JSONL row (the
    granular sidecar record) and the (task, model) level result JSON at the
    end. make_request(srv, item) returns (answers, ms, usage, request_meta); a
    raised exception is recorded as an error row for that item instead of
    aborting the pass."""
    if handle is not None:
        srv, metadata = handle, env_metadata(handle)
        return _pass(model, task, items, srv, metadata, make_request, extra_request)
    with serving(model, models_dir, llama_server, keep, server_url) as (srv, metadata):
        return _pass(model, task, items, srv, metadata, make_request, extra_request)


def _pass(model, task, items, srv, metadata, make_request, extra_request):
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
    save_result(task, model, model_card(model, srv), metadata,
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
