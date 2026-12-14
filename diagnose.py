#!/usr/bin/env python3
"""Environment check for decision-fileqa's backend discovery.

Run from the repo:  python diagnose.py            (default backend probes)
                    python diagnose.py --backend http://other-box:11434

It reports, per reachable backend, exactly what the web UI and the ask scripts
see — Ollama version, /api/tags reachability, per-model capabilities, whether
/v1/systemone is present — plus the two causes that most often produce "curl
works but the app sees nothing": proxy environment variables (urllib honors
them, curl.exe does not) and Ollama versions older than the decision-model era.
"""

import argparse, json, os, sys, urllib.request, urllib.error

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import dqa_common as c


def get(url, timeout=5, bypass_proxy=True):
    """GET with (optionally) the env proxies stripped, to expose proxy trouble."""
    handlers = []
    if bypass_proxy:
        handlers.append(urllib.request.ProxyHandler({}))
    op = urllib.request.build_opener(*handlers)
    try:
        with op.open(urllib.request.Request(url), timeout=timeout) as r:
            return r.status, r.read().decode(errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, ""
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def ollama_tuple(version):
    try:
        return tuple(int(x) for x in version.lstrip("v0.").split("."))
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0].strip())
    ap.add_argument("--backend", action="append", default=None)
    args = ap.parse_args()

    print("== environment ==")
    try:
        import PIL
        from PIL import Image
        print(f"pillow: installed {Image.__module__ and PIL.__version__}")
    except Exception:
        print("pillow: MISSING — image questions and PDF page rendering will error. "
              "Install:  py -m pip install pillow")
    proxies = {k: os.environ[k] for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
                                          "http_proxy", "https_proxy", "all_proxy") if os.environ.get(k)}
    print("proxy env:", proxies or "none set")
    print("DQA_BACKEND_URL:", os.environ.get("DQA_BACKEND_URL") or "not set")
    stack = c.pdf_stack()
    print(f"pdf route: {stack or 'MISSING (PDF questions will error)'}"
          + ("" if stack else "  -- fix: py -m pip install pypdfium2, or install poppler"))
    import shutil
    missing = [t for t in ("pdftotext", "pdftoppm") if shutil.which(t) is None]
    if missing:
        print(f"poppler: MISSING ({', '.join(missing)}) — PDF questions will error. "
              "Linux: apt install poppler-utils | macOS: brew install poppler | "
              "Windows: scoop install poppler")
    else:
        print("poppler: pdftotext + pdftoppm present")

    any_backend = False
    for base in c.backend_urls([b for b in (args.backend or []) if b]):
        url = base.rstrip("/")
        alive = get(url + "/api/version")[0] is not None or get(url + "/api/tags")[0] is not None \
            or get(url + "/v1/models")[0] is not None
        if not alive:
            continue  # dead backends print nothing instead of a wall of 404s
        any_backend = True
        print(f"\n== {base} ==")
        for path, note in (("/api/version", "ollama"), ("/api/tags", "ollama library"),
                           ("/v1/models", "openai-compatible")):
            with_proxy = get(url + path, bypass_proxy=False)
            no_proxy = get(url + path)
            if no_proxy[0] is None and with_proxy[0] is None:
                continue  # dead for both
            if no_proxy[0] is None and with_proxy[0] is not None:
                print(f"  {path}: reachable WITH the proxy but NOT direct -- this is the "
                      f"proxy trap; the app probes direct, so this backend is invisible to it")
                continue
            print(f"  {path}: HTTP {no_proxy[0]} ({note})")
            body = no_proxy[1]
            if path == "/api/version":
                try:
                    version = json.loads(body).get("version", "")
                    print(f"  ollama version: {version}" +
                          (f"  -> decision models need >= 0.35" if ollama_tuple(version) and ollama_tuple(version) < (35,) else ""))
                except Exception:
                    print("  /api/version answered but is not ollama JSON (not an ollama backend?)")
            if path == "/api/tags" and note == "ollama library":
                try:
                    models = json.loads(body).get("models", [])
                    print(f"  ollama models: {len(models)}")
                    be = c.discover_backend(url)
                    for d in (be or {}).get("models", []):
                        print(f"    {d['id']:<28} {d['kind']:<10} "
                              f"{'vision' if d.get('vision') else '':<7} caps={d.get('capabilities')}")
                    if models and be and all(d["kind"] != "decision" for d in be["models"]):
                        print("  -> every model discovered is generative; a decision model must be "
                              "pulled, e.g.: ollama pull d3:2b   (vision) or ollama pull tev1")
                except Exception as e:
                    print(f"  (could not parse /api/tags: {e})")
            if path == "/v1/models" and not any(True for _ in ()):
                pass
        # the endpoint that matters, probed with a model that actually exists here
        model_id = None
        try:
            body = get(url + "/api/tags")[1]
            model_id = (json.loads(body).get("models") or [{}])[0].get("name")
        except Exception as e:
            model_id = None
        if model_id:
            verdict, why = c._probe_systemone(url, model_id, detail=True)
            print(f"  /v1/systemone (probe with {model_id}): "
                  f"{'decision-capable' if verdict is True else ('route present, model refuses' if verdict == 'endpoint' else 'ABSENT')}")
            print(f"      detail: {why}")
        else:
            print("  /v1/systemone: not probed (no models listed)")

    if not any_backend:
        print("\nno backend answered on any candidate URL. Checks worth running:")
        print("  curl.exe http://127.0.0.1:11434/api/tags        (is Ollama up? which port?)")
        print("  ollama --version                                (needs 0.35+ for decisions)")
        print("  set the DQA_BACKEND_URL env var, or --backend http://<host>:11434")


if __name__ == "__main__":
    main()
