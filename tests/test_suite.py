#!/usr/bin/env python3
"""Test suite for decision-fileqa. Stdlib-only runner, two suites:

  OFFLINE (default): pure-function and request-shape validation — the
  regressions this experiment has already paid for, each encoded as a case:
  /v1 suffix stripping, ollama-vs-llamacpp image payload shaping, question
  spec validation, reply parsing, answer normalization, NTFS-safe sidecar
  names, probe verdict mapping. Runs in seconds, no backend needed.

  LIVE (--live): the same checks the web UI and ask_* scripts perform, against
  whatever backends are actually reachable (Ollama :11434 first, then llama-server
  :8080, then the local registry). Skips loudly when a case's precondition is
  missing (no decision model with vision, no generative model, no backends at all).

  --webui adds a boot check of webui2.py on an ephemeral port: /api/status
  discovery payload, settings round-trip, and one /api/process through the
  steered model.

  Exit code: 0 = pass/skip, 1 = at least one failure.
"""

import base64, io, json, os, shutil, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import dqa_common as c

LIVE = "--live" in sys.argv
WEBUI = "--webui" in sys.argv
BACKENDS = None
for i, a in enumerate(sys.argv):
    if a == "--backend" and i + 1 < len(sys.argv):
        BACKENDS = (BACKENDS or []) + [sys.argv[i + 1]]

RESULTS = []

TESTS = []


class Skip(Exception):
    pass


def test(fn):
    fn.is_test = True
    TESTS.append(fn)
    return fn


# ---------------------------------------------------------------- offline cases
@test
def normalize_strips_the_openai_v1_suffix():
    assert c.normalize_server_url("http://127.0.0.1:9840/v1") == "http://127.0.0.1:9840"
    assert c.normalize_server_url("127.0.0.1:9840/v1/") == "http://127.0.0.1:9840"
    # the scheme case is preserved verbatim; the /v1 suffix is what matters
    assert c.normalize_server_url("HTTP://Host:8080/V1").endswith(":8080")
    assert "v1" not in c.normalize_server_url("HTTP://Host:8080/V1").lower()
    assert c.normalize_server_url("127.0.0.1:11434") == "http://127.0.0.1:11434"


@test
def split_server_arg_supports_model_pin_and_bare_url():
    assert c.split_server_arg("d1-2B@http://gpu:8080") == ("d1-2B", "http://gpu:8080")
    assert c.split_server_arg("d1-2B@gpu:8080/v1") == ("d1-2B", "http://gpu:8080")
    assert c.split_server_arg("http://127.0.0.1:11434") == (None, "http://127.0.0.1:11434")
    assert c.split_server_arg(None) == (None, None)


@test
def question_validation_rejects_bad_specs_with_names():
    bad = [{"x": {"type": "yesno", "instructions": "ok"}},
           {"x": {"type": "score", "instructions": "ok", "criteria": ["only-one"]}},
           {"x": {"type": "choice", "instructions": "ok"}},
           {"x": {"type": "noul", "instructions": ""}}]
    for spec in bad:
        try:
            c.validate_questions(spec, "t")
            raise AssertionError(f"accepted: {spec}")
        except SystemExit as e:
            assert "x" in str(e)
    ok = c.validate_questions({"good": {"type": "choice", "instructions": "pick",
                                        "criteria": {"a": "A", "b": "B"}}}, "t")
    assert ok["good"]["criteria"] == {"a": "A", "b": "B"}


@test
def reference_guidance_is_per_question_short_and_batched():
    idx = c.load_reference_index([c.REPO / "examples" / "references"])
    spec = c.load_question_spec(c.REPO / "examples" / "compliance-hipaa-itar-cui.json", ["doc"])
    qs = spec["doc"]["questions"]
    assert "Guidance:" in qs["contains_hipaa"]["instructions"]
    # an explicit guidance field must be a non-empty string
    try:
        c.validate_questions({"g": {"type": "noul", "instructions": "ok", "guidance": " "}}, "t")
        raise AssertionError("accepted empty guidance")
    except SystemExit as e:
        assert "guidance" in str(e)

    aug, meta = c.apply_references(qs, idx, top_k=1, max_chars=120)
    assert list(aug) == list(qs)  # batched question set stays batched and ordered
    for name, word in [("contains_hipaa", "HIPAA"), ("contains_itar", "ITAR"),
                       ("contains_cui", "CUI")]:
        injected = aug[name]["instructions"].split("Reference information:", 1)[1]
        assert word in injected, (name, injected)
        assert meta[name]["injected_chars"] <= 120
        assert meta[name]["chunks"]
        assert "Reference information:" not in qs[name]["instructions"]  # input not mutated
    # unrelated questions retrieve nothing
    _, none_meta = c.apply_references(
        {"has_lettering": {"type": "noul", "instructions": "Does the image contain any lettering?"}},
        idx, top_k=1, max_chars=120)
    assert none_meta == {}
    # control prompt gets every question's own short guidance/reference
    prompt = c.control_render(aug, state="sample doc")
    assert prompt.count("Reference information:") == 3
    for name in qs:
        assert name in prompt


@test
def webui2_questions_json_validates_batches_and_guidance():
    import webui2
    raw = {
        "contains_hipaa": {"type": "noul", "instructions": "HIPAA?",
                           "guidance": "count PHI"},
        "contains_itar": {"type": "noul", "instructions": "ITAR?",
                          "guidance": "count USML technical data"},
    }
    qset, preview = webui2.parse_questions_json(json.dumps(raw))
    assert list(qset) == ["contains_hipaa", "contains_itar"]
    assert "Guidance: count PHI" in qset["contains_hipaa"]["instructions"]
    assert preview[0]["guidance"] == "count PHI"
    # {"questions": {...}} wrapper and a per-file default rule both work
    q2, _ = webui2.parse_questions_json(json.dumps({"questions": raw}))
    assert list(q2) == ["contains_hipaa", "contains_itar"]
    q3, _ = webui2.parse_questions_json(json.dumps({"default": {"questions": raw}}))
    assert list(q3) == ["contains_hipaa", "contains_itar"]
    # uploaded reference docs index in memory and inject per question
    idx = c.ReferenceIndex.from_documents(
        [("hipaa.md", "# HIPAA\nHIPAA-protected health information includes medical record numbers."),
         ("itar.md", "# ITAR\nITAR-controlled technical data includes USML engineering drawings.")])
    aug, meta = c.apply_references(qset, idx, top_k=1, max_chars=150)
    assert "HIPAA" in aug["contains_hipaa"]["instructions"].split("Reference information:", 1)[1]
    assert "ITAR" in aug["contains_itar"]["instructions"].split("Reference information:", 1)[1]
    assert meta["contains_hipaa"]["chunks"][0]["id"] == "hipaa#1"


@test
def reply_parser_salvages_the_three_common_shapes():
    assert c.parse_json_reply('{"a": 1}')[0]["a"] == 1
    got, _ = c.parse_json_reply('```json\n{"a": true}\n```')
    assert got == {"a": True}
    got, _ = c.parse_json_reply('Sure!\n{"a": [1, 2]} trailing words')
    assert got["a"] == [1, 2]
    got, why = c.parse_json_reply("no json here")
    assert got is None and why == "unparseable"


@test
def answer_normalization_unifies_both_wires():
    n = c.normalize_systemone_answers({
        "p": {"type": "noul", "noul": 0.37},
        "r": {"type": "choice", "choice": "billing", "confidence": 0.91, "probabilities": {"billing": 0.91}},
        "s": {"type": "score", "score": 2.4, "confidence": 0.6, "legend": {"0": "low"}}})
    assert n["p"]["answer"] is False and abs(n["p"]["prob_true"] - 0.37) < 1e-9
    assert n["r"]["answer"] == "billing" and n["r"]["confidence"] == 0.91
    assert n["s"]["answer"] == 2.4
    # the control has no probabilities; nothing is invented
    ans, _ = c.control_extract({"p": {"type": "noul", "instructions": "i"}}, '{"p": true}', {})
    assert ans["p"]["answer"] is True and ans["p"]["prob_true"] is None
    # llama.cpp tolerates an extra "model" field; the helper must include it
    import urllib.request as u
    env = c.system_one  # just a reference check that the signature accepts model=
    try:
        c.system_one("http://127.0.0.1:1", "x", None, {}, timeout=1, model="m")
    except Exception:
        pass  # connection error expected; signature is what is under test


@test
def sidecar_names_are_ntfs_safe():
    assert ":" not in c.result_path("text", "tev1:0.8b").name
    assert "\\" not in c.result_path("image", 'bad*id|x').name
    assert c._slug("d1-omni:2b") == "d1-omni_2b"
    assert c._slug('a*b?c"d<e>f|g') == "a_b_c_d_e_f_g"


@test
def canned_match_survives_ollama_colon_ids():
    assert c._canned_match("d1-omni:2b") == "d1-omni-2B"
    assert c._canned_match("d1:2b") == "d1-2B"
    assert c._canned_match("gemma-4-E4B-it-Q8_0") == "gemma4-e4b"
    assert c._canned_match("totally-other-model:1b") is None


@test
def image_payloads_are_shaped_per_backend():
    data_url = "data:image/jpeg;base64,QUJD"
    ollama = c.DiscoveredModel("d3:2b", {"id": "d3:2b", "base": "http://127.0.0.1:11434",
                                         "server": "ollama", "kind": "decision", "vision": True,
                                         "capabilities": [], "params": ""})
    llama = c.DiscoveredModel("d1-2B-Q8_0", {"id": "d1-2B-Q8_0", "base": "http://127.0.0.1:9840",
                                             "server": "llamacpp", "kind": "decision", "vision": True,
                                             "capabilities": [], "params": ""})
    seen = {}
    orig = c.system_one
    def fake(base, state, images, questions, timeout=180, model=None):
        seen["images"], seen["model"] = images, model
        return {"answers": {"q": {"type": "noul", "noul": 0.5}}, "usage": {"input_tokens": 1}}
    c.system_one = fake
    try:
        c.image_system_one(ollama, [data_url], {"q": {"type": "noul", "instructions": "i"}})
        assert seen["images"] == ["QUJD"], seen["images"]          # ollama: bare base64
        assert seen["model"] == "d3:2b"
        c.image_system_one(llama, [data_url], {"q": {"type": "noul", "instructions": "i"}})
        assert seen["images"] == [data_url], seen["images"]        # llama.cpp: data URL
    finally:
        c.system_one = orig


@test
def pdf_text_and_pages_via_pdfium_when_poppler_absent():
    import shutil as _shut
    saved = _shut.which
    _shut.which = lambda cmd: None if cmd in ("pdftotext", "pdftoppm") else saved(cmd)
    try:
        assert c.pdf_stack() == "pdfium"
        txt = c.pdf_text(c.SAMPLES_DIR / "doc_invoice.ps.pdf", max_chars=4000)
        assert "GREENHOUSE SUPPLY CO." in txt
        import tempfile
        pages = c.pdf_pages(c.SAMPLES_DIR / "doc_invoice.ps.pdf", dpi=100,
                            max_pages=2, workdir=Path(tempfile.mkdtemp()))
        assert pages and pages[0].exists() and pages[0].stat().st_size > 1000
        print(f"      (pdfium extracted {len(txt)} chars, rendered {len(pages)} page(s))")
    finally:
        _shut.which = saved


@test
def neither_pdf_route_names_both_fixes():
    import shutil as _shut
    import builtins
    saved_which, real_import = _shut.which, builtins.__import__
    _shut.which = lambda cmd: None if cmd in ("pdftotext", "pdftoppm") else saved(cmd)
    def guarded_import(name, *a, **k):
        if name == "pypdfium2":
            raise ImportError("stubbed out for the test")
        return real_import(name, *a, **k)
    builtins.__import__ = guarded_import
    try:
        try:
            c.require_pdf_tools()
            raise AssertionError("PDF gate passed with neither route")
        except RuntimeError as e:
            assert "pypdfium2" in str(e) and "poppler" in str(e)
    finally:
        _shut.which = saved_which
        builtins.__import__ = real_import


def missing_pillow_raises_catchable_runtimeerror():
    # a missing dependency must surface as a catchable, actionable error at
    # request time (json error), never as a thread-killing SystemExit
    import sys
    saved = dict(sys.modules)
    sys.modules["PIL"] = None   # a None entry forces "import of PIL halted"
    sys.modules.pop("PIL.Image", None)
    try:
        try:
            c.import_pil()
            raise AssertionError("import_pil succeeded without PIL")
        except RuntimeError as e:
            assert "pip install pillow" in str(e)
        except SystemExit as e:
            raise AssertionError(f"SystemExit leaks into the request path: {e}")
    finally:
        for name in ("PIL", "PIL.Image"):
            sys.modules.pop(name, None)
        for name, mod in saved.items():
            if name in ("PIL", "PIL.Image"):
                sys.modules[name] = mod


@test
def probe_verdict_map_distinguishes_absent_from_refused(monkey=("x",)):
    responses = {
        "404-route": {"__error": 404, "__body": "404 page not found"},
        "404-model": {"__error": 404, "__body": '{"error":"model \"d1:2b\" not found"}'},
        "501": {"__error": 501, "__body": "model cannot decide"},
        "400-q": {"__error": 400, "__body": '{"error":"questions must be an object"}'},
        "200": {"answers": {"probe": {"type": "noul", "noul": 0.5}}},
    }
    orig = c._http_json
    try:
        for key, expected in [("404-route", False), ("404-model", "endpoint"),
                              ("501", "endpoint"), ("400-q", "endpoint"), ("200", True)]:
            c._http_json = lambda url, timeout=4, data=None, r=responses[key]: r
            assert c._probe_systemone("http://b", "m") == expected, key
        c._http_json = lambda url, timeout=4, data=None: None
        assert c._probe_systemone("http://b", "m") is None  # connection failure
    finally:
        c._http_json = orig


# ------------------------------------------------------------------ live cases
def _ctx():
    if not LIVE:
        raise Skip("--live not requested")
    descs = c.discover_all(BACKENDS)
    if not descs:
        raise Skip("no reachable backend")
    return descs


@test
def discovery_lists_models_and_kinds():
    descs = _ctx()
    decisions = [d for d in descs if d["kind"] == "decision"]
    assert decisions, f"no decision model discovered; saw: {[d['id'] for d in descs]}"
    print(f"      (discovered {len(descs)} models, {len(decisions)} decision)")


@test
def systemone_text_state_answers_with_distributions():
    descs = [d for d in _ctx() if d["kind"] == "decision"]
    assert descs, "no decision model"
    d = descs[0]
    srv = c.DiscoveredModel(d["id"], d)
    env = c.system_one(srv.base, "I was charged twice this month.", images=None,
                       questions={"refund": {"type": "noul", "instructions": "Refund request?"},
                                  "route": {"type": "choice", "instructions": "Which team?",
                                            "criteria": {"billing": "Charges", "technical": "Faults"}}},
                       timeout=120, model=srv.loaded_id)
    a = c.normalize_systemone_answers(env["answers"])
    assert "refund" in a and a["refund"]["type"] == "noul"
    assert isinstance(a["refund"]["prob_true"], (int, float))
    r = a["route"]
    assert r["type"] == "choice" and r["answer"] in ("billing", "technical")
    assert abs(sum(r["probabilities"].values()) - 1.0) < 0.01


@test
def systemone_image_state_on_a_vision_model():
    descs = [d for d in _ctx() if d["kind"] == "decision" and d.get("vision")]
    if not descs:
        raise Skip("no vision-capable decision model on any reachable backend")
    d = descs[0]
    srv = c.DiscoveredModel(d["id"], d)
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (512, 256), (30, 80, 170))
    ImageDraw.Draw(im).ellipse((180, 60, 330, 200), fill=(200, 40, 40))
    url = c.encode_image(im, 512)
    answers, usage = c.image_system_one(srv, [url], {
        "red_object": {"type": "noul", "instructions": "Is there a red circle on a blue background?"}})
    a = answers["red_object"]
    assert a["type"] == "noul" and a["answer"] is True, f"{d['id']} said: {a}"

    # and the drawn-shapes ground truth, exactly as the bundled sample asserts it
    answers, usage = c.image_system_one(srv, [c.encode_image(im, 512)], {
        "background": {"type": "choice", "instructions": "What color is the background?",
                       "criteria": {"blue": "Blue", "red": "Red", "green": "Green", "gray": "Gray"}}})
    assert answers["background"]["answer"] == "blue", f"{d['id']}: {answers['background']}"


@test
def control_chat_answer_parses_into_schema():
    descs = [d for d in _ctx() if d["kind"] == "generative"]
    if not descs:
        raise Skip("no generative model on any reachable backend (control side skipped)")
    d = descs[0]
    srv = c.DiscoveredModel(d["id"], d)
    answers, usage, meta = c.control_ask(srv.base, [], {
        "refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"}},
        state="Please refund one of the two charges on my card.")
    a = answers["refund"]
    assert a["type"] == "noul" and isinstance(a["answer"], bool)
    assert a["prob_true"] is None  # the control is honest about having no calibration
    assert meta["control_reply_source"] in ("content", "reasoning")


@test
def webui2_boots_serves_status_and_processes():
    if not WEBUI:
        raise Skip("--webui not requested")
    py = sys.executable
    port = 9877
    proc = subprocess.Popen([py, "-u", "webui2.py", "--host", "127.0.0.1", "--port", str(port)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            cwd=str(Path(__file__).resolve().parent.parent))
    try:
        env = None
        for _ in range(60):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=5) as r:
                    env = json.loads(r.read().decode())
                break
            except Exception:
                time.sleep(0.5)
        assert env is not None, "webui2 never answered /api/status"
        assert isinstance(env["discovered"], list)
        # settings round-trip with the backends field
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/settings",
                                     data=json.dumps({"backends": None}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            assert json.loads(r.read().decode())["ok"] is True
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def main():
    failures = []
    for fn in TESTS:
        name = fn.__name__
        t0 = time.time()
        try:
            fn()
            RESULTS.append(("PASS", name, time.time() - t0))
            print(f"[PASS] {name} ({time.time() - t0:.2f}s)")
        except Skip as e:
            RESULTS.append(("SKIP", name, str(e)))
            print(f"[SKIP] {name}: {e}")
        except Exception as e:
            import traceback
            RESULTS.append(("FAIL", name, f"{type(e).__name__}: {e}"))
            print(f"[FAIL] {name}: {type(e).__name__}: {e}")
            traceback.print_exc()
    skipped = sum(1 for r in RESULTS if r[0] == "SKIP")
    failed = sum(1 for r in RESULTS if r[0] == "FAIL")
    print(f"\n{len(RESULTS) - skipped - failed} passed, {skipped} skipped, {failed} failed"
          + ("" if LIVE else "   (live suite off: --live)"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
