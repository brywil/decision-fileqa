#!/usr/bin/env python3
"""Typed questions about plain text files: decision models versus a control.

The state here is the file itself -- `pdftotext` and image encoders are out of
the picture, so this is the cleanest look at what the decision models can do as
READERS: topic classification as a `choice`, groundable facts and their absence
as `noul` (mentions_seed is true only for the greenhouse notes; mentions_version
only for the changelog), and how formal the writing is as an ordered `score`.
One file, one POST, every question answered in it; the generative control gets
the same instruction shape it gets for pictures, minus the attachments.

Ground truth again exists only for the bundled samples (dqa_common.EXPECTED).
Arbitrary --files inputs are recorded and timestamped but not marked against
any expectation, so nobody mistakes a hunch for a measured fact.

RUNS:

    python ask_text.py
    python ask_text.py --files README.md ~/notes/whatever.txt --max-chars 20000
"""

import argparse, time
from pathlib import Path

from dqa_common import (DEFAULT_MODELS_DIR, MODELS, SAMPLES_DIR,
                        add_reference_args, apply_references, control_ask, load_question_spec,
                        load_reference_index, normalize_systemone_answers,
                        resolve_selection, run_pass, split_server_arg, system_one)

DEFAULT_FILES = [SAMPLES_DIR / "greenhouse-notes.md", SAMPLES_DIR / "changelog-1.4.2.txt"]

TEXT_QUESTIONS = {
    "topic": {"type": "choice", "instructions": "What is this file about?",
              "criteria": {"greenhouse-gardening": "Growing plants, seeds, garden maintenance",
                           "software-changelog": "Versioned software release notes",
                           "image-generation": "Generating images with machine learning models",
                           "news-article": "Current events reporting"}},
    "mentions_seed": {"type": "noul", "instructions": "Does the file mention seeds, as in planting?"},
    "mentions_version": {"type": "noul",
                         "instructions": "Does the file mention a numbered software version, like 1.4.2?"},
    "mentions_llm": {"type": "noul",
                     "instructions": "Does the file mention an LLM, a language model or AI text generation?"},
    "formality": {"type": "score", "instructions": "How formal is the writing?",
                  "criteria": ["Very informal, personal notes",
                               "Casual working notes for a household or lab",
                               "Standard professional documentation",
                               "Formal, legal or marketing prose"]},
}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0].strip())
    p.add_argument("--files", nargs="+", help="text files to interrogate (default: bundled samples)")
    p.add_argument("--models", default="auto",
                   help="'auto' (default: discover on the reachable backends and pick one decision "
                        "plus one generative model), canned registry names, discovered ids (exact, "
                        "prefix or glob, e.g. d3), or a comma mix")
    p.add_argument("--backend", action="append", default=None,
                   help="backend URL to discover on (repeatable; default: $DQA_BACKEND_URL, then "
                        "Ollama on 127.0.0.1:11434, llama-server on :8080, then the local registry)")
    p.add_argument("--list-models", action="store_true",
                   help="print what every reachable backend serves and exit")
    p.add_argument("--models-dir", default=DEFAULT_MODELS_DIR)
    p.add_argument("--llama-server", default=None)
    p.add_argument("--server", default=None,
                   help="attach to an ALREADY-RUNNING llama-server instead of starting one: "
                        "[MODEL@]host:port, e.g. 'd1-2B@http://gpu-box:8080' (pins that canned "
                        "model) — or a bare URL, which is also added to backend discovery. "
                        "Nothing is started or stopped; no local llama.cpp needed")
    p.add_argument("--keep-server", action="store_true")
    p.add_argument("--max-chars", type=int, default=12000,
                   help="state cap; all four models fit 12k with a large margin and it keeps the")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--questions", default=None,
                   help="JSON file with your own questions (uniform set, or per-file rules with "
                        "optional 'expected' answers); see README, 'Defining arbitrary questions'")
    p.add_argument("--tag", default=None,
                   help="results tag: --tag intake writes results/text.intake.<model>.json so a "
                        "custom sweep never clobbers the default sidecars")
    add_reference_args(p)
    args = p.parse_args()

    files = [Path(f) for f in args.files] if args.files else [f for f in DEFAULT_FILES if f.exists()]
    if args.limit:
        files = files[:args.limit]
    missing = [f for f in files if not f.exists()]
    if not files or missing:
        raise SystemExit(f"no usable text files ({SAMPLES_DIR} or --files); missing: "
                         f"{', '.join(map(str, missing))}")

    if args.questions:
        spec = load_question_spec(args.questions, files)
        entry_for = lambda f: spec[str(f)]  # noqa: E731
    else:
        entry_for = lambda f: {"questions": TEXT_QUESTIONS, "expected": None}  # noqa: E731
    ref_index = load_reference_index(args.references) if args.references else None

    items = []
    for f in files:
        text = f.read_text(errors="replace")[:args.max_chars]
        entry = entry_for(f)
        qset, ref_meta = entry["questions"], {}
        if ref_index is not None:
            qset, ref_meta = apply_references(entry["questions"], ref_index,
                                              top_k=args.reference_top_k,
                                              max_chars=args.reference_max_chars)
        items.append({"file": f, "state": text, "qset": qset,
                      "expected": entry["expected"], "question_ids": list(qset),
                      "ref_meta": ref_meta})

    def make_request(srv, item):
        t0 = time.time()
        if srv.spec["kind"] == "decision":
            env = system_one(srv.base, item["state"], None, item["qset"],
                             model=getattr(srv, "loaded_id", None))
            answers = normalize_systemone_answers(env["answers"])
            usage = env.get("usage") or {}
            raw = None
        else:
            answers, usage, raw = control_ask(srv.base, [], item["qset"], state=item["state"],
                                              model=getattr(srv, "loaded_id", None))
        ms = (time.time() - t0) * 1000
        meta = {"state_chars": len(item["state"]), "images": 0,
                "control_reply": raw, "n_questions": len(item["qset"])}
        if item.get("ref_meta"):
            meta["references_used"] = item["ref_meta"]
        return answers, ms, usage, meta

    if args.list_models:
        print("discovered (backend order: --backend / $DQA_BACKEND_URL / Ollama :11434 / :8080 / registry):")
        resolve_selection("auto", list(args.backend or []), kinds=("decision-vision", "generative"),
                          verbose=True)
        print("canned registry (fetch.sh): " + ", ".join(MODELS))
        return

    attach_name, attach_url = split_server_arg(args.server) if args.server else (None, None)
    backends = list(args.backend or []) + ([attach_url] if attach_url else [])
    models_arg = attach_name or (args.models or "auto")
    selection, descs = resolve_selection(models_arg, backends, kinds=("decision-vision", "generative"))
    if not descs and attach_url is None:
        print("[models] nothing discoverable; falling back to the canned registry "
              "(fetch.sh will bring the weights)")
    ref_request = ({"references": ref_index.sources,
                    "reference_top_k": args.reference_top_k,
                    "reference_max_chars": args.reference_max_chars} if ref_index else {})
    task_name = "text" + (f".{args.tag}" if args.tag else "")
    for model in selection:
        if isinstance(model, str):  # canned registry entry: Server path (start or attach)
            run_pass(model, task_name, items,
                     models_dir=args.models_dir,
                     llama_server=args.llama_server, keep=args.keep_server, make_request=make_request,
                     server_url=attach_url if attach_url and (not attach_name or attach_name == model) else None,
                     extra_request={"max_chars": args.max_chars, "questions_spec": args.questions,
                                    "files": [str(f) for f in files], **ref_request})
        else:  # discovered model id on some backend — nothing local involved
            run_pass(model.loaded_id, task_name, items,
                     models_dir=args.models_dir,
                     llama_server=args.llama_server, keep=args.keep_server, make_request=make_request,
                     handle=model,
                     extra_request={"max_chars": args.max_chars, "questions_spec": args.questions,
                                    "files": [str(f) for f in files], **ref_request})


if __name__ == "__main__":
    main()
