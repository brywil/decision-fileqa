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

from dqa_common import (DEFAULT_MODEL_ORDER, DEFAULT_MODELS_DIR, SAMPLES_DIR,
                        control_ask, load_question_spec, normalize_systemone_answers,
                        parse_attachment, parse_models, run_pass, system_one)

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
    p.add_argument("--models", default=DEFAULT_MODEL_ORDER)
    p.add_argument("--models-dir", default=DEFAULT_MODELS_DIR)
    p.add_argument("--llama-server", default=None)
    p.add_argument("--server", default=None,
                   help="attach to an ALREADY-RUNNING llama-server instead of starting one: "
                        "[NAME@]host:port (e.g. 'd1-2B@http://gpu-box:8080'); nothing is started "
                        "or stopped here, and no local llama.cpp checkout is needed")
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

    items = []
    for f in files:
        text = f.read_text(errors="replace")[:args.max_chars]
        entry = entry_for(f)
        items.append({"file": f, "state": text, "qset": entry["questions"],
                      "expected": entry["expected"], "question_ids": list(entry["questions"])})

    def make_request(srv, item):
        t0 = time.time()
        if srv.spec["kind"] == "decision":
            env = system_one(srv.base, item["state"], None, item["qset"])
            answers = normalize_systemone_answers(env["answers"])
            usage = env.get("usage") or {}
            raw = None
        else:
            answers, usage, raw = control_ask(srv.base, [], item["qset"], state=item["state"])
        ms = (time.time() - t0) * 1000
        return answers, ms, usage, {"state_chars": len(item["state"]), "images": 0,
                                    "control_reply": raw, "n_questions": len(item["qset"])}

    attachment = parse_attachment(args.server, parse_models(args.models))
    for model in parse_models(args.models):
        run_pass(model, "text" + (f".{args.tag}" if args.tag else ""), items,
                 models_dir=args.models_dir,
                 llama_server=args.llama_server, keep=args.keep_server, make_request=make_request,
                 server_url=attachment[1] if attachment else None,
                 extra_request={"max_chars": args.max_chars, "questions_spec": args.questions,
                                "files": [str(f) for f in files]})


if __name__ == "__main__":
    main()
