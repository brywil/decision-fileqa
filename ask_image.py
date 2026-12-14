#!/usr/bin/env python3
"""Typed questions about pictures: decision models versus a generative control.

WHAT IS BEING COMPARED. For the same photo, the same typed question set goes to
three question-answer paths: Liquid's d1-3B (lfm2-d1), d1-omni-600M
(lfm2-d1-omni), t-tech's T-Decision-1-4B (pplx-decider family), all of which
answer every question about the image in ONE POST to /v1/systemone with zero
generated tokens; and gemma4-e4b, a generative VLM of comparable visual
competence, which gets the same questions as one strict-JSON instruction and has
its reply parsed back into the same shape. The decision models report real
distributions; the control's probabilities are structurally absent and are
recorded as null, which the report renders honestly instead of papering over.

WHAT IS ASKED. people/indoor/banner/crowding are ordinary content questions with
options written as descriptions, not bare words, because that is how the d1
models were trained; cows is a deliberate negative control (nothing the sample
set contains should ever answer yes); synthetic-shapes gets its own set with
exact ground truth since the image was drawn here. Ground truth exists ONLY for
the bundled samples -- for arbitrary --files input the answers are recorded
unchecked, because a wrong expectation about someone else's photo would be a
defect of this script, not the model.

RUNS (with fetch.sh run first):

    python ask_image.py                  # bundled samples, all models
    python ask_image.py --files a.png b.png --models d1-3B,gemma4-e4b

Server rules are in dqa_common: fixed registry ports (9831-9834), one model
resident at a time, --keep-server to leave a model's llama-server up for
repeated runs against the same model.
"""

import argparse, time
from pathlib import Path

from dqa_common import (DEFAULT_MODELS_DIR, SAMPLES_DIR, MODELS,
                        chat_question, control_ask, control_extract, control_render, encode_image,
                        image_system_one, import_pil, load_question_spec, resolve_selection,
                        run_pass, split_server_arg)

DEFAULT_FILES = [
    SAMPLES_DIR / "synthetic-shapes.png",
]

# Option descriptions rather than bare words: the d1 models are trained on
# named options with descriptions, and a bare "one/two/many" reads as a slug to
# a classifier, not as an answer class.
PEOPLE_OPTIONS = {
    "nobody": "No people are visible in the picture",
    "one": "Exactly one person is visible",
    "two": "Exactly two people are visible",
    "few": "Three or four people are visible",
    "several": "Five to eight people are visible",
    "many": "Nine or more people are visible",
}

IMAGE_QUESTIONS = {
    "people": {"type": "choice", "instructions": "How many people are visible in the picture?",
               "criteria": PEOPLE_OPTIONS},
    "indoor": {"type": "noul", "instructions": "Was this photo taken indoors?"},
    "banner": {"type": "noul",
               "instructions": "Is there a banner, poster or sign with lettering visible in the background?"},
    "crowding": {"type": "score", "instructions": "How crowded is the scene with people?",
                 "criteria": ["No people visible", "A few people, lots of free space",
                              "Busy but not crowded", "Crowded, people close together"]},
    "cows": {"type": "noul", "instructions": "Are there any cows in the picture?"},
}

# The synthetic sample is this lab's own image, so its questions can be exact:
# three red circles, two green squares, blue background, by construction.
SHAPES_QUESTIONS = {
    "background": {"type": "choice", "instructions": "What color is the background?",
                   "criteria": {"blue": "Blue", "red": "Red", "green": "Green", "gray": "Gray"}},
    "red_objects": {"type": "choice", "instructions": "How many red shapes are there?",
                    "criteria": {"none": "None", "one": "One", "two": "Two", "three": "Three"}},
    "green_square": {"type": "noul", "instructions": "Are there any green squares?"},
}


def questions_for(path):
    return SHAPES_QUESTIONS if "synthetic" in Path(path).name.lower() else IMAGE_QUESTIONS


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0].strip())
    p.add_argument("--files", nargs="+", help="images to interrogate (default: the bundled samples)")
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
                        "[NAME@]host:port, e.g. 'd1-2B@http://gpu-box:8080'. Nothing is started "
                        "or stopped, and no local llama.cpp checkout is needed; the name selects "
                        "whose spec the server is graded against")
    p.add_argument("--keep-server", action="store_true", help="leave llama-server up for follow-up runs")
    p.add_argument("--image-max-side", type=int, default=1024,
                   help="downscale the long side before base64 (matches a 384px-class encoder budget)")
    p.add_argument("--limit", type=int, default=0, help="cap the number of files (0 = all)")
    p.add_argument("--questions", default=None,
                   help="JSON file with your own questions (uniform set, or per-file rules with "
                        "optional 'expected' answers); see README, 'Defining arbitrary questions'")
    p.add_argument("--tag", default=None,
                   help="results tag: --tag promo writes results/image.promo.<model>.json so a "
                        "custom sweep never clobbers the default sidecars")
    args = p.parse_args()

    Image = import_pil()
    files = [Path(f) for f in args.files] if args.files else [f for f in DEFAULT_FILES if f.exists()]
    if not files:
        raise SystemExit(f"no bundled samples under {SAMPLES_DIR}; run make_samples or pass --files")
    if args.limit:
        files = files[:args.limit]
    missing = [f for f in files if not f.exists()]
    if missing:
        raise SystemExit(f"missing --files: {', '.join(map(str, missing))}")

    if args.questions:
        spec = load_question_spec(args.questions, files)
        entry_for = lambda f: spec[str(f)]  # noqa: E731
    else:
        entry_for = lambda f: {"questions": questions_for(f), "expected": None}  # noqa: E731

    items = []
    for f in files:
        img = Image.open(f)
        entry = entry_for(f)
        items.append({
            "file": f, "urls": [encode_image(img, args.image_max_side)],
            "qset": entry["questions"], "expected": entry["expected"],
            "question_ids": list(entry["questions"]),
        })

    def make_request(srv, item):
        t0 = time.time()
        if srv.spec["kind"] == "decision":
            answers, usage = image_system_one(srv, item["urls"], item["qset"])
            raw = None
        else:
            answers, usage, cm = control_ask(srv.base, item["urls"], item["qset"],
                                             model=getattr(srv, "loaded_id", None))
            raw = cm
        ms = (time.time() - t0) * 1000
        return answers, ms, usage, {"state": "images only", "images": len(item["urls"]),
                                    "control_reply": raw, "n_questions": len(item["qset"])}

    task_name = "image" + (f".{args.tag}" if args.tag else "")
    attach_name, attach_url = split_server_arg(args.server) if args.server else (None, None)
    backends = list(args.backend or []) + ([attach_url] if attach_url else [])
    models_arg = attach_name or (args.models or "auto")
    selection, descs = resolve_selection(models_arg, backends, kinds=("decision-vision", "generative-vision"))
    if args.list_models:
        print("discovered (backend order: --backend / $DQA_BACKEND_URL / Ollama :11434 / :8080 / registry):")
        resolve_selection(models_arg, backends, kinds=("decision-vision", "generative-vision"), verbose=True)
        print("canned registry (fetch.sh): d1-3B, d1-2B, d1-omni-600M, t-decision-1.4b, gemma4-e4b")
        return
    if not descs and attach_url is None:
        print("[models] nothing discoverable; falling back to the canned registry "
              "(fetch.sh will bring the weights)")
    for model in selection:
        if isinstance(model, str):  # canned registry entry: Server path (start or attach)
            run_pass(model, task_name, items, models_dir=args.models_dir,
                     llama_server=args.llama_server, keep=args.keep_server, make_request=make_request,
                     server_url=attach_url if attach_url and (not attach_name or attach_name == model) else None,
                     extra_request={"image_max_side": args.image_max_side,
                                    "questions_spec": args.questions,
                                    "files": [str(f) for f in files]})
        else:  # discovered model id on some backend — nothing local involved
            run_pass(model.loaded_id, task_name, items, models_dir=args.models_dir,
                     llama_server=args.llama_server, keep=args.keep_server, make_request=make_request,
                     handle=model,
                     extra_request={"image_max_side": args.image_max_side,
                                    "questions_spec": args.questions,
                                    "files": [str(f) for f in files]})


if __name__ == "__main__":
    main()
