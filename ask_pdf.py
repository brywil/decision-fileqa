#!/usr/bin/env python3
"""Typed questions about PDF files, in two states: extracted text and page images.

WHY TWO PASSES. A PDF is both a document and a picture, and the two faces are
different experiments. The TEXT pass runs on `pdftotext -layout` output, which
is what a text pipeline would actually receive: models are tested as readers,
and a text-model decision model (none of ours is text-only, but the state is)
still has to do real work on it. The PAGE pass renders the same pages to JPEGs
with `pdftoppm` and asks the layout/appearance questions; here the multimodal
decision models and the control must answer from pixels. Question sets are
deliberately disjoint (`doc_kind`/`money` questions for text; `photograph`/
`people` for pages), so the report cannot conflate the two faces.

WHY pdftoppm AND NOT A PYTHON PDF LIB. It is already installed, it is one
subprocess per document, and it leaves nothing to argue about when a PyMuPDF
version changes its rasterization defaults under us. DPI is a flag, not a
constant, because page-image token cost is a decision-model constraint
(d1-omni-600M fits a page but cuts its state text to 896 tokens with images).

The decision models answer each page (or the whole text state) in one POST;
the control gets one strict-JSON chat prompt per page (or per document).

RUNS:

    python ask_pdf.py                       # bundled samples (invoice + photo page)
    python ask_pdf.py --files some.pdf --dpi 150 --max-pages 3
"""

import argparse, subprocess, time
from pathlib import Path

from dqa_common import (DEFAULT_MODELS_DIR, MODELS, SAMPLES_DIR,
                        pdf_pages as c_pdf_pages, pdf_text as c_pdf_text,
                        add_reference_args, apply_references,
                        chat_question, control_ask, control_extract, control_render, encode_image,
                        import_pil, image_system_one, load_question_spec, load_reference_index,
                        normalize_systemone_answers, resolve_selection,
                        run_pass, split_server_arg, system_one)

DEFAULT_FILES = [SAMPLES_DIR / "doc_invoice.ps.pdf", SAMPLES_DIR / "synthetic-shapes.pdf"]

PDF_TEXT_QUESTIONS = {
    "doc_kind": {"type": "choice", "instructions": "What kind of document is this?",
                 "criteria": {"invoice": "A bill listing purchased items and amounts",
                              "letter": "Correspondence between people or organizations",
                              "report": "A longer informational document with sections",
                              "contract": "An agreement with parties, clauses and signatures"}},
    "money": {"type": "noul", "instructions": "Does the document contain amounts of money?"},
    "due_date": {"type": "noul", "instructions": "Does it state a payment due date or deadline?"},
    "line_items": {"type": "noul",
                   "instructions": "Are there itemized line items (entries with prices that add up to a total)?"},
    "tone": {"type": "score", "instructions": "How would you describe the document's tone?",
             "criteria": ["Threatening, angry or urgent in a hostile way",
                          "Neutral and transactional",
                          "Friendly but professional",
                          "Celebratory or affectionate"]},
}

PDF_PAGE_QUESTIONS = {
    "photograph": {"type": "noul", "instructions": "Is this page mostly a photograph rather than text?"},
    "people": {"type": "choice", "instructions": "How many people are visible in the page image?",
               "criteria": {"nobody": "No people are visible",
                            "one": "Exactly one person is visible",
                            "two": "Exactly two people are visible",
                            "several": "Three or more people are visible"}},
    "cows": {"type": "noul", "instructions": "Are there any cows in the page image?"},
}


def pdf_pages(pdf, dpi, max_pages, workdir):
    """Delegates to dqa_common pdf_pages (poppler first, PDFium fallback)."""
    return c_pdf_pages(pdf, dpi=dpi, max_pages=max_pages, workdir=workdir)

def pdf_text(pdf, max_chars):
    """Delegates to dqa_common pdf_text (poppler first, PDFium fallback)."""
    return c_pdf_text(pdf, max_chars=max_chars)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0].strip())
    p.add_argument("--files", nargs="+", help="PDFs to interrogate (default: bundled samples)")
    p.add_argument("--models", default="auto",
                   help="'auto' (default: discover on the reachable backends and pick one decision "
                        "plus one generative model), canned registry names, discovered ids (exact, "
                        "prefix or glob), or a comma mix")
    p.add_argument("--backend", action="append", default=None,
                   help="backend URL to discover on (repeatable; default: $DQA_BACKEND_URL, then "
                        "Ollama on 127.0.0.1:11434, llama-server on :8080, then the local registry)")
    p.add_argument("--list-models", action="store_true",
                   help="print what every reachable backend serves and exit")
    p.add_argument("--models-dir", default=DEFAULT_MODELS_DIR)
    p.add_argument("--llama-server", default=None)
    p.add_argument("--server", default=None,
                   help="attach to an ALREADY-RUNNING llama-server instead of starting one: "
                        "[NAME@]host:port; nothing is started or stopped here, and no local "
                        "llama.cpp checkout is needed")
    p.add_argument("--keep-server", action="store_true")
    p.add_argument("--mode", choices=["both", "text", "pages"], default="both")
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument("--max-pages", type=int, default=2)
    p.add_argument("--max-chars", type=int, default=12000,
                   help="text-state cap; d1-3B's context is 32k and pages are cheap, but 12k keeps one "
                        "ubatch for all models and makes the text pass cost the same everywhere")
    p.add_argument("--questions", default=None,
                   help="JSON file with your own TEXT-state questions (uniform set, or per-file "
                        "rules with optional 'expected'); see README, 'Defining arbitrary questions'")
    p.add_argument("--page-questions", default=None,
                   help="JSON file with your own PAGE-image questions (same schema as --questions; "
                        "rules may also be keyed by the source PDF's path or basename)")
    p.add_argument("--tag", default=None,
                   help="results tag: --tag intake writes results/pdf-text.intake.<model>.json and "
                        "results/pdf-page.intake.<model>.json")
    add_reference_args(p)
    args = p.parse_args()

    files = [Path(f) for f in args.files] if args.files else [f for f in DEFAULT_FILES if f.exists()]
    missing = [f for f in files if not f.exists()]
    if missing or not files:
        raise SystemExit(f"no usable PDFs (--files or {SAMPLES_DIR}): {', '.join(map(str, missing))}")
    workdir = Path("/tmp/opencode/decision-fileqa-pages")
    workdir.mkdir(parents=True, exist_ok=True)
    ref_index = load_reference_index(args.references) if args.references else None
    ref_request = ({"references": ref_index.sources,
                    "reference_top_k": args.reference_top_k,
                    "reference_max_chars": args.reference_max_chars} if ref_index else {})
    task = ("pdf-text", "pdf-page")
    if args.tag:
        task = tuple(f"{t}.{args.tag}" for t in task)
    attach_name, attach_url = split_server_arg(args.server) if args.server else (None, None)
    backends = list(args.backend or []) + ([attach_url] if attach_url else [])
    models_arg = attach_name or (args.models or "auto")
    selection, descs = resolve_selection(models_arg, backends, kinds=("decision-vision", "generative-vision"))
    if args.list_models:
        print("discovered (backend order: --backend / $DQA_BACKEND_URL / Ollama :11434 / :8080 / registry):")
        resolve_selection(models_arg, backends, kinds=("decision-vision", "generative-vision"), verbose=True)
        print("canned registry (fetch.sh): " + ", ".join(MODELS))
        return
    if not descs and attach_url is None:
        print("[models] nothing discoverable; falling back to the canned registry "
              "(fetch.sh will bring the weights)")

    for model in selection:
        # ---- pass 1: text state ------------------------------------------------
        # keep=True only when the page pass will reuse the server; otherwise the
        # run below owns the whole lifecycle itself.
        keep_text = args.keep_server or args.mode == "both"
        if args.mode in ("both", "text"):
            spec = load_question_spec(args.questions, files) if args.questions else None
            text_items = []
            for pdf in files:
                txt = pdf_text(pdf, args.max_chars)
                entry = spec[str(pdf)] if spec else {"questions": PDF_TEXT_QUESTIONS, "expected": None}
                qset, ref_meta = entry["questions"], {}
                if ref_index is not None:
                    qset, ref_meta = apply_references(entry["questions"], ref_index,
                                                      top_k=args.reference_top_k,
                                                      max_chars=args.reference_max_chars)
                text_items.append({"file": pdf, "state": txt, "qset": qset,
                                   "expected": entry["expected"],
                                   "question_ids": list(qset), "ref_meta": ref_meta})

            def make_request(srv, item):
                t0 = time.time()
                if srv.spec["kind"] == "decision":
                    env = system_one(srv.base, item["state"], None, item["qset"])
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

            if isinstance(model, str):  # canned entry: Server path (start or attach)
                run_pass(model, task[0], text_items, models_dir=args.models_dir,
                         llama_server=args.llama_server, keep=keep_text, make_request=make_request,
                         server_url=attach_url if attach_url and (not attach_name or attach_name == model) else None,
                         extra_request={"mode": "text-state", "max_chars": args.max_chars,
                                        "questions_spec": args.questions,
                                        "files": [str(f) for f in files], **ref_request})
            else:  # discovered model id on some backend — nothing local involved
                run_pass(model.loaded_id, task[0], text_items, models_dir=args.models_dir,
                         llama_server=args.llama_server, keep=False, make_request=make_request,
                         handle=model,
                         extra_request={"mode": "text-state", "max_chars": args.max_chars,
                                        "questions_spec": args.questions,
                                        "files": [str(f) for f in files], **ref_request})

        # ---- pass 2: page images ------------------------------------------------
        if args.mode in ("both", "pages"):
            page_items = []
            Image = import_pil()
            for pdf in files:
                for page in pdf_pages(pdf, args.dpi, args.max_pages, workdir):
                    entry = None
                    if args.page_questions:
                        spec = load_question_spec(args.page_questions, [page],
                                                  aliases={str(page): str(pdf)})
                        entry = spec[str(page)]
                    qset = (entry or {}).get("questions", PDF_PAGE_QUESTIONS)
                    ref_meta = {}
                    if ref_index is not None:
                        qset, ref_meta = apply_references(qset, ref_index,
                                                          top_k=args.reference_top_k,
                                                          max_chars=args.reference_max_chars)
                    page_items.append({"file": page, "qset": qset,
                                       "expected": (entry or {}).get("expected"),
                                       "question_ids": list(qset),
                                       "ref_meta": ref_meta,
                                       "urls": [encode_image(Image.open(page), 1024)],
                                       "pdf": pdf,
                                       "gt_file": str(pdf)})

            def make_request(srv, item):
                t0 = time.time()
                if srv.spec["kind"] == "decision":
                    answers, usage = image_system_one(srv, item["urls"], item["qset"])
                    raw = None
                else:
                    answers, usage, raw = control_ask(srv.base, item["urls"], item["qset"],
                                                      model=getattr(srv, "loaded_id", None))
                ms = (time.time() - t0) * 1000
                meta = {"state": "page image", "images": 1,
                        "source_pdf": str(item["pdf"]),
                        "control_reply": raw, "n_questions": len(item["qset"])}
                if item.get("ref_meta"):
                    meta["references_used"] = item["ref_meta"]
                return answers, ms, usage, meta

            # the LAST run_pass cleans up the server it started; --keep from a
            # previous pass means this one reuses it, so no reload in between
            if isinstance(model, str):  # canned entry: Server path (start or attach; --keep ends it)
                run_pass(model, task[1], page_items, models_dir=args.models_dir,
                         llama_server=args.llama_server, keep=args.keep_server, make_request=make_request,
                         server_url=attach_url if attach_url and (not attach_name or attach_name == model) else None,
                         extra_request={"mode": "page-images", "dpi": args.dpi, "max_pages": args.max_pages,
                                        "page_questions_spec": args.page_questions,
                                        "files": [str(f) for f in files], **ref_request})
            else:  # discovered model id — the backend is foreign; no lifecycle here
                run_pass(model.loaded_id, task[1], page_items, models_dir=args.models_dir,
                         llama_server=args.llama_server, keep=False, make_request=make_request,
                         handle=model,
                         extra_request={"mode": "page-images", "dpi": args.dpi, "max_pages": args.max_pages,
                                        "page_questions_spec": args.page_questions,
                                        "files": [str(f) for f in files], **ref_request})


if __name__ == "__main__":
    main()
