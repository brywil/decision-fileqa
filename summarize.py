#!/usr/bin/env python3
"""Aggregate decision-fileqa results into RESULTS.md.

Reads every results/<task>.<model>.json sidecar the ask_* scripts wrote and
emits, per task, the two tables that matter:

  the ANSWER MATRIX -- one row per (file, question), one column per model; each
  cell is the short answer form with the model's own confidence where it has
  one and a ground-truth mark (check or cross) where an expectation exists.
  Decision models carry P(yes) for noul and calibrated confidence for choice;
  the generative control has no probabilities, and prints bare answers, which
  is itself the comparison.

  the CLOCK AND TOKEN ECONOMY -- warm median and first-call latency per model,
  plus output tokens. Zero output tokens is not a rounding artifact, it is how
  a decision model differs from a chat model answering the same questions; the
  control's completion tokens make the trade-off literal.

Everything here is derived from the sidecars, so RESULTS.md can be rebuilt
after any sweep without rerunning a model.
"""

import json
from pathlib import Path

from dqa_common import DEFAULT_MODEL_ORDER, RESULT_DIR, gt_for


def cell(answer):
    if answer is None:
        return "-"
    if isinstance(answer, bool):
        return "yes" if answer else "no"
    s = str(answer)
    return s if len(s) <= 22 else s[:21] + "…"


def answer_cell(a):
    if a is None or not isinstance(a, dict):
        return "-"
    if "error" in a:
        return "ERR"
    t, v = a.get("type"), a.get("answer")
    if t is None and v is None:
        return "?"
    base = cell(v)
    if t == "noul" and a.get("prob_true") is not None:
        return f"{base} ({a['prob_true']:.2f})"
    if t == "choice" and a.get("confidence") is not None:
        return f"{base}*{a['confidence']:.2f}"
    if t == "score" and a.get("confidence") is not None:
        try:
            v = round(float(v), 2)
        except (TypeError, ValueError):
            pass
        return f"{v} (c{a['confidence']:.2f})"
    return base


def load():
    by_task, display = {}, {}
    for p in sorted(RESULT_DIR.glob("*.json")):
        if p.name == "runs.jsonl":
            continue
        task, model = p.stem.split(".", 1)  # sidecar file names are slugged
        # (_slug in dqa_common); the card carries the model's real id, which is
        # what the tables should display
        by_task.setdefault(task, {})[model] = json.loads(p.read_text())
        card_id = (by_task[task][model].get("model") or {}).get("name", model)
        display[(task, model)] = card_id
    return by_task, display


def ordered(names):
    pref = [m for m in DEFAULT_MODEL_ORDER.split(",") if m in names]
    return pref + [m for m in names if m not in pref]


def main():
    if not RESULT_DIR.exists() or not any(RESULT_DIR.glob("*.json")):
        raise SystemExit(f"no result sidecars under {RESULT_DIR}; run ask_image/ask_pdf/ask_text first")
    if not RESULT_DIR.exists() or not any(RESULT_DIR.glob("*.json")):
        raise SystemExit(f"no result sidecars under {RESULT_DIR}; run ask_image/ask_pdf/ask_text first")
    by_task, display = load()
    lines = ["# decision-fileqa results", "",
             "Rebuilt from results/ sidecars. Ground-truth marks (✓/✗) only exist for",
             "bundled samples. `*0.87` = choice confidence, `(0.63)` = P(yes); the",
             "control has no probabilities and prints bare answers.", ""]
    for task, per_model in sorted(by_task.items()):
        names = [display.get((task, m), m) for m in ordered(list(per_model))]
        lookup = {display.get((task, m), m): m for m in ordered(list(per_model))}
        first = per_model[lookup[names[0]]]["answers"]
        # One row per (file, question): answers are per-file dicts, questions are
        # intersected across models only loosely -- rows follow the reference
        # model's keys, and a model missing a question prints "-".
        lines += [f"## {task}", "",
                  "| file · question | " + " | ".join(names) + " |",
                  "|" + " --- |" * (len(names) + 1)]
        ref_files = [e["file"] for e in first]
        for ref in ref_files:
            gt = gt_for(ref)
            short_file = Path(ref).name
            ref_entry = next(e for e in first if e["file"] == ref)
            for qname, a in ref_entry["answers"].items():
                cells = []
                for m in names:
                    entry = next((e for e in per_model[lookup[m]]["answers"] if e["file"] == ref), None)
                    a2 = (entry or {}).get("answers", {}).get(qname)
                    mark = ""
                    if entry and entry.get("matched") and qname in entry["matched"]:
                        mk = entry["matched"][qname]
                        mark = " ✓" if mk else " ✗"
                    mark = mark if gt and qname in gt else ""  # marks only where truth exists
                    cells.append(answer_cell(a2) + mark)
                lines.append(f"| `{short_file}` · {qname} | " + " | ".join(cells) + " |")
        lines.append("")
        lines += [f"### {task} — clock and token economy", "",
                  "| model | requests | warm median | first call | output tokens |",
                  "|---|---:|---:|---:|---:|"]
        for m in names:
            s = per_model[lookup[m]]["seconds"]
            u = per_model[lookup[m]].get("usage") or {}
            out_tok = u.get("completion_tokens", u.get("output_tokens", "-"))
            warm = s.get('median_ms'); first = s.get('warmup_ms')
            warm = f"{warm:.0f} ms" if warm else "-"
            first = f"{first:.0f} ms" if first else "-"
            lines.append(f"| {m} | {s['n_requests']} | {warm} | {first} | {out_tok} |")
        errors = [(m, e["file"], e["answers"].get("error", "")) for m in names
                  for e in per_model[lookup[m]]["answers"]
                  if isinstance(e.get("answers"), dict) and e["answers"].get("error")]
        if errors:
            lines += ["", "**failed items**: " + "; ".join(
                f"{m}: {Path(f).name} ({err.splitlines()[0][:80]})" for m, f, err in errors)]
        lines.append("")
    out = "\n".join(lines) + "\n"
    (Path(__file__).resolve().parent / "RESULTS.md").write_text(out)
    print(out)


if __name__ == "__main__":
    main()
