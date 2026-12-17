#!/usr/bin/env python3
"""Validate a course and build its single-page trainer.

Usage: python3 build.py <course_dir> [--template <index.html>] [--strict]

<course_dir> holds course.json and lessons/ (index.json + one .md per lesson).
Writes <course_dir>/index.html. Prints a report; exits 1 on errors
(and on warnings too with --strict).
"""
import html, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TEMPLATE = os.path.join(HERE, "..", "assets", "template", "index.html")

errors, warnings = [], []
def err(m): errors.append(m)
def warn(m): warnings.append(m)


def load_course(d):
    p = os.path.join(d, "course.json")
    try:
        return json.load(open(p, encoding="utf8"))
    except FileNotFoundError:
        sys.exit(f"no course.json in {d}")
    except json.JSONDecodeError as e:
        sys.exit(f"course.json is not valid JSON: {e}")


def check_course(c):
    for f in ("title", "description", "storage_key", "domains", "topics", "questions"):
        if f not in c:
            err(f"course.json: missing '{f}'")
    if errors:
        return
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", c["storage_key"]):
        err("storage_key: use lowercase letters, digits, '-', '.', '_' (it names the browser's saved progress)")
    doms, tops = c["domains"], c["topics"]
    for k, t in tops.items():
        if t.get("domain") not in doms:
            err(f"topic '{k}': domain '{t.get('domain')}' is not in domains")
    ex = c.get("exam")
    if ex:
        for f in ("questions", "minutes", "pass_target"):
            if not isinstance(ex.get(f), (int, float)):
                err(f"exam.{f} must be a number")
        if not any(d.get("weight") for d in doms.values()):
            warn("exam: no domain has a weight, so every domain gets an equal share")

    seen, longest, multi, code = {}, [], 0, 0
    for i, q in enumerate(c["questions"]):
        where = f"question {i + 1}"
        if not (isinstance(q, list) and len(q) in (4, 5)):
            err(f"{where}: must be [topic, question, options, explanation, k?]")
            continue
        t, text, opts, expl = q[:4]
        k = q[4] if len(q) == 5 else 1
        where = f"question {i + 1} ({text[:50]!r})"
        if t not in tops:
            err(f"{where}: topic '{t}' is not in topics")
        if text in seen:
            err(f"{where}: duplicate of question {seen[text] + 1}")
        seen[text] = i
        if not (isinstance(opts, list) and 2 <= len(opts) <= 9):
            err(f"{where}: needs 2 to 9 options")
            continue
        if len(set(opts)) != len(opts):
            err(f"{where}: two options are identical")
        if not isinstance(k, int) or not 1 <= k < len(opts):
            err(f"{where}: k (number of correct options) must be between 1 and {len(opts) - 1}")
            continue
        if k > 1:
            multi += 1
            if not re.search(r"choose|select|pick", text, re.I):
                warn(f"{where}: has {k} correct options but doesn't tell the reader to choose {k}")
        if text.count("```") % 2:
            err(f"{where}: unbalanced ``` code fence")
        if "```" in text:
            code += 1
        if not expl.strip():
            err(f"{where}: empty explanation")
        L = [len(o) for o in opts]
        if max(L[:k]) > max(L[k:]):
            longest.append((max(L[:k]) - max(L[k:]), where))
    n = len(c["questions"])
    share = len(longest) / n if n else 0
    if share > 0.25:
        warn(f"answer-length giveaway: the correct option is the longest in {len(longest)} of {n} questions "
             f"({share:.0%}). Lengthen wrong options in the worst ones:\n      "
             + "\n      ".join(w for _, w in sorted(longest, reverse=True)[:8]))

    counts = {t: 0 for t in tops}
    for q in c["questions"]:
        if q[0] in counts:
            counts[q[0]] += 1
    for t, n_t in counts.items():
        if n_t < 10:
            warn(f"topic '{t}' has {n_t} questions; a 10-question drill needs at least 10")
        if t not in c.get("sheets", {}):
            warn(f"topic '{t}' has no cheat sheet")
    if ex and not errors:
        pool = {d: 0 for d in doms}
        for q in c["questions"]:
            if not tops[q[0]].get("optional"):
                pool[tops[q[0]]["domain"]] += 1
        tot = sum(d.get("weight") or 1 for d in doms.values())
        for d, v in doms.items():
            need = round(ex["questions"] * (v.get("weight") or 1) / tot)
            if pool[d] < need * 2:
                warn(f"domain '{d}': {pool[d]} exam questions for a quota of about {need}; "
                     f"aim for at least twice the quota so mock exams differ")
    return {"questions": n, "multi": multi, "code": code, "longest": len(longest), "counts": counts}


def check_lessons(d, c):
    p = os.path.join(d, "lessons", "index.json")
    if not os.path.exists(p):
        warn("no lessons/index.json: the Learn tab will show an error")
        return []
    try:
        L = json.load(open(p, encoding="utf8"))
    except json.JSONDecodeError as e:
        err(f"lessons/index.json is not valid JSON: {e}")
        return []
    ids = set()
    for l in L:
        w = f"lesson '{l.get('id')}'"
        for f in ("id", "title", "domain", "topic", "minutes", "file"):
            if f not in l:
                err(f"{w}: missing '{f}'")
        if l.get("id") in ids:
            err(f"{w}: duplicate id")
        ids.add(l.get("id"))
        if l.get("domain") not in c["domains"]:
            err(f"{w}: domain '{l.get('domain')}' is not in domains")
        if l.get("topic") not in c["topics"]:
            err(f"{w}: topic '{l.get('topic')}' is not in topics")
        if l.get("file") and not os.path.exists(os.path.join(d, "lessons", l["file"])):
            err(f"{w}: file lessons/{l['file']} is missing")
        if any(k != k.lower() for k in l.get("keys", [])):
            err(f"{w}: keys must be lowercase (they are matched against lowercased question text)")
    # Same routing as lessonFor() in the page: which lesson does a missed question link to?
    routed = {l["id"]: 0 for l in L if "id" in l}
    for q in c["questions"]:
        cand = [l for l in L if l.get("topic") == q[0]]
        if not cand:
            continue
        s = (q[1] + " " + q[2][0] + " " + q[3]).lower()
        best, bs = cand[0], 0
        for l in cand:
            n = sum(1 for k in l.get("keys", []) if k in s)
            if n > bs:
                best, bs = l, n
        routed[best["id"]] += 1
    for lid, n in routed.items():
        if n == 0:
            warn(f"lesson '{lid}': no question links to it; add 'keys' words that its questions use")
    topics_with_lessons = {l.get("topic") for l in L}
    for t in c["topics"]:
        if t not in topics_with_lessons:
            warn(f"topic '{t}' has no lesson")
    return L


def build(d, c, template):
    page = open(template, encoding="utf8").read()
    data = json.dumps(c, ensure_ascii=False, separators=(",", ":"))
    data = data.replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    for ph in ("{{TITLE}}", "{{DESCRIPTION}}", "{{FOOTER_HTML}}", "/*COURSE_JSON*/null"):
        if ph not in page:
            sys.exit(f"template is missing the placeholder {ph}")
    page = (page.replace("{{TITLE}}", html.escape(c["title"]))
                .replace("{{DESCRIPTION}}", html.escape(c["description"]))
                .replace("{{FOOTER_HTML}}", c.get("footer_html", ""))
                .replace("/*COURSE_JSON*/null", data))
    out = os.path.join(d, "index.html")
    open(out, "w", encoding="utf8").write(page)
    return out


def main():
    a = sys.argv[1:]
    if not a or a[0].startswith("-"):
        sys.exit(__doc__)
    d = a[0]
    template = a[a.index("--template") + 1] if "--template" in a else DEFAULT_TEMPLATE
    c = load_course(d)
    stats = check_course(c)
    L = check_lessons(d, c) if not errors else []
    for w in warnings:
        print("  WARN ", w)
    for e in errors:
        print("  ERROR", e)
    if errors or ("--strict" in a and warnings):
        print(f"Not built: {len(errors)} errors, {len(warnings)} warnings.")
        sys.exit(1)
    out = build(d, c, template)
    print(f"Built {out}: {stats['questions']} questions ({stats['multi']} multi-answer, {stats['code']} with code), "
          f"{len(c['topics'])} topics, {len(L)} lessons. Correct option longest in {stats['longest']} questions. "
          f"{len(warnings)} warnings.")


if __name__ == "__main__":
    main()
