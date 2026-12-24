"""Search everything in this repo when you are stuck: concepts, practice cards, notebooks, docs and code.

    python study/search.py causal mask
    python study/search.py "why divide by sqrt" --chapter 3
    python study/search.py --explain lora          # everything about one concept
    python study/search.py --list                  # every concept, by chapter

Results come in three groups: DEFINITIONS (the knowledge base), WHERE TO READ (notebook sections, chapter
summaries, docs, code with file:line) and PRACTICE (quiz cards). Abbreviations such as qkv, mha, ffn, lr or bpe are expanded,
and typos get a "did you mean".

Ranking uses BM25, the classic search-engine formula: a word counts more when it is frequent in a document but
rare in the whole collection, and long documents are normalized so they do not win by sheer size. It is
implemented from scratch below (class BM25), in the spirit of the book.
"""
from __future__ import annotations

import argparse
import difflib
import math
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from study.kb import CARDS, CHAPTER_ORDER, CHAPTERS, CONCEPTS, concepts_by_id  # noqa: E402

STOP = set("a an and are as at be by can do does for from has have how i if in is it its of on or so that the "
           "their then there these this to was what when where which who why will with you your vs".split())

# query expansions: abbreviation -> words (added to the query with half weight)
EXPAND = {
    "qkv": "query key value", "mha": "multi head attention", "ffn": "feed forward", "ff": "feed forward",
    "mlp": "feed forward", "ln": "layer norm", "layernorm": "layer norm", "bpe": "byte pair encoding",
    "lr": "learning rate", "sft": "instruction fine tuning", "pe": "positional embedding", "kv": "key value",
    "ce": "cross entropy", "ppl": "perplexity", "llm": "large language model", "gpt2": "gpt 2",
    "residual": "shortcut", "skip": "shortcut", "shortcut": "residual", "finetune": "fine tune",
    "finetuning": "fine tuning", "sdpa": "scaled dot product attention", "nll": "cross entropy",
    "peft": "lora parameter efficient", "rlhf": "preference", "dpo": "preference", "eos": "endoftext",
    "pad": "padding", "sqrt": "scaled dot product", "√d_k": "scaled", "argmax": "greedy",
    "tied": "weight tying", "tying": "weight tying", "wte": "token embedding", "wpe": "positional embedding",
    "mask": "causal", "masking": "causal", "triu": "causal mask", "logit": "logits",
}
KIND_BOOST = {"concept": 1.6, "notebook": 1.25, "card": 1.0, "doc": 1.0, "code": 0.9}


def stem(word: str) -> str:
    """A tiny suffix stripper: masks/masked/masking -> mask, embeddings -> embedding, entries -> entry."""
    w = word
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    for suffix in ("ing", "ed"):
        if len(w) > len(suffix) + 3 and w.endswith(suffix):
            w = w[: -len(suffix)]
            if len(w) > 2 and w[-1] == w[-2] and w[-1] not in "ls":
                w = w[:-1]
            return w
    if len(w) > 4 and w.endswith(("ches", "shes", "sses", "xes")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [stem(w) for w in words if w not in STOP]


class BM25:
    """Okapi BM25 over a list of token lists."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avg = sum(self.len) / max(1, len(docs))
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score(self, i: int, query: dict[str, float]) -> float:
        s, tf, norm = 0.0, self.tf[i], self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
        for term, weight in query.items():
            f = tf.get(term)
            if f:
                s += weight * self.idf[term] * f * (self.k1 + 1) / (f + norm)
        return s


# ------------------------------------------------------------------------------------------ the corpus
def _notebook_sections():
    for path in sorted((ROOT / "notebooks" / "src").glob("*.py")):
        lines = path.read_text(encoding="utf-8").splitlines()
        title, start, buf = path.stem, 1, []
        for i, line in enumerate(lines, 1):
            heading = re.match(r"^# #{1,3} (.+)", line)
            if heading and buf:
                yield path, start, title, "\n".join(buf)
                buf = []
            if heading:
                title, start = heading.group(1).strip(), i
            if not line.startswith("# %%"):
                buf.append(line[2:] if line.startswith("# ") else line)
        if buf:
            yield path, start, title, "\n".join(buf)


def _doc_paths() -> list[Path]:
    # the chapter summaries count as docs; their README is only an index of them
    summaries = [p for p in sorted((ROOT / "docs" / "summaries").glob("*.md")) if p.name != "README.md"]
    return [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md")), *summaries]


def chapter_of_doc(path: Path) -> str | None:
    """A chapter summary such as docs/summaries/3-attention.md belongs to its chapter; other docs to none."""
    if path.parent.name != "summaries":
        return None
    key = path.stem.split("-", 1)[0]
    return key if key in CHAPTERS else None


def _doc_sections():
    for path in _doc_paths():
        if not path.exists() or path.name == "GLOSSARY.md":   # the glossary repeats the concepts
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        title, start, buf, in_code = path.stem, 1, [], False
        for i, line in enumerate(lines, 1):
            if line.startswith("```"):
                in_code = not in_code
            heading = None if in_code else re.match(r"^#{1,4} (.+)", line)
            if heading and buf:
                yield path, start, title, _doc_text(path, buf)
                buf = []
            if heading:
                title, start = heading.group(1).strip(), i
            buf.append(line)
        if buf:
            yield path, start, title, _doc_text(path, buf)


def _doc_text(path: Path, lines: list[str]) -> str:
    text = "\n".join(lines)
    # the summaries hold HTML for their questions (<details>) and markers for the site's figures (<!-- viz -->)
    return re.sub(r"<[^>]+>", " ", text) if chapter_of_doc(path) else text


def _code_units():
    for path in sorted((ROOT / "llm_from_scratch").glob("*.py")):
        lines = path.read_text(encoding="utf-8").splitlines()
        starts = [i for i, ln in enumerate(lines) if re.match(r"^(def|class) \w+", ln)]
        head_end = starts[0] if starts else len(lines)
        yield path, 1, f"{path.stem} (module)", "\n".join(lines[:head_end])
        for j, s in enumerate(starts):
            end = starts[j + 1] if j + 1 < len(starts) else len(lines)
            name = re.match(r"^(?:def|class) (\w+)", lines[s]).group(1)
            yield path, s + 1, f"{path.stem}.{name}", "\n".join(lines[s:end])


def chapter_of_notebook(stem: str) -> str | None:
    for ch, (_, nb) in CHAPTERS.items():
        if nb and stem == nb:
            return ch
    return None


def build_corpus():
    docs = []
    for c in CONCEPTS:
        text = " ".join([c["term"], " ".join(c["aka"]), c["short"], c["explain"], c["why"]])
        docs.append({"kind": "concept", "ch": c["ch"], "title": c["term"], "text": text, "concept": c,
                     "title_tokens": set(tokenize(c["term"] + " " + " ".join(c["aka"])))})
    for card in CARDS:
        docs.append({"kind": "card", "ch": card[0], "title": card[2], "text": card[2] + " " + card[3],
                     "card": card, "title_tokens": set(tokenize(card[2]))})
    for path, line, title, text in _notebook_sections():
        docs.append({"kind": "notebook", "ch": chapter_of_notebook(path.stem), "title": title, "text": text,
                     "path": path, "line": line, "title_tokens": set(tokenize(title))})
    for path, line, title, text in _doc_sections():
        docs.append({"kind": "doc", "ch": chapter_of_doc(path), "title": title, "text": text, "path": path, "line": line,
                     "title_tokens": set(tokenize(title))})
    for path, line, title, text in _code_units():
        docs.append({"kind": "code", "ch": None, "title": title, "text": text, "path": path, "line": line,
                     "title_tokens": set(tokenize(title.replace("_", " ").replace(".", " ")))})
    for d in docs:
        d["tokens"] = tokenize(d["text"] + " " + d["title"])
    return docs


# ------------------------------------------------------------------------------------------ searching
def make_query(text: str) -> dict[str, float]:
    query: dict[str, float] = {}
    for raw in re.findall(r"[^\s]+", text.lower()):
        for t in tokenize(raw):
            query[t] = 1.0
        expansion = EXPAND.get(raw.strip("?.,!\"'"))
        for t in tokenize(expansion or ""):
            query.setdefault(t, 0.5)
    return query


def search(query_text: str, docs=None, chapter: str | None = None, limit: int = 12):
    docs = docs if docs is not None else build_corpus()
    index = BM25([d["tokens"] for d in docs])
    query = make_query(query_text)
    if not query:
        return [], query
    phrase = query_text.lower().strip()
    scored = []
    for i, d in enumerate(docs):
        if chapter and d["ch"] not in (chapter, None):
            continue
        s = index.score(i, query)
        if s <= 0:
            continue
        s *= KIND_BOOST[d["kind"]]
        s += 1.5 * sum(w for t, w in query.items() if t in d["title_tokens"])   # title matches matter most
        if len(phrase) > 3 and phrase in d["text"].lower():
            s *= 1.3                                                             # exact phrase bonus
        scored.append((s, d))
    scored.sort(key=lambda x: -x[0])
    return [d for _, d in scored[:limit]], query


def did_you_mean(query_text: str, docs) -> list[str]:
    vocab = {t for d in docs for t in d["title_tokens"]}
    out = []
    for word in tokenize(query_text):
        if word not in vocab:
            out += difflib.get_close_matches(word, vocab, n=2, cutoff=0.75)
    return out


# ------------------------------------------------------------------------------------------ printing
class Style:
    def __init__(self, color: bool):
        self.color = color

    def __call__(self, text, code):
        return f"\033[{code}m{text}\033[0m" if self.color else text


def snippet(text: str, query: dict[str, float], width: int = 220) -> str:
    flat = re.sub(r"\s+", " ", text).strip()
    words = flat.split(" ")
    best, best_i = -1, 0
    for i in range(len(words)):
        window = words[i:i + 30]
        hits = sum(1 for w in window if stem(re.sub(r"[^a-z0-9]", "", w.lower())) in query)
        if hits > best:
            best, best_i = hits, i
    out = " ".join(words[max(0, best_i - 3):best_i + 32])
    return (out[:width] + "…") if len(out) > width else out


def highlight(text: str, query: dict[str, float], st: Style) -> str:
    def repl(m):
        word = m.group(0)
        return st(word, "1;33") if stem(word.lower()) in query else word
    return re.sub(r"[A-Za-z0-9]+", repl, text)


def where_link(c: dict) -> str:
    if not c["where"]:
        return "docs/PAPER.md (what changed after GPT-2)"
    nb, _, section = c["where"].partition(" ")
    stem_ = next(v[1] for v in CHAPTERS.values() if v[1] and v[1].startswith(nb))
    return f"notebooks/{stem_}.ipynb {section}"


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def print_results(results, query, st: Style):
    by_id = concepts_by_id()
    groups = {"DEFINITIONS": [r for r in results if r["kind"] == "concept"],
              "WHERE TO READ": [r for r in results if r["kind"] in ("notebook", "doc", "code")],
              "PRACTICE": [r for r in results if r["kind"] == "card"]}
    for name, items in groups.items():
        if not items:
            continue
        print(st(name, "1;36"))
        for r in items:
            if r["kind"] == "concept":
                c = r["concept"]
                print(f"  {st('[' + c['ch'] + ']', '2')} {st(c['term'], '1')}: {highlight(c['short'], query, st)}")
                see = ", ".join(by_id[s]["term"] for s in c["see"][:3])
                print(st(f"      study: {where_link(c)}" + (f"   ·   see also: {see}" if see else ""), "2"))
            elif r["kind"] == "card":
                ch, _, q, _ = r["card"]
                print(f"  {st('[' + ch + ']', '2')} {highlight(q, query, st)}")
            else:
                loc = f"{rel(r['path'])}:{r['line']}"
                print(f"  {st(loc, '32')}  {st(r['title'], '1')}")
                print(f"      {highlight(snippet(r['text'], query), query, st)}")
        print()
    if groups["PRACTICE"]:
        chapters = sorted({r["ch"] for r in groups["PRACTICE"]}, key=CHAPTER_ORDER.index)
        print(st(f"Practice these: python study/quiz.py --chapter {' '.join(chapters)}", "2"))


def explain(name: str, st: Style) -> int:
    by_id = concepts_by_id()
    c = by_id.get(name.lower())
    if c is None:
        terms = {x["term"].lower(): x for x in CONCEPTS}
        terms.update({a.lower(): x for x in CONCEPTS for a in x["aka"]})
        match = difflib.get_close_matches(name.lower(), list(terms), n=1, cutoff=0.5)
        if not match:
            results, _ = search(name, limit=1)
            if not results or results[0]["kind"] != "concept":
                print(f"No concept called '{name}'. Try: python study/search.py {name}")
                return 1
            c = results[0]["concept"]
        else:
            c = terms[match[0]]
    print(st(c["term"], "1;36"), st(f"[{c['ch']}] {CHAPTERS[c['ch']][0]}", "2"))
    print(f"\n{st(c['short'], '1')}\n\n{c['explain']}")
    if c["why"]:
        print(f"\n{st('Why it matters:', '1')} {c['why']}")
    if c["aka"]:
        print(f"{st('Also called:', '1')} {', '.join(c['aka'])}")
    print(f"{st('Study it in:', '1')} {where_link(c)}")
    if c["see"]:
        print(f"\n{st('Connected ideas', '1')}")
        for ref in c["see"]:
            print(f"  → {by_id[ref]['term']}: {by_id[ref]['short']}")
    results, query = search(c["term"] + " " + " ".join(c["aka"]), limit=30)
    code = [r for r in results if r["kind"] == "code"][:3]
    cards = [r for r in results if r["kind"] == "card"][:4]
    if code:
        print(f"\n{st('In the code', '1')}")
        for r in code:
            print(f"  {st(rel(r['path']) + ':' + str(r['line']), '32')}  {r['title']}")
    if cards:
        print(f"\n{st('Test yourself', '1')}")
        for r in cards:
            print(f"  ? {r['card'][2]}")
    return 0


def list_concepts(st: Style):
    for ch in CHAPTER_ORDER:
        items = [c for c in CONCEPTS if c["ch"] == ch]
        print(st(f"[{ch}] {CHAPTERS[ch][0]}", "1;36"))
        for c in items:
            print(f"  {c['id']:24s} {c['term']}")


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("query", nargs="*", help="words to search for")
    parser.add_argument("--chapter", "-c", help="limit to one chapter: 1-7, A, D, E or X")
    parser.add_argument("--limit", "-n", type=int, default=12)
    parser.add_argument("--explain", "-e", metavar="CONCEPT", help="show everything about one concept")
    parser.add_argument("--list", action="store_true", help="list all concepts")
    parser.add_argument("--no-color", action="store_true")
    args = parser.parse_args(argv)
    st = Style(color=sys.stdout.isatty() and not args.no_color)

    if args.list:
        list_concepts(st)
        return 0
    if args.explain:
        return explain(args.explain, st)
    if not args.query:
        parser.print_help()
        return 1
    text = " ".join(args.query)
    docs = build_corpus()
    results, query = search(text, docs, chapter=args.chapter.upper() if args.chapter else None, limit=args.limit)
    print(st(f'Search: "{text}"', "1") + st(f"  ({len(results)} results)", "2") + "\n")
    if not results:
        print("Nothing found.")
    else:
        print_results(results, query, st)
    suggestions = did_you_mean(text, docs)
    if suggestions:
        print(st("Did you mean: " + ", ".join(dict.fromkeys(suggestions)), "33"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
