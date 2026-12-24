"""Spaced-repetition quiz in the terminal (Leitner boxes), built on the cards in study/kb.py.

    python study/quiz.py                    # today's session: due cards first, then a few new ones
    python study/quiz.py --chapter 3 4      # only chapters 3 and 4  (1-7, A, D, E, X)
    python study/quiz.py --kind why bug     # only some kinds: recall number why predict bug order
    python study/quiz.py --new 20           # allow more new cards today (default 10)
    python study/quiz.py --cram 15          # 15 random cards, schedule ignored (before an exam)
    python study/quiz.py --stats            # progress per chapter
    python study/quiz.py --reset            # forget all progress

How it works. Every card lives in a box from 1 to 5. Answer it in your head (or out loud: better), press Enter
to see the answer, then grade yourself honestly:
    y  knew it        → next box (seen again after 1, 2, 4, 8, then 16 days)
    e  easy           → skip a box
    n  didn't know it → back to box 1, and asked again at the end of this session
    s  skip           q  quit (progress is saved after every card)

Why this works: retrieving an answer strengthens memory far more than rereading it (the testing effect), and
spacing the reviews out, just before you would forget, makes it last (the spacing effect). Chapters are mixed
in one session on purpose (interleaving). See docs/STUDY_SYSTEM.md.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from study.kb import CARDS, CHAPTER_ORDER, CHAPTERS, card_id  # noqa: E402

INTERVAL_DAYS = {1: 1, 2: 2, 3: 4, 4: 8, 5: 16}
KINDS = ("recall", "number", "why", "predict", "bug", "order")
KIND_LABEL = {"recall": "recall", "number": "number", "why": "explain why", "predict": "predict",
              "bug": "find the bug", "order": "put in order"}


def state_path() -> Path:
    env = os.environ.get("LLMFS_QUIZ_STATE")
    if env:
        return Path(env)
    cache = Path(os.environ.get("LLMFS_CACHE", Path.home() / ".cache" / "llm_from_scratch"))
    return cache / "quiz_state.json"


def load_state(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"cards": {}, "days": {}}


def save_state(state: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def today() -> dt.date:
    return dt.date.fromisoformat(os.environ["LLMFS_TODAY"]) if os.environ.get("LLMFS_TODAY") else dt.date.today()


def grade(entry: dict | None, answer: str, day: dt.date) -> dict:
    """Leitner update. Returns the new entry for a card."""
    entry = dict(entry or {"box": 0, "seen": 0, "wrong": 0})
    entry["seen"] += 1
    if answer == "n":
        entry["box"], entry["wrong"] = 1, entry["wrong"] + 1
    else:
        step = 2 if answer == "e" else 1
        entry["box"] = min(5, max(1, entry["box"]) + step) if entry["box"] else min(5, step + 1)
    entry["due"] = (day + dt.timedelta(days=INTERVAL_DAYS[entry["box"]])).isoformat()
    entry["last"] = day.isoformat()
    return entry


def select_cards(cards, state: dict, day: dt.date, n_new: int, cram: int | None, rng: random.Random):
    if cram:
        return rng.sample(cards, min(cram, len(cards)))
    progress = state["cards"]
    due = [c for c in cards if card_id(c) in progress and progress[card_id(c)]["due"] <= day.isoformat()]
    new = [c for c in cards if card_id(c) not in progress]
    rng.shuffle(due)
    due.sort(key=lambda c: progress[card_id(c)]["box"])        # weakest boxes first
    # new cards follow the reading order (A, 1, 2, ...) but are shuffled within the day's batch
    new.sort(key=lambda c: CHAPTER_ORDER.index(c[0]))
    fresh = new[:n_new]
    rng.shuffle(fresh)
    return due + fresh


def streak(days: dict, day: dt.date) -> int:
    n = 0
    while (day - dt.timedelta(days=n)).isoformat() in days:
        n += 1
    return n


def stats(cards, state: dict, day: dt.date) -> None:
    progress = state["cards"]
    print(f"{'chapter':58s} cards  new  box1-5             due  mastered")
    for ch in CHAPTER_ORDER:
        chunk = [c for c in cards if c[0] == ch]
        if not chunk:
            continue
        boxes = [progress[card_id(c)]["box"] for c in chunk if card_id(c) in progress]
        due = sum(1 for c in chunk if card_id(c) in progress and progress[card_id(c)]["due"] <= day.isoformat())
        dist = " ".join(f"{boxes.count(b):2d}" for b in range(1, 6))
        mastered = sum(b >= 4 for b in boxes)
        print(f"[{ch}] {CHAPTERS[ch][0]:54s} {len(chunk):5d} {len(chunk) - len(boxes):4d}  {dist}  {due:5d}  "
              f"{mastered:4d} ({100 * mastered // len(chunk)}%)")
    total = sum(1 for c in cards if card_id(c) in progress and progress[card_id(c)]["box"] >= 4)
    print(f"\nMastered (box 4-5): {total} of {len(cards)} cards · study streak: {streak(state['days'], day)} day(s)")


def ask(prompt: str) -> str:
    try:
        return input(prompt).strip().lower()
    except EOFError:
        return "q"


def run_session(session, state: dict, path: Path, day: dt.date) -> None:
    queue, again, done, correct = list(session), [], 0, 0
    total = len(queue)
    while queue:
        card = queue.pop(0)
        ch, kind, q, a = card
        print(f"\n[{done + 1}/{total}] chapter {ch} · {KIND_LABEL[kind]}")
        print(f"  {q}")
        if ask("  (answer in your head, then Enter) ") == "q":
            break
        print(f"  → {a}")
        while True:
            g = ask("  knew it? [y]es [e]asy [n]o [s]kip [q]uit: ")
            if g in ("y", "e", "n", "s", "q"):
                break
        if g == "q":
            break
        if g == "s":
            done += 1
            continue
        done += 1
        if card in again:               # a retry within the session: practice only, it stays in box 1
            continue
        cid = card_id(card)
        state["cards"][cid] = grade(state["cards"].get(cid), g, day)
        state["days"][day.isoformat()] = state["days"].get(day.isoformat(), 0) + 1
        save_state(state, path)
        correct += g != "n"
        if g == "n":
            again.append(card)
            queue.append(card)          # one more try at the end of this session
            total += 1
    if done:
        print(f"\nDone: {done} cards, {correct} known. Streak: {streak(state['days'], day)} day(s). "
              "Come back tomorrow for the due ones.")


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chapter", "-c", nargs="*", help="chapters to include (1-7, A, D, E, X)")
    parser.add_argument("--kind", "-k", nargs="*", choices=KINDS)
    parser.add_argument("--new", type=int, default=10, help="new cards allowed in this session")
    parser.add_argument("--cram", type=int, metavar="N", help="N random cards, ignoring the schedule")
    parser.add_argument("--stats", action="store_true")
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="only print which cards would be asked")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args(argv)

    path, day = state_path(), today()
    if args.reset:
        if path.exists():
            path.unlink()
        print("Progress reset.")
        return 0
    state = load_state(path)
    cards = [c for c in CARDS
             if (not args.chapter or c[0] in [x.upper() for x in args.chapter])
             and (not args.kind or c[1] in args.kind)]
    if args.stats:
        stats(cards, state, day)
        return 0
    rng = random.Random(args.seed)
    session = select_cards(cards, state, day, args.new, args.cram, rng)
    if not session:
        print("Nothing due today. Try --new 10 for new cards, or --cram 10 for a random review.")
        return 0
    if args.dry_run:
        for c in session:
            print(f"[{c[0]}] {c[1]:7s} {c[2]}")
        return 0
    print(f"{len(session)} cards today · progress file: {path}")
    run_session(session, state, path, day)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
