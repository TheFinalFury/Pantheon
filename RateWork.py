#!/usr/bin/env python3
"""
agentflow - a local agentic workflow with context retrieval and per-task model routing.

Pipeline
    1. CONTEXT   Index your files/notes locally (BM25, no embeddings or extra deps).
    2. PLAN      A strong model decomposes the goal into a small dependency graph of
                 tasks, each labelled with a kind and a difficulty (1-5).
    3. ROUTE     A deterministic policy maps (kind, difficulty, context size, mode)
                 to a model tier, so cheap models do cheap work and strong models are
                 reserved for work that needs them.
    4. EXECUTE   Tasks run in parallel where the graph allows. Each task gets only
                 the context chunks relevant to it, plus its prerequisites' outputs,
                 and can call tools (search_context, read_file, write_file).
    5. VERIFY    A fast model checks each result against its acceptance criteria and
                 against the supplied context. On failure the task is retried one
                 tier up with the critique attached.
    6. SYNTHESIZE  One final pass merges the results into the deliverable.

Setup
    pip install anthropic
    export ANTHROPIC_API_KEY=sk-ant-...

Usage
    python agentflow.py "Summarise the open risks in our launch plan" --context ./docs
    python agentflow.py "Review this repo for security issues" -c ./src -c README.md --mode quality
    python agentflow.py "Draft a migration plan" -c ./notes --notes "Deadline is Mar 31" --plan-only
    python agentflow.py "anything" -c ./docs --mock            # offline demo, no API calls

Model tiers (override any with an env var, e.g. AGENTFLOW_MODEL_FAST=...)
    fast      claude-haiku-5-5    routing-level work: extraction, classification, critique, condensing
    balanced  claude-sonnet-5-5   default workhorse: writing, code, analysis
    deep      claude-opus-5-5     planning, hard reasoning, final synthesis on hard jobs
    frontier  claude-fable-5-2    opt-in only (--allow-frontier), for the hardest tasks

Outputs go to <out>/<timestamp>/: plan.json, tasks/*.md, trace.jsonl, usage.json, final.md
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

# --------------------------------------------------------------------------- #
# Models and routing policy
# --------------------------------------------------------------------------- #

TIERS = ["fast", "balanced", "deep", "frontier"]
DEFAULT_MODELS = {
    "fast": "claude-haiku-5-5",
    "balanced": "claude-sonnet-5-5",
    "deep": "claude-opus-5-5",
    "frontier": "claude-fable-5-2",
}


def model_for(tier: str) -> str:
    return os.environ.get(f"AGENTFLOW_MODEL_{tier.upper()}", DEFAULT_MODELS[tier])


KINDS = ["extract", "classify", "summarize", "transform", "write", "code", "analyze", "reason"]
# Minimum tier index per kind: judgement-heavy work never drops to the fast tier.
KIND_FLOOR = {
    "extract": 0, "classify": 0, "summarize": 0, "transform": 0,
    "write": 1, "code": 1, "analyze": 1, "reason": 1,
}
DIFFICULTY_BASE = {1: 0, 2: 0, 3: 1, 4: 2, 5: 2}  # difficulty -> tier index
MODE_CONTEXT_BUDGET = {"economy": 3000, "balanced": 6000, "quality": 12000}  # tokens of retrieved context
MAX_TOKENS = {"fast": 4096, "balanced": 8192, "deep": 8192, "frontier": 8192}


def route(task: "Task", mode: str, prompt_tokens: int, allow_frontier: bool) -> tuple[str, str]:
    """Pick a tier for a task. Returns (tier, human-readable reason)."""
    d = max(1, min(5, int(task.difficulty)))
    floor = KIND_FLOOR.get(task.kind, 1)
    idx = max(DIFFICULTY_BASE[d], floor)
    why = [f"kind={task.kind}", f"difficulty={d}"]

    if mode == "economy" and d < 5:
        new = max(floor, idx - 1)
        if new != idx:
            why.append("economy:-1")
        idx = new
    elif mode == "quality" and d >= 2 and idx < 2:
        idx += 1
        why.append("quality:+1")

    if prompt_tokens > 40_000 and idx == 0:
        idx = 1
        why.append("long-context:+1")

    if (allow_frontier and mode != "economy" and d == 5
            and task.kind in ("reason", "code", "analyze")):
        idx = 3
        why.append("frontier")

    return TIERS[idx], ", ".join(why)


def escalate(tier: str, allow_frontier: bool) -> str:
    cap = 3 if allow_frontier else 2
    return TIERS[min(TIERS.index(tier) + 1, cap)]


# --------------------------------------------------------------------------- #
# Usage tracking and tracing
# --------------------------------------------------------------------------- #

class Usage:
    def __init__(self, prices: dict[str, list[float]] | None = None):
        self.prices = prices or {}
        self.by_model: dict[str, dict[str, int]] = defaultdict(lambda: {"calls": 0, "in": 0, "out": 0})
        self.lock = threading.Lock()

    def add(self, model: str, tokens_in: int, tokens_out: int) -> None:
        with self.lock:
            m = self.by_model[model]
            m["calls"] += 1
            m["in"] += tokens_in
            m["out"] += tokens_out

    def cost(self, model: str) -> float | None:
        p = self.prices.get(model)
        if not p:
            return None
        m = self.by_model[model]
        return (m["in"] * p[0] + m["out"] * p[1]) / 1_000_000

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        total = 0.0
        priced = True
        for model, m in self.by_model.items():
            c = self.cost(model)
            out[model] = {**m, "cost_usd": c}
            if c is None:
                priced = False
            else:
                total += c
        out["_total_cost_usd"] = total if priced and self.by_model else None
        return out

    def render(self) -> str:
        lines = []
        for model, m in self.by_model.items():
            c = self.cost(model)
            cost = f"  ${c:.4f}" if c is not None else ""
            lines.append(f"  {model:<22} {m['calls']:>3} calls  {m['in']:>8} in  {m['out']:>7} out{cost}")
        return "\n".join(lines) or "  (no calls)"


class Trace:
    def __init__(self, path: Path | None, verbose: bool = True):
        self.path, self.verbose, self.lock = path, verbose, threading.Lock()
        self.t0 = time.time()

    def log(self, event: str, msg: str = "", **fields: Any) -> None:
        rec = {"t": round(time.time() - self.t0, 2), "event": event, **fields}
        with self.lock:
            if self.path:
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if self.verbose and msg:
                print(f"[{rec['t']:>6.1f}s] {msg}", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- #
# LLM backends (real + mock)
# --------------------------------------------------------------------------- #

@dataclass
class Reply:
    text: str
    tool_uses: list[dict]
    content: list[dict]
    stop_reason: str


class AnthropicLLM:
    def __init__(self, usage: Usage):
        try:
            import anthropic
        except ImportError:
            sys.exit("Missing dependency. Run: pip install anthropic")
        if not os.environ.get("ANTHROPIC_API_KEY"):
            sys.exit("ANTHROPIC_API_KEY is not set. Export it, or use --mock for an offline demo.")
        self.client = anthropic.Anthropic(max_retries=5)  # SDK backs off on 429/5xx
        self.usage = usage

    def call(self, tier: str, system: str, messages: list[dict], tools: list[dict] | None = None,
             tool_choice: dict | None = None, max_tokens: int | None = None) -> Reply:
        model = model_for(tier)
        kwargs: dict[str, Any] = dict(
            model=model, system=system, messages=messages,
            max_tokens=max_tokens or MAX_TOKENS[tier],
        )
        if tools:
            kwargs["tools"] = tools
        if tool_choice:
            kwargs["tool_choice"] = tool_choice
        resp = self.client.messages.create(**kwargs)
        self.usage.add(model, resp.usage.input_tokens, resp.usage.output_tokens)
        text, tool_uses, content = [], [], []
        for b in resp.content:
            if b.type == "text":
                text.append(b.text)
                content.append({"type": "text", "text": b.text})
            elif b.type == "tool_use":
                tool_uses.append({"id": b.id, "name": b.name, "input": b.input})
                content.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
        return Reply("".join(text), tool_uses, content, resp.stop_reason or "")


class MockLLM:
    """Offline stand-in so you can see planning, routing, escalation and outputs without an API key."""

    def __init__(self, usage: Usage):
        self.usage, self.lock = usage, threading.Lock()

    def call(self, tier, system, messages, tools=None, tool_choice=None, max_tokens=None) -> Reply:
        model = model_for(tier)
        first = messages[0]["content"]
        user = first if isinstance(first, str) else json.dumps(first)
        self.usage.add(model, (len(system) + len(user)) // 4, 120)
        forced = (tool_choice or {}).get("name")
        if forced == "submit_plan":
            plan = {"summary": "Mock plan", "tasks": [
                {"id": "t1", "title": "Extract key facts", "instruction": "Pull the key facts from the context.",
                 "kind": "extract", "difficulty": 1, "depends_on": [], "acceptance_criteria": ["Lists facts"]},
                {"id": "t2", "title": "Summarize themes", "instruction": "Summarize the main themes.",
                 "kind": "summarize", "difficulty": 2, "depends_on": [], "acceptance_criteria": ["Covers themes"]},
                {"id": "t3", "title": "Analyze risks", "instruction": "Analyze risks using t1 and t2.",
                 "kind": "analyze", "difficulty": 3, "depends_on": ["t1", "t2"], "acceptance_criteria": ["Names risks"]},
                {"id": "t4", "title": "Recommend decision", "instruction": "Reason about the best option.",
                 "kind": "reason", "difficulty": 4, "depends_on": ["t3"], "acceptance_criteria": ["Gives a recommendation"]},
            ]}
            return self._tool(forced, plan)
        if forced == "submit_verdict":
            fail = "Task id: t3" in user and "Attempt: 1 " in user
            return self._tool(forced, {"passed": not fail,
                                       "issues": ["(mock) Missing a concrete example."] if fail else []})
        head = next((l for l in user.splitlines() if l.strip()), "")[:80]
        return Reply(f"[mock output from {model}] handled: {head}", [], [], "end_turn")

    @staticmethod
    def _tool(name: str, payload: dict) -> Reply:
        tu = {"id": f"mock_{name}", "name": name, "input": payload}
        return Reply("", [tu], [{"type": "tool_use", **tu}], "tool_use")


# --------------------------------------------------------------------------- #
# Local context: loading, chunking, BM25 retrieval
# --------------------------------------------------------------------------- #

STOPWORDS = set("a an the and or of to in on for with is are was were be been it this that as at by from "
                "into than then so if not no do does did can could should would will".split())
TOKEN_RE = re.compile(r"\w+", re.UNICODE)
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", ".idea", ".mypy_cache", ".next"}
CHUNK_CHARS, OVERLAP_LINES, K1, B = 1400, 2, 1.5, 0.75


def tokenize(s: str) -> list[str]:
    return [w for w in (m.group(0).lower() for m in TOKEN_RE.finditer(s)) if len(w) > 1 and w not in STOPWORDS]


def est_tokens(s: str) -> int:
    return len(s) // 4 + 1


@dataclass
class Chunk:
    path: str
    start: int
    end: int
    text: str
    tf: Counter = field(default_factory=Counter)
    n: int = 0


class ContextStore:
    def __init__(self, paths: list[str], notes: str = "", max_file_bytes: int = 1_000_000, max_files: int = 2000):
        self.notes = notes.strip()
        self.files: dict[str, Path] = {}
        self.chunks: list[Chunk] = []
        self.skipped: list[str] = []
        self.max_file_bytes, self.max_files = max_file_bytes, max_files
        for p in paths:
            self._add_path(Path(p).expanduser())
        self._index()

    def _display(self, p: Path) -> str:
        rp = p.resolve()
        try:
            return str(rp.relative_to(Path.cwd().resolve()))
        except ValueError:
            return str(rp)

    def _add_path(self, p: Path) -> None:
        if not p.exists():
            self.skipped.append(f"{p} (not found)")
            return
        if p.is_file():
            self._add_file(p)
            return
        for root, dirs, names in os.walk(p):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
            for n in sorted(names):
                if not n.startswith("."):
                    self._add_file(Path(root) / n)

    def _add_file(self, p: Path) -> None:
        if len(self.files) >= self.max_files:
            return
        try:
            if p.stat().st_size > self.max_file_bytes:
                self.skipped.append(f"{p} (too large)")
                return
            raw = p.read_bytes()
        except OSError as e:
            self.skipped.append(f"{p} ({e})")
            return
        if b"\x00" in raw[:4096]:
            return  # binary
        text = raw.decode("utf-8", errors="replace")
        if not text.strip():
            return
        disp = self._display(p)
        self.files[disp] = p.resolve()
        path_tokens = Counter(tokenize(disp.replace("/", " ").replace(".", " ")))
        lines = [l[:2000] for l in text.splitlines()]
        start = 0
        while start < len(lines):
            end, size = start, 0
            while end < len(lines) and (size < CHUNK_CHARS or end == start):
                size += len(lines[end]) + 1
                end += 1
            body = "\n".join(lines[start:end])
            tf = Counter(tokenize(body)) + path_tokens
            self.chunks.append(Chunk(disp, start + 1, end, body, tf, sum(tf.values()) or 1))
            if end >= len(lines):
                break
            start = max(end - OVERLAP_LINES, start + 1)

    def _index(self) -> None:
        df: Counter = Counter()
        for c in self.chunks:
            df.update(c.tf.keys())
        n = len(self.chunks)
        self.avgdl = (sum(c.n for c in self.chunks) / n) if n else 1.0
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    # -- retrieval ---------------------------------------------------------- #
    def search(self, query: str, budget_tokens: int, max_chunks: int = 10) -> str:
        q = set(tokenize(query))
        if not q or not self.chunks:
            return ""
        scored = []
        for i, c in enumerate(self.chunks):
            s = 0.0
            for t in q:
                f = c.tf.get(t, 0)
                if f:
                    s += self.idf[t] * f * (K1 + 1) / (f + K1 * (1 - B + B * c.n / self.avgdl))
            if s > 0:
                scored.append((s, i))
        scored.sort(reverse=True)
        picked, used = [], 0
        for _, i in scored[: max_chunks * 4]:
            c = self.chunks[i]
            cost = est_tokens(c.text) + 20
            if used + cost > budget_tokens:
                continue
            picked.append(c)
            used += cost
            if len(picked) >= max_chunks:
                break
        picked.sort(key=lambda c: (c.path, c.start))
        return "\n\n".join(f"### {c.path}:{c.start}-{c.end}\n{c.text}" for c in picked)

    def manifest(self, limit: int = 150) -> str:
        if not self.files:
            return "(no context files)"
        items = [f"- {d}" for d in list(self.files)[:limit]]
        if len(self.files) > limit:
            items.append(f"- ... and {len(self.files) - limit} more")
        return "\n".join(items)

    def read(self, path: str, start: int = 1, end: int | None = None, max_chars: int = 20_000) -> str:
        target = self.files.get(path)
        if target is None:
            try:
                rp = Path(path).expanduser().resolve()
            except OSError:
                rp = None
            target = rp if rp in self.files.values() else None
        if target is None:
            raise ValueError(f"'{path}' is not one of the loaded context files. Use search_context or see the manifest.")
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(1, int(start or 1))
        end = min(len(lines), int(end)) if end else len(lines)
        body = "\n".join(f"{i}: {l}" for i, l in enumerate(lines[start - 1:end], start))
        return body[:max_chars] + ("\n...[truncated, request a narrower line range]" if len(body) > max_chars else "")


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #

@dataclass
class Task:
    id: str
    title: str
    instruction: str
    kind: str = "analyze"
    difficulty: int = 3
    depends_on: list[str] = field(default_factory=list)
    criteria: list[str] = field(default_factory=list)
    hint: str = ""


@dataclass
class Result:
    task_id: str
    status: str = "pending"  # ok | unverified | failed | skipped
    output: str = ""
    brief: str = ""
    tier: str = ""
    attempts: list[dict] = field(default_factory=list)


@dataclass
class Config:
    mode: str = "balanced"
    workers: int = 3
    max_retries: int = 1
    max_tasks: int = 8
    allow_frontier: bool = False


PLAN_TOOL = {
    "name": "submit_plan",
    "description": "Submit the task plan for the goal.",
    "input_schema": {
        "type": "object",
        "properties": {
            "summary": {"type": "string", "description": "One-sentence approach."},
            "tasks": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string", "description": "Short unique id such as t1, t2."},
                        "title": {"type": "string"},
                        "instruction": {"type": "string", "description": "Self-contained instructions for the worker."},
                        "kind": {"type": "string", "enum": KINDS},
                        "difficulty": {"type": "integer", "minimum": 1, "maximum": 5},
                        "depends_on": {"type": "array", "items": {"type": "string"}},
                        "acceptance_criteria": {"type": "array", "items": {"type": "string"}},
                        "context_hint": {"type": "string", "description": "Keywords to retrieve relevant context."},
                    },
                    "required": ["id", "title", "instruction", "kind", "difficulty", "acceptance_criteria"],
                },
            },
        },
        "required": ["tasks"],
    },
}

VERDICT_TOOL = {
    "name": "submit_verdict",
    "description": "Report whether the result satisfies the task.",
    "input_schema": {
        "type": "object",
        "properties": {
            "passed": {"type": "boolean"},
            "issues": {"type": "array", "items": {"type": "string"},
                       "description": "Concrete, actionable problems. Empty if passed."},
        },
        "required": ["passed", "issues"],
    },
}

WORKER_TOOLS = [
    {"name": "search_context",
     "description": "Keyword search over the user's context files. Returns the most relevant excerpts with file:line refs.",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
    {"name": "read_file",
     "description": "Read a loaded context file (optionally a line range). Paths must match the manifest.",
     "input_schema": {"type": "object", "properties": {
         "path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}},
         "required": ["path"]}},
    {"name": "write_file",
     "description": "Save a deliverable file into the run's output folder (relative path, no '..').",
     "input_schema": {"type": "object", "properties": {
         "path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}},
]


def parse_plan(raw: dict, max_tasks: int) -> list[Task]:
    tasks: list[Task] = []
    seen: set[str] = set()
    for i, t in enumerate((raw.get("tasks") or [])[:max_tasks]):
        tid = str(t.get("id") or f"t{i + 1}")
        if tid in seen:
            tid = f"{tid}_{i + 1}"
        seen.add(tid)
        kind = t.get("kind") if t.get("kind") in KINDS else "analyze"
        try:
            diff = max(1, min(5, int(t.get("difficulty", 3))))
        except (TypeError, ValueError):
            diff = 3
        tasks.append(Task(tid, str(t.get("title", tid)), str(t.get("instruction", "")), kind, diff,
                          [str(d) for d in t.get("depends_on", [])],
                          [str(c) for c in t.get("acceptance_criteria", [])],
                          str(t.get("context_hint", ""))))
    if not tasks:
        raise ValueError("plan has no tasks")
    for t in tasks:
        t.depends_on = [d for d in t.depends_on if d in seen and d != t.id]
    # cycle check (Kahn)
    indeg = {t.id: len(t.depends_on) for t in tasks}
    queue = [i for i, n in indeg.items() if n == 0]
    visited = 0
    while queue:
        cur = queue.pop()
        visited += 1
        for t in tasks:
            if cur in t.depends_on:
                indeg[t.id] -= 1
                if indeg[t.id] == 0:
                    queue.append(t.id)
    if visited != len(tasks):
        raise ValueError("plan contains a dependency cycle")
    return tasks


# --------------------------------------------------------------------------- #
# The workflow
# --------------------------------------------------------------------------- #

class Workflow:
    def __init__(self, llm, store: ContextStore, cfg: Config, run_dir: Path, trace: Trace):
        self.llm, self.store, self.cfg, self.run_dir, self.trace = llm, store, cfg, run_dir, trace
        self.goal = ""
        self.results: dict[str, Result] = {}
        (run_dir / "tasks").mkdir(parents=True, exist_ok=True)
        (run_dir / "files").mkdir(exist_ok=True)

    # ---- helpers ---------------------------------------------------------- #
    def _system(self, role: str) -> str:
        s = f"{role}\n\nOverall goal: {self.goal}"
        if self.store.notes:
            s += f"\n\nUser notes (treat as authoritative):\n{self.store.notes}"
        return s

    def _forced(self, tier: str, system: str, user: str, tool: dict, max_tokens: int = 4096) -> dict:
        r = self.llm.call(tier, system, [{"role": "user", "content": user}], tools=[tool],
                          tool_choice={"type": "tool", "name": tool["name"]}, max_tokens=max_tokens)
        for tu in r.tool_uses:
            if tu["name"] == tool["name"]:
                return tu["input"]
        raise RuntimeError(f"model did not call {tool['name']}")

    def _handlers(self) -> dict[str, Callable[..., str]]:
        out_root = (self.run_dir / "files").resolve()

        def search_context(query: str) -> str:
            return self.store.search(query, 3000) or "No matching context found."

        def read_file(path: str, start_line: int = 1, end_line: int | None = None) -> str:
            return self.store.read(path, start_line, end_line)

        def write_file(path: str, content: str) -> str:
            dest = (out_root / path).resolve()
            if not dest.is_relative_to(out_root):
                raise ValueError("path must stay inside the output folder")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")
            return f"Wrote {len(content)} chars to {dest.relative_to(self.run_dir)}"

        return {"search_context": search_context, "read_file": read_file, "write_file": write_file}

    def _tool_loop(self, tier: str, system: str, user: str, max_turns: int = 6) -> str:
        handlers = self._handlers()
        messages: list[dict] = [{"role": "user", "content": user}]
        for turn in range(max_turns):
            last = turn == max_turns - 1
            r = self.llm.call(tier, system, messages, tools=WORKER_TOOLS,
                              tool_choice={"type": "none"} if last else None)
            if r.stop_reason != "tool_use" or not r.tool_uses:
                return r.text
            messages.append({"role": "assistant", "content": r.content})
            results = []
            for tu in r.tool_uses:
                try:
                    res = {"type": "tool_result", "tool_use_id": tu["id"],
                           "content": handlers[tu["name"]](**tu["input"])}
                except Exception as e:  # report tool errors back to the model
                    res = {"type": "tool_result", "tool_use_id": tu["id"], "content": f"Error: {e}", "is_error": True}
                results.append(res)
            messages.append({"role": "user", "content": results})
        return r.text

    # ---- 1. plan ---------------------------------------------------------- #
    def plan(self, goal: str) -> list[Task]:
        self.goal = goal
        tier = "balanced" if self.cfg.mode == "economy" else "deep"
        excerpts = self.store.search(goal, MODE_CONTEXT_BUDGET[self.cfg.mode])
        system = self._system(
            "You are the planner of an agentic workflow. Break the goal into the smallest set of tasks "
            "that reliably achieves it. Workers can only see the context excerpts retrieved for their task "
            "plus outputs of tasks they depend on.")
        user = f"""## Goal
{goal}

## Available context files
{self.store.manifest()}

## Context excerpts most relevant to the goal
{excerpts or '(none)'}

## Planning rules
- Use 1 task if the goal is simple. Never more than {self.cfg.max_tasks}. Do not pad the plan.
- Each instruction must be self-contained and name the output you want.
- Use depends_on only when a task truly needs another task's output; independent tasks run in parallel.
- kind: extract/classify/summarize/transform are mechanical; write/code/analyze need judgement; reason is hard multi-step thinking.
- difficulty: 1 trivial lookup or reformat; 2 straightforward, single source; 3 multi-source synthesis or moderate code;
  4 intricate reasoning, trade-offs, ambiguity; 5 hardest, high-stakes or novel. Be honest: this decides which model runs it.
- acceptance_criteria: 1-4 concrete, checkable statements.
- context_hint: a few keywords that would find the right context."""
        err = ""
        for _ in range(2):
            raw = self._forced(tier, system, user + err, PLAN_TOOL)
            try:
                tasks = parse_plan(raw, self.cfg.max_tasks)
                break
            except ValueError as e:
                err = f"\n\nYour previous plan was invalid: {e}. Fix it."
        else:
            raise RuntimeError("planner failed to produce a valid plan")
        self.plan_summary = raw.get("summary", "")
        (self.run_dir / "plan.json").write_text(
            json.dumps({"goal": goal, "summary": self.plan_summary, "tasks": [asdict(t) for t in tasks]}, indent=2),
            encoding="utf-8")
        self.trace.log("plan", f"plan ({tier}): {len(tasks)} task(s) - {self.plan_summary}", tasks=[asdict(t) for t in tasks])
        return tasks

    def routing_preview(self, tasks: list[Task]) -> str:
        rows = []
        for t in tasks:
            tier, why = route(t, self.cfg.mode, 4000, self.cfg.allow_frontier)
            rows.append(f"  {t.id:<5} {model_for(tier):<20} {t.kind:<10} d{t.difficulty}  {t.title}  ({why})")
        return "\n".join(rows)

    # ---- 2. execute ------------------------------------------------------- #
    def _condense(self, text: str) -> str:
        if len(text) <= 6000:
            return text
        r = self.llm.call("fast", "You condense text faithfully.", [{"role": "user", "content":
            "Condense the following to at most ~600 words. Keep every number, name, decision and file:line "
            "citation. Do not add anything.\n\n" + text}], max_tokens=1500)
        return r.text or text[:6000]

    def _run_task(self, task: Task, deps: list[Result], titles: dict[str, str]) -> Result:
        res = Result(task.id)
        dep_block = "\n\n".join(f"### {d.task_id} - {titles[d.task_id]}\n{d.brief or d.output}" for d in deps)
        query = f"{task.title} {task.instruction} {task.hint}"
        context = self.store.search(query, MODE_CONTEXT_BUDGET[self.cfg.mode])
        crit = "\n".join(f"- {c}" for c in task.criteria) or "- Fully accomplishes the instruction."

        base_user = f"""# Task {task.id}: {task.title}

{task.instruction}

## Acceptance criteria
{crit}

## Outputs from prerequisite tasks
{dep_block or '(none)'}

## Retrieved context (cite as [path:lines])
{context or '(nothing retrieved; use search_context / read_file if you need more)'}
"""
        prompt_tokens = est_tokens(base_user)
        tier, why = route(task, self.cfg.mode, prompt_tokens, self.cfg.allow_frontier)
        self.trace.log("route", f"{task.id} -> {model_for(tier)} ({why})", task=task.id, tier=tier, reason=why)
        system = self._system(
            "You are a focused worker in an agentic workflow. Base claims on the provided context and prerequisite "
            "outputs, citing sources as [path:lines]. If the context does not contain what you need, search with "
            "your tools; if it still is not there, say so explicitly instead of guessing. Return only the deliverable "
            "for this task.")

        feedback = ""
        for attempt in range(self.cfg.max_retries + 1):
            user = base_user + (f"\n## Reviewer feedback on your previous attempt (fix these)\n{feedback}\n" if feedback else "")
            output = self._tool_loop(tier, system, user)
            record: dict[str, Any] = {"attempt": attempt + 1, "tier": tier, "model": model_for(tier), "chars": len(output)}
            needs_check = not (self.cfg.mode == "economy" and task.difficulty <= 2)
            if not needs_check:
                res.status = "unverified"
                res.attempts.append(record)
                res.output, res.tier = output, tier
                break
            verdict = self._forced("fast", self._system("You are a strict but fair reviewer."),
                f"""Task id: {task.id}
Attempt: {attempt + 1} of {self.cfg.max_retries + 1}

## Task
{task.instruction}

## Acceptance criteria
{crit}

## Context the worker had
{context[:20000] or '(none)'}

## Worker result
{output[:30000]}

Judge: (1) are all acceptance criteria met, (2) are claims supported by the context or prerequisite outputs rather than invented? Pass unless there is a concrete problem.""",
                VERDICT_TOOL, 1024)
            passed, issues = bool(verdict.get("passed")), [str(i) for i in verdict.get("issues", [])]
            record.update(passed=passed, issues=issues)
            res.attempts.append(record)
            res.output, res.tier = output, tier
            self.trace.log("attempt", f"{task.id} attempt {attempt + 1} on {model_for(tier)}: "
                           f"{'pass' if passed else 'FAIL - ' + '; '.join(issues)[:120]}", task=task.id, **record)
            if passed:
                res.status = "ok"
                break
            res.status = "unverified"
            feedback = "\n".join(f"- {i}" for i in issues)
            tier = escalate(tier, self.cfg.allow_frontier)

        res.brief = self._condense(res.output)
        (self.run_dir / "tasks" / f"{task.id}.md").write_text(
            f"# {task.id}: {task.title}\n\nstatus: {res.status} | model: {model_for(res.tier)} | attempts: {len(res.attempts)}\n\n{res.output}\n",
            encoding="utf-8")
        return res

    def execute(self, tasks: list[Task]) -> dict[str, Result]:
        titles = {t.id: t.title for t in tasks}
        pending = {t.id: t for t in tasks}
        running: dict[Any, Task] = {}
        with ThreadPoolExecutor(max_workers=self.cfg.workers) as pool:
            while pending or running:
                for t in list(pending.values()):
                    if not all(d in self.results for d in t.depends_on):
                        continue
                    del pending[t.id]
                    bad = [d for d in t.depends_on if self.results[d].status in ("failed", "skipped")]
                    if bad:
                        self.results[t.id] = Result(t.id, "skipped", f"Skipped: prerequisite {', '.join(bad)} failed.")
                        self.trace.log("skip", f"{t.id} skipped (prerequisite failed)", task=t.id)
                        continue
                    fut = pool.submit(self._run_task, t, [self.results[d] for d in t.depends_on], titles)
                    running[fut] = t
                if not running:
                    break
                done, _ = wait(running, return_when=FIRST_COMPLETED)
                for fut in done:
                    t = running.pop(fut)
                    try:
                        self.results[t.id] = fut.result()
                    except Exception as e:
                        self.results[t.id] = Result(t.id, "failed", f"Task failed: {e}")
                        self.trace.log("error", f"{t.id} FAILED: {e}", task=t.id, error=str(e))
        return self.results

    # ---- 3. synthesize ---------------------------------------------------- #
    def synthesize(self, tasks: list[Task]) -> str:
        if len(tasks) == 1 and self.results[tasks[0].id].status in ("ok", "unverified"):
            return self.results[tasks[0].id].output
        max_d = max(t.difficulty for t in tasks)
        tier = "deep" if (self.cfg.mode == "quality" or (max_d >= 4 and self.cfg.mode != "economy")) else "balanced"
        budget, parts = 60_000, []
        for t in tasks:
            r = self.results[t.id]
            body = r.output if len(r.output) <= budget else (r.brief or r.output[:budget])
            budget = max(2000, budget - len(body))
            flag = "" if r.status == "ok" else f"  [{r.status.upper()}: treat with caution]"
            parts.append(f"### {t.id} - {t.title}{flag}\n{body}")
        self.trace.log("synthesize", f"synthesis on {model_for(tier)}", tier=tier)
        r = self.llm.call(tier, self._system(
            "You write the final deliverable for an agentic workflow by merging task results."),
            [{"role": "user", "content": f"""Produce the final deliverable for the goal, using the task results below.

Rules:
- Lead with the answer or outcome; organise for the reader, not by task order.
- Keep [path:lines] citations from the results. Do not add facts that are not in the results.
- Resolve contradictions explicitly. Mention any task marked UNVERIFIED/FAILED/SKIPPED and what is uncertain as a result.
- Be concise.

## Task results
{chr(10).join(parts)}"""}])
        return r.text

    # ---- entry ------------------------------------------------------------ #
    def run(self, goal: str, plan_only: bool = False) -> str:
        tasks = self.plan(goal)
        print("\nPlan & routing:\n" + self.routing_preview(tasks) + "\n", file=sys.stderr)
        if plan_only:
            return ""
        self.execute(tasks)
        final = self.synthesize(tasks)
        (self.run_dir / "final.md").write_text(final, encoding="utf-8")
        print("\nOutcome:", file=sys.stderr)
        for t in tasks:
            r = self.results[t.id]
            print(f"  {t.id:<5} {r.status:<10} {model_for(r.tier) if r.tier else '-':<20} attempts={len(r.attempts)}",
                  file=sys.stderr)
        return final


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Local agentic workflow with context retrieval and model routing.")
    ap.add_argument("goal", help="What you want done ('-' reads from stdin).")
    ap.add_argument("-c", "--context", action="append", default=[], metavar="PATH",
                    help="File or folder to use as context (repeatable).")
    ap.add_argument("--notes", default="", help="Extra instructions/facts included in every prompt.")
    ap.add_argument("--mode", choices=["economy", "balanced", "quality"], default="balanced",
                    help="Cost/quality trade-off for routing (default: balanced).")
    ap.add_argument("--workers", type=int, default=3, help="Parallel tasks (default 3).")
    ap.add_argument("--max-retries", type=int, default=1, help="Escalating retries per task after a failed review.")
    ap.add_argument("--max-tasks", type=int, default=8)
    ap.add_argument("--allow-frontier", action="store_true", help="Allow the frontier tier for the hardest tasks.")
    ap.add_argument("--plan-only", action="store_true", help="Show the plan and model routing, then stop.")
    ap.add_argument("--prices", metavar="JSON", help='Optional {"model-id": [usd_per_Mtok_in, usd_per_Mtok_out]} for cost output.')
    ap.add_argument("--out", default="agentflow_runs", help="Output directory (default: agentflow_runs).")
    ap.add_argument("--mock", action="store_true", help="Offline demo with a fake model; no API calls.")
    ap.add_argument("-q", "--quiet", action="store_true")
    args = ap.parse_args(argv)

    goal = sys.stdin.read().strip() if args.goal == "-" else args.goal
    prices = json.loads(Path(args.prices).read_text()) if args.prices else None
    run_dir = Path(args.out) / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    usage = Usage(prices)
    llm = MockLLM(usage) if args.mock else AnthropicLLM(usage)
    trace = Trace(run_dir / "trace.jsonl", verbose=not args.quiet)
    store = ContextStore(args.context, args.notes)
    trace.log("context", f"context: {len(store.files)} file(s), {len(store.chunks)} chunk(s)"
              + (f"; skipped {len(store.skipped)}" if store.skipped else ""), skipped=store.skipped)
    cfg = Config(args.mode, max(1, args.workers), max(0, args.max_retries), max(1, args.max_tasks), args.allow_frontier)

    try:
        final = Workflow(llm, store, cfg, run_dir, trace).run(goal, args.plan_only)
    finally:
        (run_dir / "usage.json").write_text(json.dumps(usage.summary(), indent=2), encoding="utf-8")
        print("\nUsage:\n" + usage.render(), file=sys.stderr)
        print(f"Run folder: {run_dir}", file=sys.stderr)
    if final:
        print(final)
    return 0


if __name__ == "__main__":
    sys.exit(main())
