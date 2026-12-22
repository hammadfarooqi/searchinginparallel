"""Turn rules shared by the training loop (training/agent_loop.py) and the eval loop (agent/run_agent.py)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

OPEN, CLOSE = "<tool_call>", "</tool_call>"
ANSWER_RE = re.compile(r"<answer>((?:(?!<answer>).)*?)</answer>", re.S)
SEARCH_TOOLS = ("semantic_search", "keyword_search")
READ_TOOL = "read_chunk"
END_MARKERS = ("<|im_end|>", "<|endoftext|>")
VIOLATIONS = ("ended_im_start", "invalid_call", "text_after_calls", "typed_tool_response",
              "answer_with_calls")
LAST_TURN_NOTE = ("This is your last turn. You must answer in this turn. "
                  "Tool calls in this turn will not run.")


@dataclass
class Block:
    index: int
    body: str
    tool: str | None = None
    args: dict | None = None
    status: str = "pending"


@dataclass
class TurnPlan:
    blocks: list
    answer_text: str | None
    n_answer_tags: int
    calls_written: int
    last_turn: bool
    rejected_answer: str | None = None

    @property
    def ends_trajectory(self) -> bool:
        return (self.answer_text is not None or self.rejected_answer is not None
                or not self.blocks or self.last_turn)


def split_blocks(text: str) -> list:
    return [part.split(CLOSE, 1)[0].strip() for part in text.split(OPEN)[1:]]


def parse_block(index: int, body: str, tool_names: list) -> Block:
    block = Block(index=index, body=body)
    try:
        obj = json.loads(body)
    except (ValueError, RecursionError):
        block.status = "bad_json"
        return block
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
        block.status = "bad_json"
        return block
    block.tool = obj["name"]
    args = obj.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except (ValueError, RecursionError):
            block.status = "bad_json"
            return block
    if not isinstance(args, dict):
        block.status = "bad_json"
        return block
    try:
        json.dumps(args)
    except (ValueError, TypeError, RecursionError):
        block.status = "bad_json"
        return block
    block.args = args
    if block.tool not in tool_names:
        block.status = "unknown_tool"
    return block


def strip_end_markers(text: str) -> str:
    text = text.rstrip()
    while True:
        for marker in END_MARKERS:
            if text.endswith(marker):
                text = text[: -len(marker)].rstrip()
                break
        else:
            return text


def plan_turn(text: str, cap: int, tool_names: list, last_turn: bool = False) -> TurnPlan:
    text = strip_end_markers(text)
    answers = ANSWER_RE.findall(text)
    answer_text = answers[-1].strip() if answers else None
    blocks = [parse_block(i, body, tool_names) for i, body in enumerate(split_blocks(text))]
    rejected_answer = None
    if answer_text is not None and blocks:
        rejected_answer, answer_text = answer_text, None
    for block in blocks:
        if rejected_answer is not None or answer_text is not None:
            block.status = "not_run_answer"
        elif last_turn:
            block.status = "not_run_last_turn"
        elif block.index >= cap:
            block.status = "skipped_cap"
    return TurnPlan(blocks, answer_text, text.count("<answer>"), len(blocks), last_turn,
                    rejected_answer)


def turn_violations(raw_text: str, plan: TurnPlan, ended_by) -> list:
    text = strip_end_markers(raw_text)
    found = set()
    if ended_by == "im_start":
        found.add("ended_im_start")
    if any(b.status in ("bad_json", "unknown_tool") for b in plan.blocks):
        found.add("invalid_call")
    if plan.blocks and CLOSE in text and text.rsplit(CLOSE, 1)[1].strip():
        found.add("text_after_calls")
    if "<tool_response>" in text:
        found.add("typed_tool_response")
    if plan.rejected_answer is not None:
        found.add("answer_with_calls")
    return [v for v in VIOLATIONS if v in found]


_DECODER = json.JSONDecoder()
_NAME_ARGS = re.compile(r'\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"arguments"\s*:\s*')


def _first_object(inner: str):
    s = inner.strip().lstrip(">").strip()
    i = s.find("{")
    if i < 0:
        return None
    s = s[i:]
    try:
        try:
            obj, end = _DECODER.raw_decode(s)
            return json.dumps(obj, ensure_ascii=False), s[end:]
        except ValueError:
            pass
        for extra in ("}", "}}"):
            try:
                obj, _ = _DECODER.raw_decode(s.rstrip() + extra)
                return json.dumps(obj, ensure_ascii=False), ""
            except ValueError:
                continue
        m = _NAME_ARGS.match(s)
        if m:
            try:
                args, end = _DECODER.raw_decode(s[m.end():])
            except ValueError:
                return None
            if isinstance(args, dict):
                return json.dumps({"name": m.group(1), "arguments": args}, ensure_ascii=False), s[m.end() + end:]
    except (RecursionError, TypeError, ValueError):
        return None
    return None


def repair_text(raw_text: str, tool_names: list):
    """Tolerant parser: fixes format slips without changing any tool name, argument or answer.
    Returns None when the turn cannot be repaired."""
    body = strip_end_markers(raw_text)
    while body.endswith("<|im_start|>"):
        body = strip_end_markers(body[: -len("<|im_start|>")])
    if OPEN in body and "<answer>" in body:
        return None
    if "<tool_response>" in body:
        body = body.split("<tool_response>", 1)[0].rstrip()
    if OPEN not in body:
        return body
    pre, *parts = body.split(OPEN)
    fixed = []
    for part in parts:
        inner = part.split(CLOSE, 1)[0]
        if not inner.strip().lstrip(">").strip():
            continue
        got = _first_object(inner)
        if got is None:
            return None
        c, junk = got
        if '"name"' in junk or parse_block(0, c, tool_names).status != "pending":
            return None
        fixed.append(c)
    if not fixed:
        return pre.rstrip()
    return pre + "".join(f"{OPEN}\n{c}\n{CLOSE}\n" for c in fixed).rstrip("\n")


def plan_and_check(raw_text: str, cap: int, tool_names: list, last_turn: bool, ended_by):
    """(plan, violations, raw_violations, repaired)."""
    plan = plan_turn(raw_text, cap, tool_names, last_turn=last_turn)
    raw_violations = turn_violations(raw_text, plan, ended_by)
    if not raw_violations:
        return plan, [], [], False
    fixed = repair_text(raw_text, tool_names)
    if fixed is None:
        return plan, raw_violations, raw_violations, False
    fixed_plan = plan_turn(fixed, cap, tool_names, last_turn=last_turn)
    if turn_violations(fixed + "<|im_end|>", fixed_plan, "im_end"):
        return plan, raw_violations, raw_violations, False
    return fixed_plan, [], raw_violations, True


def skip_text(cap: int) -> str:
    return f"skipped: at most {cap} call{'s' if cap != 1 else ''} per turn"


def error_text(block: Block, tool_names: list) -> str:
    if block.status == "unknown_tool":
        return f"Error: unknown tool '{block.tool}'. Available tools: {', '.join(tool_names)}."
    return ('Error: this tool call is not valid JSON of the form '
            '{"name": <tool name>, "arguments": {...}}.')


def countdown_note(turns_done: int, max_turns: int) -> str:
    left = max_turns - turns_done
    return LAST_TURN_NOTE if left == 1 else f"Turns left: {left}."


def with_note(texts: list, note: str) -> list:
    return texts[:-1] + [texts[-1] + "\n\n" + note] if texts else texts


def truncate_middle(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + "...(truncated)..." + text[-half:]


def credited_titles(hits: list, text: str) -> list:
    return [h["title"] for h in hits
            if f"Chunk ID: {h['chunk_id']} | Title: {h['title']}" in text]


def call_record(block: Block, status: str, text: str, hits: list, delivered: bool) -> dict:
    credited = credited_titles(hits, text) if (delivered and status == "ok") else []
    return {
        "index": block.index,
        "tool": block.tool,
        "args": block.args,
        "status": status,
        "delivered": bool(delivered),
        "surfaced_titles": credited if block.tool in SEARCH_TOOLS else [],
        "read_titles": credited if block.tool == READ_TOOL else [],
        "hits": [{"chunk_id": h["chunk_id"], "title": h["title"]} for h in hits],
    }


def not_run_record(block: Block) -> dict:
    return call_record(block, block.status, "", [], False)


def turn_record(turn: int, plan: TurnPlan, calls: list, ended_by, violations,
                raw_violations, repaired) -> dict:
    return {"turn": turn, "calls_written": plan.calls_written,
            "answer_text": plan.answer_text, "n_answer_tags": plan.n_answer_tags,
            "calls": calls, "ended_by": ended_by,
            "rejected_answer": plan.rejected_answer, "violations": list(violations),
            "raw_violations": list(raw_violations), "repaired": bool(repaired)}


def end_of_generation(gen_ids, ids, stop_reason=None):
    """(trimmed_gen_ids, ended_by). A trailing <|im_start|> is removed."""
    last = gen_ids[-1] if gen_ids else None
    if last == ids["im_start"]:
        return list(gen_ids[:-1]), "im_start"
    if last == ids["im_end"]:
        return list(gen_ids), "im_end"
    if last == ids["endoftext"]:
        return list(gen_ids), "endoftext"
    if stop_reason == ids["im_start"]:
        return list(gen_ids), "im_start"
    return list(gen_ids), "length"
