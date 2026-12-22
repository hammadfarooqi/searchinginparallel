"""The agent loop for evaluation: the same turn rules as training/agent_loop.py, over vLLM's completions API."""
import asyncio
import json
import urllib.request

import httpx

from agent import turns
from agent.prompt import MAX_TURNS, TOOL_NAMES, TOOLS, build_messages
from tools.retrieval_client import call_retrieval

RESPONSE_BUDGET = 6144
MAX_TOOL_RESPONSE_CHARS = 5000


def render_tool_turn(tokenizer, tool_texts):
    base = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
            {"role": "assistant", "content": "a"}]
    full = base + [{"role": "tool", "content": t} for t in tool_texts]
    before = tokenizer.apply_chat_template(base, tokenize=False)
    after = tokenizer.apply_chat_template(full, tokenize=False, add_generation_prompt=True)
    return after[len(before):]


def complete(vllm_url, model, prompt_ids, max_tokens, temperature, im_start_id):
    payload = {"model": model, "prompt": prompt_ids, "temperature": temperature,
               "max_tokens": max_tokens, "return_token_ids": True,
               "stop_token_ids": [im_start_id], "skip_special_tokens": False}
    request = urllib.request.Request(f"{vllm_url}/v1/completions", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        choice = json.loads(response.read())["choices"][0]
    return choice["token_ids"], choice.get("stop_reason")


async def _run_calls(retrieval_url, blocks):
    async with httpx.AsyncClient() as client:
        return [await call_retrieval(client, retrieval_url, b.tool, b.args) for b in blocks]


def append_tool_turn(response_ids, gen_ids, tool_ids, im_end_id, newline_id, ended_by):
    if ended_by == "im_start":
        glue = [im_end_id, newline_id]
    elif gen_ids and gen_ids[-1] == im_end_id:
        glue = [newline_id]
    else:
        glue = []
    if len(response_ids) + len(glue) + len(tool_ids) >= RESPONSE_BUDGET:
        return response_ids, False
    return response_ids + glue + tool_ids, True


def run_question(item, tokenizer, vllm_url, retrieval_url, model, temperature, cap):
    prompt_ids = list(tokenizer.apply_chat_template(
        build_messages(item["question"], cap), tools=TOOLS, add_generation_prompt=True,
        tokenize=True, return_dict=False))
    newline_id = tokenizer.encode("\n", add_special_tokens=False)[0]
    ids = {name: tokenizer.convert_tokens_to_ids(tok) for name, tok in
           (("im_end", "<|im_end|>"), ("im_start", "<|im_start|>"), ("endoftext", "<|endoftext|>"))}
    response_ids, trace, raw_turns = [], [], []
    for turn_no in range(1, MAX_TURNS + 1):
        gen_ids, stop_reason = complete(vllm_url, model, prompt_ids + response_ids,
                                        max(1, RESPONSE_BUDGET - len(response_ids)),
                                        temperature, ids["im_start"])
        pre_trim_len = len(response_ids) + len(gen_ids)
        gen_ids, ended_by = turns.end_of_generation(gen_ids, ids, stop_reason)
        raw = tokenizer.decode(gen_ids, skip_special_tokens=False)
        raw_turns.append(raw)
        response_ids = response_ids + gen_ids
        at_limit = turn_no == MAX_TURNS or pre_trim_len >= RESPONSE_BUDGET
        plan, violations, raw_violations, repaired = turns.plan_and_check(
            raw, cap, TOOL_NAMES, at_limit, ended_by)
        if plan.ends_trajectory:
            trace.append(turns.turn_record(turn_no, plan, [turns.not_run_record(b) for b in plan.blocks],
                                           ended_by, violations, raw_violations, repaired))
            break
        ran = iter(asyncio.run(_run_calls(retrieval_url, [b for b in plan.blocks if b.status == "pending"])))
        results = []
        for block in plan.blocks:
            if block.status == "skipped_cap":
                results.append((turns.skip_text(cap), [], "skipped_cap"))
            elif block.status in ("bad_json", "unknown_tool"):
                results.append((turns.error_text(block, TOOL_NAMES), [], block.status))
            else:
                text, hits, ok = next(ran)
                results.append((turns.truncate_middle(text, MAX_TOOL_RESPONSE_CHARS), hits,
                                "ok" if ok else "error"))
        texts = turns.with_note([t for t, _, _ in results], turns.countdown_note(turn_no, MAX_TURNS))
        results = [(t, h, st) for t, (_, h, st) in zip(texts, results)]
        tool_ids = tokenizer(render_tool_turn(tokenizer, texts), add_special_tokens=False).input_ids
        response_ids, delivered = append_tool_turn(response_ids, gen_ids, tool_ids, ids["im_end"],
                                                   newline_id, ended_by)
        trace.append(turns.turn_record(turn_no, plan, [
            turns.call_record(b, status, text, hits, delivered)
            for b, (text, hits, status) in zip(plan.blocks, results)],
            ended_by, violations, raw_violations, repaired))
        if not delivered:
            break
    answers = [t["answer_text"] for t in trace if t["answer_text"] is not None]
    return {"qid": item["qid"], "question": item["question"], "gold_answer": item["answer"],
            "gold_titles": item["gold_titles"], "cap": cap, "grasp_trace": trace,
            "raw_turns": raw_turns, "answer": answers[-1] if answers else None}
