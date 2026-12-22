"""verl 0.9.1's ToolAgentLoop with our turn rules.

Each turn is parsed from the raw text by agent/turns.py and recorded in extra_fields["grasp_trace"]
for reward/verl_entry.py. An attempt with a format violation the tolerant parser cannot repair gets
response_mask all 0: it is left out of the update but still counts in its group's mean.
"""
from __future__ import annotations

import asyncio
import json

from verl.experimental.agent_loop.tool_agent_loop import AgentState, ToolAgentLoop
from verl.experimental.agent_loop.tool_parser import FunctionCall

from agent import turns

TRACE_KEY = "grasp_trace"


class GraspToolAgentLoop(ToolAgentLoop):

    async def run(self, sampling_params, priority=0, **kwargs):
        self._turn_ended_by = None
        self._violated = False
        self._turn_raw_violations, self._turn_repaired = [], False
        output = await super().run(sampling_params, priority=priority, **kwargs)
        output.extra_fields.setdefault(TRACE_KEY, [])
        if self._violated:
            output.response_mask = [0] * len(output.response_mask)
        output.extra_fields["grasp_excluded"] = int(self._violated)
        return output

    def _tool_names(self, agent_data):
        return list(getattr(agent_data, "_active_tools", self.tools))

    def _token_ids(self):
        return {name: self.tokenizer.convert_tokens_to_ids(token) for name, token in
                (("im_end", "<|im_end|>"), ("im_start", "<|im_start|>"),
                 ("endoftext", "<|endoftext|>"))}

    def _append_turn(self, agent_data, plan, calls):
        agent_data.extra_fields.setdefault(TRACE_KEY, []).append(
            turns.turn_record(agent_data.assistant_turns, plan, calls, self._turn_ended_by,
                              self._turn_violations, self._turn_raw_violations, self._turn_repaired))

    async def _handle_generating_state(self, agent_data, sampling_params, ignore_termination=False):
        left = max(1, self.response_length - len(agent_data.response_mask))
        ids = self._token_ids()
        stop_ids = list(set((sampling_params.get("stop_token_ids") or []) + [ids["im_start"]]))
        sampling_params = {**sampling_params, "max_tokens": left, "stop_token_ids": stop_ids}
        state = await super()._handle_generating_state(agent_data, sampling_params, ignore_termination)
        pre_trim_len = len(agent_data.response_mask)
        trimmed, self._turn_ended_by = turns.end_of_generation(list(agent_data.response_ids), ids)
        if len(trimmed) < len(agent_data.response_ids):
            if self._turn_ended_by == "im_start" and pre_trim_len - 1 == 0:
                agent_data.prompt_ids[-1] = ids["im_end"]
                agent_data.response_mask[-1] = 0
                if agent_data.response_logprobs:
                    agent_data.response_logprobs[-1] = 0.0
            else:
                agent_data.prompt_ids = agent_data.prompt_ids[:-1]
                agent_data.response_mask = agent_data.response_mask[:-1]
                if agent_data.response_logprobs:
                    agent_data.response_logprobs = agent_data.response_logprobs[:-1]
            agent_data.response_ids = trimmed
        raw_text = self.tokenizer.decode(agent_data.response_ids, skip_special_tokens=False)
        at_limit = (pre_trim_len >= self.response_length or
                    bool(self.max_assistant_turns and
                         agent_data.assistant_turns >= self.max_assistant_turns) or
                    bool(self.max_user_turns and agent_data.user_turns >= self.max_user_turns))
        plan, self._turn_violations, self._turn_raw_violations, self._turn_repaired = turns.plan_and_check(
            raw_text, self.max_parallel_calls, self._tool_names(agent_data), at_limit, self._turn_ended_by)
        self._violated = self._violated or bool(self._turn_violations)
        if plan.ends_trajectory:
            self._append_turn(agent_data, plan, [turns.not_run_record(b) for b in plan.blocks])
            return AgentState.TERMINATED
        agent_data._grasp_plan = plan
        return AgentState.PROCESSING_TOOLS

    async def _run_block(self, block, agent_data):
        if block.status == "skipped_cap":
            return turns.skip_text(self.max_parallel_calls), [], "skipped_cap"
        if block.status in ("bad_json", "unknown_tool"):
            return turns.error_text(block, self._tool_names(agent_data)), [], block.status
        call = FunctionCall(name=block.tool, arguments=json.dumps(block.args))
        response, _reward, res = await self._call_tool(call, agent_data.tools_kwargs, agent_data)
        res = res or {}
        return response.text or "", res.get("hits", []), ("ok" if res.get("ok") else "error")

    async def _handle_processing_tools_state(self, agent_data):
        plan = agent_data._grasp_plan
        previous_messages = list(agent_data.messages)
        ended_by = self._turn_ended_by
        results = await asyncio.gather(*(self._run_block(b, agent_data) for b in plan.blocks))
        texts = turns.with_note([text for text, _, _ in results],
                                turns.countdown_note(agent_data.assistant_turns, self.max_assistant_turns))
        results = [(t, h, st) for t, (_, h, st) in zip(texts, results)]
        agent_data.messages.extend({"role": "tool", "content": text} for text in texts)
        prompt_ids = agent_data.prompt_ids
        mask = agent_data.response_mask
        logprobs = agent_data.response_logprobs if agent_data.response_logprobs else None
        if ended_by == "im_start":
            prompt_ids = prompt_ids + [self._token_ids()["im_end"]]
            mask = mask + [0]
            if logprobs is not None:
                logprobs = logprobs + [0.0]
        merge_result, response_mask, response_logprobs = await self.ct_merge_context_msg(
            previous_messages, agent_data.messages, prompt_ids, mask, logprobs,
            tools=getattr(agent_data, "_active_tool_schemas", self.tool_schemas))
        delivered = len(response_mask) < self.response_length
        self._append_turn(agent_data, plan, [
            turns.call_record(b, status, text, hits, delivered)
            for b, (text, hits, status) in zip(plan.blocks, results)])
        if not delivered:
            return AgentState.TERMINATED
        agent_data.prompt_ids = merge_result.token_ids
        agent_data.response_mask = response_mask
        if agent_data.response_logprobs:
            agent_data.response_logprobs = response_logprobs or []
        agent_data.user_turns += 1
        return AgentState.GENERATING
