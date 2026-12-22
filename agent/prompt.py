MAX_TURNS = 10

SYSTEM_PROMPT = """You are a research assistant. You answer questions by searching a collection of Wikipedia paragraphs.

How each turn works:
- In each turn, do exactly one of these: call tools, or give the final answer. Never both.
- Before you act, think briefly inside <think> and </think>.
- To call a tool, write one <tool_call> block for each call. Each block holds exactly one JSON object: {{"name": <tool name>, "arguments": {{...}}}}. Never write an empty <tool_call> block.
- After your last </tool_call>, stop. End your turn at once.
- Never write tool results yourself. The results come back in the next message, inside <tool_response> tags.
- {limit}
- You have {max_turns} turns. If you run out of turns before you answer, you get no credit.
- When you have enough information, give a short answer inside <answer> and </answer>. For example: <answer> Beijing </answer>

Example of a turn:
<think>I need the year the band Blur was formed.</think>
<tool_call>
{{"name": "keyword_search", "arguments": {{"query": "Blur band"}}}}
</tool_call>"""


def limit_line(cap: int) -> str:
    if cap == 1:
        return "Call exactly one tool in each turn."
    return (f"You can call up to {cap} tools in one turn. Calls in the same turn run together "
            "and count as one turn.")


def build_messages(question: str, cap: int, max_turns: int = MAX_TURNS) -> list:
    system = SYSTEM_PROMPT.format(limit=limit_line(cap), max_turns=max_turns)
    return [{"role": "system", "content": system},
            {"role": "user", "content": f"Question: {question}"}]


def _tool(name, description, arg, arg_type, arg_description):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object",
                       "properties": {arg: {"type": arg_type, "description": arg_description}},
                       "required": [arg]}}}


TOOLS = [
    _tool("semantic_search",
          "Use when searching by concept or description - when you are not sure of "
          "the exact name, or when you want documents related to a topic or idea. "
          "Write a descriptive natural-language phrase as the query. "
          "Example: director of the 1994 film Ed Wood. "
          "Example: founding members of Rascal Flatts.",
          "query", "string", "A descriptive natural-language phrase."),
    _tool("keyword_search",
          "Use when you know a specific name, title, place, or term that should "
          "appear in the document. Write the name or phrase you want to look up. "
          "Multi-word names work fine. Example: Michael Jordan. "
          "Example: Copa del Rey. Example: Scott Derrickson.",
          "query", "string", "The name or phrase to look up."),
    _tool("read_chunk",
          "Fetch the FULL text of a chunk by its ID. Search results only show a "
          "short matched snippet (\"Matched: ...\"); the full paragraph often "
          "contains the specific detail you need. Always read_chunk when a search "
          "result looks relevant but the snippet does not fully answer your "
          "question. Example: a search returns \"Chunk ID: 42 | Title: Eiffel Tower "
          "(Similarity: 0.81)\" with matched snippet \"... construction began in "
          "January 1887 ...\". The snippet only shows one sentence; to find who "
          "designed it, read the full paragraph: read_chunk 42.",
          "chunk_id", "integer", "The Chunk ID from a search result."),
]

TOOL_NAMES = [t["function"]["name"] for t in TOOLS]
