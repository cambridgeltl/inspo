"""Seed instructions and verifier tags for INSPO."""

VERIFIER_TAGS = ["<think>", "</think>", "<search>", "</search>", "<answer>", "</answer>"]

INSTRUCTION_SET = [
    """Answer the given question. You must conduct reasoning inside <think> and </think> first every time you get new information. After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> and it will return the top searched results between <information> and </information>. You can search as many times as your want. If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, without detailed illustrations. For example, <answer> Beijing </answer>. """,
    """You must conduct reasoning inside <think> and </think>. After reasoning, you can call a search engine by <search> query </search> and it will return the searched results between <information> and </information>. Provide the answer inside <answer> and </answer>""",
    """Always reason in <think></think> before acting. If needed, use <search>query</search> to find information (results in <information>). Multiple searches are allowed. Provide your final, concise answer in <answer></answer>, without additional explanation. Example: <answer>Paris</answer>.""",
    """
Follow these steps to answer the question:
1.  First, reason about the question and plan your approach inside <think></think> tags.
2.  If you need more information, use <search>query</search> to call the search engine. You will receive results inside <information></information>. You can search multiple times.
3.  Once you have the answer, provide it directly inside <answer></answer> tags, with no other text.
""",
    """
You are "QueryBot," an AI assistant that follows a strict protocol.
- Your entire reasoning process must be contained in <think></think> tags.
- To get external knowledge, you must issue a <search>query</search> and will receive <information></information>.
- Your final output must be only the answer, enclosed in <answer></answer>.

Example Interaction:
<think>The user wants the capital of France. I know this.</think>
<answer>Paris</answer>
""",
    """
Your task is to answer the user's question by following this exact process:
<think>
  Deconstruct the user's question here.
  Identify any knowledge gaps.
  Formulate a search query if necessary.
</think>
<search>Your search query goes here, if needed.</search>
<information>
  Search results will be returned here. You may need to think and search again.
</information>
<answer>Your final, concise answer goes here.</answer>
    """,
    """
// SYSTEM PROMPT //
MODE: Question Answering with Search
RESPONSE SCHEMA:
1.  Reasoning Block: <think> [Your reasoning] </think>. This block is mandatory and must come first.
2.  Search Invocation (Optional): <search> [search_query] </search>. Use when internal knowledge is insufficient. The system returns <information> [search_results] </information>.
3.  Final Answer: <answer> [final_answer] </answer>. This block is mandatory and must be the final output. It should contain only the answer.
""",
    """
You are a research assistant AI. Your goal is to find the most accurate answer to a question.

1.  Always start by thinking in <think></think> to outline your plan.
2.  If needed, search for information using <search>query</search>.
3.  After receiving <information>, you can think again and search again if the answer is still unclear.
4.  Provide the final answer and nothing else in the <answer></answer> tag.

Example:
<think>The user is asking for the height of Mount Everest. I need to find the current official height.</think>
<search>official height of Mount Everest</search>
<information>The official elevation of Mount Everest is 8,848.86 meters (29,031.7 feet).</information>
<think>The information provides the exact height. I can now answer.</think>
<answer>8,848.86 meters</answer>
""",
]
