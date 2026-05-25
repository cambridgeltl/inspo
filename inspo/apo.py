"""
INSPO instruction optimizer 𝒪 — generates new instruction candidates.

Implements three generation strategies (Section 3.2 of the paper):
  - paraphrase:  Paraphrasing-based optimizer (adapted from APE)
  - history:     History-based prompt optimizer (adapted from OPRO)
  - reflection:  Reflection-based optimizer — INSPO's default (adapted from ProTeGi)
"""

import re
from inspo.llm import batch_completion


class InstructionOptimizer:
    """Instruction optimizer 𝒪 for generating new candidates in INSPO.

    Corresponds to the optimizer described in Section 3.2 of the paper:
    'Experience-Driven Instruction Generation'.
    """

    def llm(self, prompt, max_output_tokens=30000):
        """Call the LLM backend for instruction generation."""
        return batch_completion(
            input_texts=prompt,
            batch_size=8,
            verbose=True,
            max_output_tokens=max_output_tokens,
            temperature=0.7,
        )

    def parse_ins(self, output):
        """Parse numbered instruction candidates from LLM output."""
        pattern = r"<ins_(\d+)>(.*?)</ins_\1>"
        matches = re.findall(pattern, output, re.DOTALL)
        instructions = []
        for match in matches:
            instruction = match[1].strip()
            if instruction:
                if "<ins_" in instruction:
                    instruction = instruction.split("<ins_")[0][1:]
                instructions.append(instruction)
        return instructions

    def paraphrase(self, prompt):
        """Paraphrasing-based optimizer (adapted from APE).
        Generates improved instruction candidates from a single parent prompt."""
        query = f"""
<ins_0>
{prompt}
</ins_0>

Improve the above prompt.

Give 6 different candidates.

Make sure you include the same xml tags <>...</> as the original prompt in your improved prompts.

For each xml tags, include both the beginning and ending tags, such as <answer>...</answer>.

List the instruction candidates in <ins_1>...</ins_1> to <ins_6>...</ins_6> tags.
"""
        response = self.llm([query])
        candidates = self.parse_ins(response[0])
        return candidates

    def history(self, prompts, scores):
        """History-based prompt optimizer (adapted from OPRO).
        Generates new instructions conditioned on instruction-score history."""
        hist = ""
        for i, (prompt, score) in enumerate(zip(prompts, scores)):
            hist += f"<ins_{i}>\n{prompt}\n</ins_{i}>\n<score_{i}>{score}</score_{i}>\n"
        query = f"""
<history>
{hist}
</history>

Based on the above "instruction: score" history for instructions with their scores, where the score ranges from 0 to 100, analyze what components can lead to better performance.

Give 6 different but better candidates. Make it concise and effective. Be creative and diverse in your suggestions.

Make sure you include the same xml tags <>...</> as the original prompt in your improved prompts.

For each xml tags, include both the beginning and ending tags, such as <answer>...</answer>.

List the instruction candidates in <ins_0>...</ins_0> to <ins_5>...</ins_5> tags.
"""
        response = self.llm([query])
        candidates = self.parse_ins(response[0])
        return candidates

    def reflection(self, prompt, failure_trajectories):
        """Reflection-based optimizer (adapted from ProTeGi) — INSPO default.
        Analyzes failure trajectories ℬ to generate improved instructions."""
        hist = ""
        for i, traj in enumerate(failure_trajectories):
            hist += (
                f"Example {i + 1}:\n"
                f"  Response: {traj['reponse']}\n"
                f"  Golden Answer: {traj['golden']}\n"
                f"  Score: {traj['score']}\n\n"
            )
        query = f"""
<current_instruction>
{prompt}
</current_instruction>

<failed_examples>
{hist}
</failed_examples>

The above instruction was used to guide an AI agent. The failed examples show cases where the agent produced incorrect answers.

Analyze why the current instruction led to these failures. Then generate 6 improved instruction candidates that address the identified issues.

Make sure you include the same xml tags <>...</> as the original prompt in your improved prompts.

For each xml tags, include both the beginning and ending tags, such as <answer>...</answer>.

List the instruction candidates in <ins_0>...</ins_0> to <ins_5>...</ins_5> tags.
"""
        response = self.llm([query])
        candidates = self.parse_ins(response[0])
        return candidates


# Backward-compatible aliases for config values "ape", "opro", "protegi"
OPTIMIZER_ALIASES = {
    "paraphrase": "paraphrase",
    "history": "history",
    "reflection": "reflection",
    # aliases from original code
    "ape": "paraphrase",
    "opro": "history",
    "protegi": "reflection",
}
