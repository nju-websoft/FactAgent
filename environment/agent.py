"""
FactAgent MDP Environment (Paper Section 4.1 & Appendix G, Table 9).

Maintains a compact fact-centric state s_t = (Q, o_t, F_t) where:
  - Q   : original question
  - o_t : most recent retrieval observation (overwrites o_{t-1} on new searches)
  - F_t : explicit Fact Store of structured (subject, relation, object) triples
          paired with short evidence summaries

Action space A = {search, assert, answer}.
"""

from __future__ import annotations

import ast
import json
import os
import re
from typing import Any, Dict, List, Optional


SYSTEM_PROMPT = (
    "**Response Format:**\n"
    "1. **Reasoning**: First, output your thought process inside <think>...</think> tags. "
    "You can quote documents directly here without worrying about JSON format.\n"
    "2. **Action**: Then, output exactly ONE valid JSON object inside a markdown block ```json ... ```.\n\n"
    "**JSON Action Schema:**\n"
    '- Search: {"action": "search", "parameters": {"query": "..."}}\n'
    '- Assert: {"action": "assert", "parameters": {"triples": [{"subject":"...", "relation":"...", "object":"..."}], "evidence_summary":"..."}}\n'
    '- Answer: {"action": "answer", "parameters": {"response": "..."}}\n\n'
    "**Rules:**\n"
    "- **<think> First**: Always think before you act.\n"
    "- **Search**: Execute 'search' whenever you require external information. "
    "And the observation is correspond to the last query in the history.\n"
    "- **Assert**: Extract facts from the Observation into the fact store. "
    "You may assert multiple facts in a single action.\n"
    "- **Evidence**: Include an 'evidence_summary' that synthesizes useful details "
    "from the Observation and the asserted facts.\n"
    "- **Answer**: Utilize both the current Observation and the fact store to derive your answer.\n"
    "- **Conciseness**: The final answer must be short. Make the answer extremely concise "
    "(e.g., a single word, entity name, or short phrase). Do NOT use full sentences.\n\n"
    "**Example (Multi-Triple Assert):**\n"
    "User: Where was Richard Grant from and who hit him?\n"
    "Assistant:\n"
    "<think>\n"
    "The observation says 'James Butler hit Richard Grant after a fight' and "
    "'Richard Grant came from Harlem, New York'.\n"
    "I need to extract two facts: one about the fight, and one about his origin.\n"
    "</think>\n"
    "```json\n"
    "{\n"
    '  "action": "assert",\n'
    '  "parameters": {\n'
    '    "triples": [\n'
    '      {"subject": "James Butler", "relation": "hit", "object": "Richard Grant"},\n'
    '      {"subject": "Richard Grant", "relation": "from", "object": "Harlem, New York"}\n'
    "    ],\n"
    '    "evidence_summary": "Observation states James Butler hit Richard Grant, who was from Harlem."\n'
    "  }\n"
    "}\n"
    "```\n"
)


def _normalize_jsonish(s: str) -> str:
    """Normalize common LLM JSON formatting glitches (full-width quotes, stray backslashes, inner quotes)."""
    s = (s or "").strip()
    if not s:
        return s
    s = s.translate(
        str.maketrans(
            {
                "\u201c": '"',
                "\u201d": '"',
                "\u2018": "'",
                "\u2019": "'",
                "\uff08": "(",
                "\uff09": ")",
                "\uff0c": ",",
                "\uff1a": ":",
            }
        )
    )
    s = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", s)

    out: List[str] = []
    in_str = False
    escape = False
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if escape:
            out.append(ch)
            escape = False
        elif ch == "\\":
            out.append(ch)
            escape = True
        elif ch == '"':
            if in_str:
                j = i + 1
                while j < n and s[j].isspace():
                    j += 1
                nxt = s[j] if j < n else ""
                if nxt and nxt not in (",", "}", "]", ":"):
                    out.append('\\"')
                    i += 1
                    continue
                in_str = False
            else:
                in_str = True
            out.append('"')
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def _extract_last_balanced_braces(s: str) -> str:
    """Return the last top-level balanced `{...}` span in `s`, or empty string."""
    start = s.find("{")
    if start < 0:
        return ""
    depth = 0
    in_str = False
    escape = False
    last_span = ""
    span_start: Optional[int] = None
    for i in range(start, len(s)):
        ch = s[i]
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            if depth == 0:
                span_start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and span_start is not None:
                last_span = s[span_start : i + 1]
                span_start = None
    return last_span


def extract_action_json(text: str) -> Optional[Dict[str, Any]]:
    """Robustly extract a JSON action dict from a model response."""
    raw = (text or "").strip()
    if not raw:
        return None

    candidates: List[str] = []
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", raw, flags=re.IGNORECASE | re.DOTALL)
    if fence_match:
        candidates.append(fence_match.group(1))
    candidates.append(raw)

    for cand in candidates:
        cand = cand.strip()
        if cand.startswith("```"):
            cand = re.sub(r"^```(?:json)?\s*", "", cand, flags=re.IGNORECASE)
            cand = re.sub(r"\s*```$", "", cand).strip()
        cand = _normalize_jsonish(cand)
        json_str = _extract_last_balanced_braces(cand) or cand
        try:
            obj = json.loads(json_str)
            if isinstance(obj, dict):
                return obj
        except Exception:
            try:
                obj = ast.literal_eval(json_str)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                continue
    return None


class FactAgent:
    """
    Fact-centric search agent executing the Search -> Assert -> Answer loop.

    All RL process rewards and advantages are computed outside the agent in
    `environment/process_supervision.py` over GRPO rollout groups. The agent
    focuses purely on state transitions, prompt construction, and action parsing.
    """

    def __init__(
        self,
        question: str,
        answer: Any = "",
        gold_facts: Optional[List[str]] = None,
        max_steps: int = 8,
        max_facts_per_assert: int = 6,
    ):
        self.question = str(question or "")
        self.answer = answer
        self.gold_facts = gold_facts
        self.MAX_STEPS = int(max_steps)
        self.max_facts_per_assert = max(1, int(os.environ.get("FACTAGENT_MAX_FACTS_PER_ASSERT", str(max_facts_per_assert))))

        # Explicit Fact Store F_t
        self.visible_facts: List[str] = []
        self.fact_evidence_map: Dict[str, str] = {}

        # Compact interaction state
        self.current_observation_str: Optional[str] = None
        self.history_summary: List[str] = []
        self.searched_queries: set[str] = set()
        self.search_history: List[str] = []
        self.history_snapshots: List[Dict[str, Any]] = []

        # Control flow
        self.is_finished: bool = False
        self.final_answer: Optional[str] = None
        self.next_action: str = "generate"
        self.action_data: Any = None
        self.steps_taken: int = 0

    @staticmethod
    def get_system_prompt() -> str:
        return SYSTEM_PROMPT

    def build_context(self) -> List[Dict[str, str]]:
        """Construct chat messages for the current state s_t = (Q, o_t, F_t)."""
        if not self.visible_facts:
            facts_section = "(Empty)"
            evidence_section = "(Empty)"
        else:
            facts_lines = []
            evidence_lines = []
            for i, fact in enumerate(self.visible_facts, 1):
                facts_lines.append(f"{i}. Fact: <{fact}>")
                evidence_lines.append(f"{i}. {self.fact_evidence_map.get(fact, 'No evidence.')}")
            facts_section = "\n".join(facts_lines) + "\n"
            evidence_section = "\n".join(evidence_lines) + "\n"

        user_parts = [
            (
                "**Current Fact-Store:**\n"
                "**Facts:**\n"
                f"{facts_section}\n"
                "**Evidence Summary:**\n"
                f"{evidence_section}"
            ),
            f"Task: {self.question}",
        ]

        if self.history_summary:
            user_parts.append("History: " + str(list(self.history_summary)))

        if self.current_observation_str:
            user_parts.append(
                "=== Observation ===\n"
                "Note: This observation corresponds to the last Search in History.\n"
                f"{self.current_observation_str}\n"
            )

        return [
            {"role": "system", "content": self.get_system_prompt()},
            {"role": "user", "content": "\n\n".join(user_parts)},
        ]

    def on_search_result(self, *, query: str, observation: str, ok: bool, reason: str = "") -> None:
        """Commit retrieval result into s_t, overwriting the previous observation o_{t-1}."""
        q = str(query or "").strip()
        q_norm = re.sub(r"\s+", " ", q.lower())
        if not q:
            self.next_action = "generate"
            return

        if ok:
            self.searched_queries.add(q_norm or q)
            self.search_history.append(q)
            self.history_summary.append(f"- Search executed: {q}")
            self.current_observation_str = str(observation or "")
            self.next_action = "generate"
            return

        rr = str(reason or "unknown").strip()
        self.current_observation_str = f"[RETRIEVER_ERROR] search failed. reason={rr} query={q}"
        self.history_summary.append(f"- Retriever failed for query: {q}.")
        self.next_action = "generate"
        if self.history_snapshots:
            self.history_snapshots[-1]["search_failed"] = True
            self.history_snapshots[-1]["search_failed_reason"] = rr

    def step(self, response: Optional[str] = None) -> None:
        if self.steps_taken >= self.MAX_STEPS:
            self.is_finished = True
            if self.final_answer is None:
                self.final_answer = ""
            return

        if self.next_action == "generate":
            context = self.build_context()
            self.action_data = context
            self.steps_taken += 1
            self.history_snapshots.append(
                {
                    "prompt_messages": context,
                    "observation": "" if self.current_observation_str is None else str(self.current_observation_str),
                    "fact_store_size_before": len(self.visible_facts),
                    "response_text": None,
                    "parse_ok": True,
                    "parsed_action": "unknown",
                    "assert_format_error": False,
                    "assert_triples_raw": [],
                    "search_query": "",
                    "search_failed": False,
                    "answer_empty": False,
                }
            )
            return

        if self.next_action == "parse":
            resp_str = "" if response is None else str(response)
            if self.history_snapshots:
                self.history_snapshots[-1]["response_text"] = resp_str
            self.parse_and_execute(resp_str)

    def parse_and_execute(self, response: str) -> None:
        snap = self.history_snapshots[-1] if self.history_snapshots else None
        data = extract_action_json(response)

        if not isinstance(data, dict) or "action" not in data:
            self.history_summary.append("- Failed to parse JSON response.")
            self.next_action = "generate"
            if snap is not None:
                snap["parse_ok"] = False
            return

        action_type = str(data.get("action") or "").lower().strip()
        if snap is not None:
            snap["parse_ok"] = True
            snap["parsed_action"] = action_type or "unknown"

        params_raw = data.get("parameters", {})
        if isinstance(params_raw, dict):
            params: Any = params_raw
        elif isinstance(params_raw, str):
            try:
                parsed_p = json.loads(params_raw)
                params = parsed_p if isinstance(parsed_p, (dict, list)) else {}
            except Exception:
                params = {}
        elif isinstance(params_raw, list):
            params = params_raw
        else:
            params = {}

        # === 1. SEARCH ===
        if action_type == "search":
            query_raw = params.get("query", "") if isinstance(params, dict) else ""
            if isinstance(query_raw, dict):
                query_raw = query_raw.get("query") or query_raw.get("text") or query_raw.get("keywords") or ""
            elif isinstance(query_raw, list):
                query_raw = query_raw[0] if query_raw else ""

            query = str(query_raw).strip()
            if not query:
                self.history_summary.append("- Search action missing 'query' parameter.")
                if snap is not None:
                    snap["parse_ok"] = False
                self.next_action = "generate"
                return

            if snap is not None:
                snap["search_query"] = re.sub(r"\s+", " ", query.lower())
            self.next_action = "search"
            self.action_data = query
            return

        # === 2. ASSERT ===
        if action_type == "assert":
            triples: List[Dict[str, Any]] = []
            if isinstance(params, dict):
                if isinstance(params.get("triples"), list):
                    triples = [t for t in params["triples"] if isinstance(t, dict)]
                elif any(k in params for k in ("subject", "relation", "object")):
                    triples = [params]
            elif isinstance(params, list):
                triples = [t for t in params if isinstance(t, dict)]

            evidence_summary = ""
            if isinstance(params, dict) and "evidence_summary" in params:
                evidence_summary = re.sub(r"\s+", " ", str(params.get("evidence_summary") or "").strip())

            if not triples or not evidence_summary:
                self.history_summary.append("- Assert format error: requires non-empty triples and evidence_summary.")
                if snap is not None:
                    snap["assert_format_error"] = True
                    snap["assert_triples_raw"] = []
                self.next_action = "generate"
                return

            if snap is not None:
                snap["assert_triples_raw"] = list(triples)

            invalid_count = 0
            stored_count = 0
            seen_in_step: set[str] = set()
            for t in triples:
                subj = str(t.get("subject", "")).strip()
                rel = str(t.get("relation", "")).strip()
                obj = str(t.get("object", "")).strip()
                if not (subj and rel and obj):
                    invalid_count += 1
                    continue
                if stored_count >= self.max_facts_per_assert:
                    continue
                fact_str = f"{subj}, {rel}, {obj}"
                fact_key = fact_str.lower().strip()
                if fact_key in seen_in_step or fact_str in self.visible_facts:
                    continue
                seen_in_step.add(fact_key)
                self.visible_facts.append(fact_str)
                ev = re.sub(r"\s+", " ", str(t.get("evidence", "") or evidence_summary).strip())
                self.fact_evidence_map[fact_str] = ev
                stored_count += 1

            if invalid_count > 0:
                self.history_summary.append(f"- Assert format error: invalid_triples={invalid_count}.")
                if snap is not None:
                    snap["assert_format_error"] = True
            else:
                self.history_summary.append(f"- Asserted {stored_count} facts.")
            self.next_action = "generate"
            return

        # === 3. ANSWER ===
        if action_type == "answer":
            ans = str(params.get("response", "") if isinstance(params, dict) else "").strip()
            self.final_answer = ans
            self.is_finished = True
            self.next_action = "finished"
            if not ans:
                self.history_summary.append("- Answer action missing 'response' parameter.")
                if snap is not None:
                    snap["answer_empty"] = True
            return

        # Unknown action
        self.history_summary.append(f"- Unknown action type: {action_type}")
        if snap is not None:
            snap["parse_ok"] = False
        self.next_action = "generate"


# Backward-compatible alias
BatchFactStoreAgentV2 = FactAgent
