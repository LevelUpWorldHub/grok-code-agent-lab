# EVIDENCE - LevelUpWorldHub/grok-code-agent-lab

| Field | Value |
|---|---|
| Upstream repo | [huggingface/smolagents](https://github.com/huggingface/smolagents) |
| Upstream commit SHA | `50b4bec3b1aaf3bb01a2f524ee5a2d98b85e803b` |
| Upstream stars | 30915 |
| Upstream forks | 3382 |
| Upstream last commit | 2026-12-20T07:40:37Z (2026-12-19 23:40 PST) |
| License | Apache-2.0 (permissive, verified; LICENSE SHA-256 `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4`) |
| Republished repo | [LevelUpWorldHub/grok-code-agent-lab](https://github.com/LevelUpWorldHub/grok-code-agent-lab) |
| Cluster | ai_agents_automation |

## Baseline findings

- `pyproject.toml:1` - ruff check src tests examples: All checks passed (upstream config selects E, F, I, W).
- `tests/` - Baseline offline core pytest (minimal deps: package core deps + numpy, pandas, ipython, ddgs; Python 3.13): 621 passed, 9 skipped, 10 failed. All 10 failures were missing optional extras, not code bugs: ddgs (test_init_agent_with_different_toolsets), transformers/torch, openai (2 ToolCallingAgent streaming tests), markdownify (test_multiagents_save), scipy, sklearn, gradio (3 monitoring streaming tests). tests/test_tools.py and tests/test_final_answer.py need the optional mcp extra to collect. After installing ddgs: 9 failed, all optional-extra related.
- `src/smolagents/agents.py:470` - `max_steps = max_steps or self.max_steps` treats run(max_steps=0) as unset: the agent ran the default 20 steps (21 model calls) instead of 0.
- `src/smolagents/agents.py:608` - Negative max_steps (e.g. run(max_steps=-3)) skips the loop and the max-steps branch, raising `UnboundLocalError: cannot access local variable 'final_answer'`.
- `src/smolagents/agents.py:610` - Agent constructed with max_steps=0 raises `UnboundLocalError: cannot access local variable 'action_step'` because the max-steps branch yields action_step although no action step ran.
- `src/smolagents/agents.py:1590` - `executor or self.create_python_executor()` discards an explicitly supplied custom executor that is falsy (e.g. defines __len__ with empty history); upstream issue #3478.
- `src/smolagents/agents.py:492` - `if getattr(self, 'python_executor', None):` skips send_variables/send_tools when the custom executor is falsy, so tools and final_answer are missing in the executor (#3478).
- `src/smolagents/agents.py:618` - final_answer_checks wrapped in functools.partial crash with AttributeError: 'functools.partial' object has no attribute '__name__' (#3455).
- `src/smolagents/agents.py:618` - final_answer_checks with the legacy (answer, memory) signature, including the guided-tour is_integer example, always fail with `unexpected keyword argument 'agent'` (#3524).
- `src/smolagents/agents.py:618` - A rejecting check is enforced via `assert`, which is stripped under `python -O`: a check returning False was ignored and the rejected answer 'bad' was returned.
- `src/smolagents/agents.py:318` - Constructor validation uses assert (prompt templates 318/324, managed agents 373, tool types 390): under `python -O` an invalid tool list raised AttributeError 'str' object has no attribute 'name' instead of AssertionError.
- `src/smolagents/agents.py:399` - `self.__class__.__name__ == 'ToolCallingAgent'` means ToolCallingAgent subclasses silently lose the base python_interpreter tool with add_base_tools=True (#3471).
- `src/smolagents/agents.py:1353` - ToolCallingAgent final_answer with dict arguments {'answer': 'winner'} substitutes state twice ('winner'->'Paris'->7) and returns 7 instead of 'Paris' (#3466).
- `src/smolagents/agents.py:1449` - ToolCallingAgent skips state-variable substitution for single positional tool arguments: 'current' stayed 'current' while {'column': 'current'} became 'price' (#3488).
- `src/smolagents/agents.py:1489` - A tool with an input named sanitize_inputs_outputs cannot be executed by ToolCallingAgent: TypeError multiple values for keyword argument 'sanitize_inputs_outputs' (#3480).
- `src/smolagents/memory.py:210` - FinalAnswerStep.dict() uses dataclasses.asdict, which rebuilds collections.Counter as Counter({('a', 2): 1, ...}); json.dumps fails with TypeError (#3554).
- `src/smolagents/local_python_executor.py:492` - while-loop guard checks `iterations > MAX_WHILE_ITERATIONS` after incrementing, so an infinite loop executes MAX_WHILE_ITERATIONS + 1 iterations (1000001 for the default 1000000) (#3494).

## Fixes applied

- src/smolagents/agents.py: run() uses `self.max_steps if max_steps is None else max_steps` and validates that max_steps is a non-negative int (ValueError otherwise); the max-steps fallback now runs whenever no final answer was returned and only yields action_step if an action step ran.
- src/smolagents/agents.py: CodeAgent keeps `executor` unless it is None; run() checks `is not None` before send_variables/send_tools.
- src/smolagents/agents.py: final_answer_checks are called through _call_final_answer_check (supports agent keyword, **kwargs, third positional agent, and legacy two-argument checks), named via _final_answer_check_name (partial-safe), and rejected with an explicit `if not passed` check that survives python -O.
- src/smolagents/agents.py: constructor asserts replaced by ValueError/TypeError; internal invariants replaced by RuntimeError; tool_calls None check replaced by AgentParsingError.
- src/smolagents/agents.py: base python_interpreter tool is added for any isinstance(self, ToolCallingAgent).
- src/smolagents/agents.py: _substitute_state_variables handles single string arguments; execute_tool_call skips substitution for final_answer so the post-execution resolution happens exactly once for both argument forms; tools declaring a sanitize_inputs_outputs input are sanitized manually and called via forward().
- src/smolagents/memory.py: FinalAnswerStep.dict() returns {'output': make_json_serializable(self.output)}.
- src/smolagents/local_python_executor.py: evaluate_while checks `iterations >= MAX_WHILE_ITERATIONS` before running the next body, so exactly MAX_WHILE_ITERATIONS iterations are allowed.
- pyproject.toml: distribution renamed grok-code-agent-lab, SPDX license = 'Apache-2.0' with license-files LICENSE and NOTICE, requires-python >=3.11, setuptools>=77, pytest limited to tests/ with -q, ruff target py311; import name smolagents unchanged.
- Added tests/test_grok_code_agent_lab_self_test.py, NOTICE, EVIDENCE.json/.md, memory_pack.json, MEMORY_PACK.md, README.md, .github/workflows/ci.yml; original README preserved as README_UPSTREAM.md.

## Before / after

**Before:** huggingface/smolagents @ 50b4bec3: ruff clean; offline core tests 621 passed with only optional-extra failures; max_steps=0 ignored or crashing, negative max_steps UnboundLocalError, falsy custom executors discarded, final_answer_checks broken for partials/legacy signatures and under python -O, ToolCallingAgent subclass lost python_interpreter, state substitution inconsistent for positional args and double-applied to dict final answers, tools with sanitize_inputs_outputs input unusable, FinalAnswerStep.dict corrupted Counter, while-loop guard off by one.

**After:** LevelUpWorldHub/grok-code-agent-lab: all listed bugs fixed with regression tests, -O-safe validation, modern PEP 621 metadata, `import smolagents` unchanged, offline CPU self-test suite, evidence + Grok-tutor memory pack, CPU-only Python 3.11/3.12 CI.

## Hard seals

- Zero spend: all tests run offline on CPU with deterministic stub models; no API keys.
- Upstream untouched: `origin` removed right after the shallow clone; nothing pushed to huggingface/smolagents.
- License: Apache-2.0 preserved verbatim; NOTICE credits Hugging Face.
