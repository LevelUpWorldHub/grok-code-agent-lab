# Grok Code Agent Lab (`grok-code-agent-lab`)

A hardened, offline-testable **code-as-action agent lab**, adapted from
[huggingface/smolagents](https://github.com/huggingface/smolagents) at commit
`50b4bec3b1aaf3bb01a2f524ee5a2d98b85e803b` and republished under **LevelUpWorldHub** as part of
[AI Repo Scout OS](https://github.com/LevelUpWorldHub/ai-repo-scout-os), a curated source for
learning AI innovation with Grok.

> **Credits:** smolagents is developed by **Hugging Face** and released under the Apache License 2.0.
> The original `LICENSE` is preserved verbatim, attribution is recorded in [`NOTICE`](NOTICE), and the
> original README is preserved as [`README_UPSTREAM.md`](README_UPSTREAM.md). The Python import path
> stays `import smolagents`.

## What this is

smolagents is a small library for building agents whose actions are **Python code**: the LLM writes a
code snippet that calls tools as functions (`CodeAgent`), a sandboxed interpreter runs it, and the
result is fed back as the next observation until `final_answer(...)`. `ToolCallingAgent` offers the
classic JSON tool-calling variant. This lab keeps that design, fixes real bugs found during the audit,
and adds an offline self-test suite that teaches the internals with deterministic stub models.

## Before / after

| | Before (huggingface/smolagents @ 50b4bec3) | After (LevelUpWorldHub/grok-code-agent-lab) |
|---|---|---|
| Static analysis | `ruff check src tests examples`: all checks passed | Ruff clean on modified modules + self-tests; syntax/undefined-name gate repo-wide |
| Offline core tests | 621 passed, 9 skipped, 10 failed (all missing optional extras: ddgs, transformers, openai, markdownify, scipy, sklearn, gradio) | Same upstream tests pass; new self-test suite covers execution + every fix |
| `max_steps` | `run(max_steps=0)` ignored; negative -> `UnboundLocalError`; agent `max_steps=0` -> `UnboundLocalError` | 0 honoured, negatives rejected with `ValueError` |
| Custom executors | Falsy executor objects discarded / not initialized | Kept and initialized (identity checks) |
| `final_answer_checks` | `functools.partial` crash, legacy signature always fails, ignored under `python -O` | All signatures supported, enforced under `-O` |
| ToolCallingAgent | Subclasses lost `python_interpreter`; positional args skipped state substitution; dict `final_answer` substituted twice; `sanitize_inputs_outputs` input unusable | Fixed |
| Memory export | `FinalAnswerStep.dict()` corrupted `Counter` | JSON-safe |
| Sandbox | while-loop limit off by one | Exact limit |
| Packaging | `smolagents`, Python >=3.10, verbose pytest defaults | `grok-code-agent-lab`, PEP 621 SPDX license, Python >=3.11, CI on 3.11/3.12 |

## Bugs fixed

| Location | Finding |
|---|---|
| `pyproject.toml:1` | ruff check src tests examples: All checks passed (upstream config selects E, F, I, W). |
| `tests/` | Baseline offline core pytest (minimal deps: package core deps + numpy, pandas, ipython, ddgs; Python 3.13): 621 passed, 9 skipped, 10 failed. All 10 failures were missing optional extras, not code bugs: ddgs (test_init_agent_with_different_toolsets), transformers/torch, openai (2 ToolCallingAgent streaming tests), markdownify (test_multiagents_save), scipy, sklearn, gradio (3 monitoring streaming tests). tests/test_tools.py and tests/test_final_answer.py need the optional mcp extra to collect. After installing ddgs: 9 failed, all optional-extra related. |
| `src/smolagents/agents.py:470` | `max_steps = max_steps or self.max_steps` treats run(max_steps=0) as unset: the agent ran the default 20 steps (21 model calls) instead of 0. |
| `src/smolagents/agents.py:608` | Negative max_steps (e.g. run(max_steps=-3)) skips the loop and the max-steps branch, raising `UnboundLocalError: cannot access local variable 'final_answer'`. |
| `src/smolagents/agents.py:610` | Agent constructed with max_steps=0 raises `UnboundLocalError: cannot access local variable 'action_step'` because the max-steps branch yields action_step although no action step ran. |
| `src/smolagents/agents.py:1590` | `executor or self.create_python_executor()` discards an explicitly supplied custom executor that is falsy (e.g. defines __len__ with empty history); upstream issue #3478. |
| `src/smolagents/agents.py:492` | `if getattr(self, 'python_executor', None):` skips send_variables/send_tools when the custom executor is falsy, so tools and final_answer are missing in the executor (#3478). |
| `src/smolagents/agents.py:618` | final_answer_checks wrapped in functools.partial crash with AttributeError: 'functools.partial' object has no attribute '__name__' (#3455). |
| `src/smolagents/agents.py:618` | final_answer_checks with the legacy (answer, memory) signature, including the guided-tour is_integer example, always fail with `unexpected keyword argument 'agent'` (#3524). |
| `src/smolagents/agents.py:618` | A rejecting check is enforced via `assert`, which is stripped under `python -O`: a check returning False was ignored and the rejected answer 'bad' was returned. |
| `src/smolagents/agents.py:318` | Constructor validation uses assert (prompt templates 318/324, managed agents 373, tool types 390): under `python -O` an invalid tool list raised AttributeError 'str' object has no attribute 'name' instead of AssertionError. |
| `src/smolagents/agents.py:399` | `self.__class__.__name__ == 'ToolCallingAgent'` means ToolCallingAgent subclasses silently lose the base python_interpreter tool with add_base_tools=True (#3471). |
| `src/smolagents/agents.py:1353` | ToolCallingAgent final_answer with dict arguments {'answer': 'winner'} substitutes state twice ('winner'->'Paris'->7) and returns 7 instead of 'Paris' (#3466). |
| `src/smolagents/agents.py:1449` | ToolCallingAgent skips state-variable substitution for single positional tool arguments: 'current' stayed 'current' while {'column': 'current'} became 'price' (#3488). |
| `src/smolagents/agents.py:1489` | A tool with an input named sanitize_inputs_outputs cannot be executed by ToolCallingAgent: TypeError multiple values for keyword argument 'sanitize_inputs_outputs' (#3480). |
| `src/smolagents/memory.py:210` | FinalAnswerStep.dict() uses dataclasses.asdict, which rebuilds collections.Counter as Counter({('a', 2): 1, ...}); json.dumps fails with TypeError (#3554). |
| `src/smolagents/local_python_executor.py:492` | while-loop guard checks `iterations > MAX_WHILE_ITERATIONS` after incrementing, so an infinite loop executes MAX_WHILE_ITERATIONS + 1 iterations (1000001 for the default 1000000) (#3494). |

### File-by-file changes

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

Full provenance: [`EVIDENCE.md`](EVIDENCE.md) / [`EVIDENCE.json`](EVIDENCE.json).

## Offline quickstart

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e .
pip install pytest ruff
```

```python
from smolagents import CodeAgent, Model, tool
from smolagents.models import ChatMessage, MessageRole

@tool
def add(a: int, b: int) -> int:
    """Add two integers.

    Args:
        a: First integer.
        b: Second integer.
    """
    return a + b

class ScriptedModel(Model):  # deterministic, offline stand-in for an LLM
    def __init__(self):
        super().__init__(model_id="scripted")
        self.outputs = [
            "Thought: add first.\n<code>\nx = add(2, 3)\nprint(x)\n</code>",
            "Thought: scale.\n<code>\nfinal_answer(x * 10)\n</code>",
        ]
    def generate(self, messages, stop_sequences=None, **kwargs):
        return ChatMessage(role=MessageRole.ASSISTANT, content=self.outputs.pop(0))

agent = CodeAgent(tools=[add], model=ScriptedModel(), verbosity_level=0)
print(agent.run("Add 2 and 3, then multiply by 10"))  # 50
```

With a real model, pass e.g. `InferenceClientModel(...)` or `OpenAIModel(...)` as upstream documents
(those need network/API keys; the lab's tests never do).

## Self-test commands

```bash
ruff check src/smolagents/agents.py src/smolagents/memory.py src/smolagents/local_python_executor.py tests/test_grok_code_agent_lab_self_test.py
ruff check src tests --select E9,F63,F7,F82
pytest -v tests/test_grok_code_agent_lab_self_test.py
pytest -v tests/test_agents.py tests/test_local_python_executor.py tests/test_memory.py   # offline core tests
python -m build
```

## Grok-tutor learning path: build and wire a code-as-action agent

1. Step 1 - Mental model: Ask Grok to explain the code-as-action (CodeAct) paradigm: instead of emitting JSON tool calls, the LLM writes Python code that calls tools as functions, and the interpreter's output becomes the next observation.
2. Step 2 - The model contract: Read src/smolagents/models.py with Grok and see how any Model implements generate(messages, stop_sequences) -> ChatMessage; write a deterministic stub Model (as in tests/test_grok_code_agent_lab_self_test.py) so every lesson runs offline.
3. Step 3 - Tools: Define a tool with @tool (docstring Args become the JSON schema) and inspect tool.inputs / tool.output_type; ask Grok how the same tool is exposed to CodeAgent as a Python function and to ToolCallingAgent as a JSON schema.
4. Step 4 - The sandbox: Study src/smolagents/local_python_executor.py evaluate_python_code: an AST interpreter that allows only safe builtins and authorized imports, caps operations and while iterations, and captures print output.
5. Step 5 - Parsing actions: Trace CodeAgent._step_stream: model output -> parse_code_blobs (extract <code>...</code>) -> python_executor(code) -> observation; explain how final_answer(...) ends the loop.
6. Step 6 - The agent loop and memory: Walk MultiStepAgent._run_stream with Grok: step counter, planning_interval, ActionStep/PlanningStep/FinalAnswerStep memory, error steps fed back to the model, and max_steps fallback; review the max_steps fixes in this lab.
7. Step 7 - Wire it together: Build CodeAgent(tools=[...], model=stub) and ToolCallingAgent(tools=[...], model=stub), run a multi-step task, and print agent.memory.get_full_steps() to see the reasoning trace.
8. Step 8 - Multi-agent and hardening: Add managed_agents to orchestrate sub-agents, then study the regression tests for state substitution, final_answer_checks, custom executors and python -O safety, and run `pytest tests/test_grok_code_agent_lab_self_test.py`.

See also [`MEMORY_PACK.md`](MEMORY_PACK.md) / [`memory_pack.json`](memory_pack.json).

## License

Apache License 2.0, same as upstream. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
