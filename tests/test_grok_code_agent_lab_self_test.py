"""Offline self-test suite for LevelUpWorldHub/grok-code-agent-lab.

Adapted from huggingface/smolagents @ 50b4bec3b1aaf3bb01a2f524ee5a2d98b85e803b (Apache-2.0).
Everything here runs on CPU without network access or model API keys: models are
deterministic stubs that replay scripted outputs.
"""

import collections
import functools
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from smolagents import CodeAgent, Model, Tool, ToolCallingAgent, tool
from smolagents.local_python_executor import LocalPythonExecutor
from smolagents.memory import ActionStep, FinalAnswerStep
from smolagents.models import (
    ChatMessage,
    ChatMessageToolCall,
    ChatMessageToolCallFunction,
    MessageRole,
)
from smolagents.monitoring import LogLevel


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_SHA = "50b4bec3b1aaf3bb01a2f524ee5a2d98b85e803b"
LICENSE_SHA256 = "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"


# --------------------------------------------------------------------------- helpers
class ScriptedCodeModel(Model):
    """Replays scripted CodeAgent outputs (text with <code> blocks)."""

    def __init__(self, outputs):
        super().__init__(model_id="scripted-code")
        self.outputs = list(outputs)
        self.calls = 0

    def generate(self, messages, stop_sequences=None, **kwargs):
        self.calls += 1
        content = self.outputs.pop(0) if self.outputs else "<code>\nprint('noop')\n</code>"
        return ChatMessage(role=MessageRole.ASSISTANT, content=content)


class ScriptedToolModel(Model):
    """Replays scripted ToolCallingAgent tool calls: list of (name, arguments) per step."""

    def __init__(self, steps):
        super().__init__(model_id="scripted-tools")
        self.steps = list(steps)
        self.calls = 0

    def generate(self, messages, stop_sequences=None, tools_to_call_from=None, **kwargs):
        self.calls += 1
        calls = self.steps.pop(0) if self.steps else [("final_answer", {"answer": "done"})]
        return ChatMessage(
            role=MessageRole.ASSISTANT,
            content="",
            tool_calls=[
                ChatMessageToolCall(
                    function=ChatMessageToolCallFunction(name=name, arguments=args), id=f"call_{i}", type="function"
                )
                for i, (name, args) in enumerate(calls)
            ],
        )


def code(snippet: str) -> str:
    return f"Thought: working.\n<code>\n{snippet}\n</code>"


@tool
def add(a: int, b: int) -> int:
    """Add two integers.

    Args:
        a: First integer.
        b: Second integer.
    """
    return a + b


def run_py(snippet: str, optimized: bool = False) -> str:
    cmd = [sys.executable] + (["-O"] if optimized else []) + ["-c", snippet]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=120)
    return proc.stdout + proc.stderr


# --------------------------------------------------------------------------- core execution
class TestCoreAgentExecution:
    def test_code_agent_single_step_final_answer(self):
        agent = CodeAgent(tools=[], model=ScriptedCodeModel([code("final_answer(6 * 7)")]), verbosity_level=LogLevel.OFF)
        assert agent.run("compute") == 42

    def test_code_agent_custom_tool_multistep_loop(self):
        model = ScriptedCodeModel([code("x = add(2, 3)\nprint(x)"), code("final_answer(x * 10)")])
        agent = CodeAgent(tools=[add], model=model, verbosity_level=LogLevel.OFF)
        result = agent.run("add then scale", return_full_result=True)
        assert result.output == 50
        assert result.state == "success"
        assert model.calls == 2
        actions = [s for s in agent.memory.steps if isinstance(s, ActionStep)]
        assert len(actions) == 2
        assert "5" in actions[0].observations
        assert isinstance(agent.memory.steps[-1], FinalAnswerStep) or result.steps[-1] is not None

    def test_code_agent_error_is_fed_back_and_loop_continues(self):
        model = ScriptedCodeModel([code("undefined_variable + 1"), code("final_answer('recovered')")])
        agent = CodeAgent(tools=[], model=model, verbosity_level=LogLevel.OFF)
        assert agent.run("recover") == "recovered"
        actions = [s for s in agent.memory.steps if isinstance(s, ActionStep)]
        assert actions[0].error is not None

    def test_code_agent_max_steps_fallback(self):
        model = ScriptedCodeModel([code("print('again')")] * 10)
        agent = CodeAgent(tools=[], model=model, max_steps=3, verbosity_level=LogLevel.OFF)
        result = agent.run("never finishes", return_full_result=True)
        assert result.state == "max_steps_error"

    def test_tool_calling_agent_custom_tool_multistep(self):
        model = ScriptedToolModel([[("add", {"a": 20, "b": 22})], [("final_answer", {"answer": "42"})]])
        agent = ToolCallingAgent(tools=[add], model=model, verbosity_level=LogLevel.OFF)
        assert agent.run("add") == "42"
        assert model.calls == 2
        first = [s for s in agent.memory.steps if isinstance(s, ActionStep)][0]
        assert first.tool_calls[0].name == "add"
        assert "42" in first.observations

    def test_local_python_executor_tools_and_sandbox(self):
        ex = LocalPythonExecutor(additional_authorized_imports=[])
        from smolagents.default_tools import FinalAnswerTool

        ex.send_tools({"add": add, "final_answer": FinalAnswerTool()})
        out = ex("print(add(1, 2))\nfinal_answer(add(3, 4))")
        assert out.output == 7 and out.is_final_answer
        assert "3" in out.logs
        with pytest.raises(Exception):
            ex("import os\nos.getcwd()")


# --------------------------------------------------------------------------- regressions
class TestRegressions:
    def test_run_max_steps_zero_is_honoured(self):
        model = ScriptedCodeModel([code("print('x')")] * 30)
        agent = CodeAgent(tools=[], model=model, verbosity_level=LogLevel.OFF)
        result = agent.run("t", max_steps=0, return_full_result=True)
        assert result.state == "max_steps_error"
        assert model.calls == 1  # only the max-steps fallback answer generation

    def test_agent_max_steps_zero_does_not_crash(self):
        model = ScriptedCodeModel([])
        agent = CodeAgent(tools=[], model=model, max_steps=0, verbosity_level=LogLevel.OFF)
        result = agent.run("t", return_full_result=True)
        assert result.state == "max_steps_error"
        steps = list(CodeAgent(tools=[], model=ScriptedCodeModel([]), max_steps=0, verbosity_level=LogLevel.OFF).run("t", stream=True))
        assert isinstance(steps[-1], FinalAnswerStep)

    @pytest.mark.parametrize("bad", [-1, -3, 1.5, "3", True])
    def test_invalid_max_steps_raises_value_error(self, bad):
        agent = CodeAgent(tools=[], model=ScriptedCodeModel([]), verbosity_level=LogLevel.OFF)
        with pytest.raises(ValueError, match="max_steps"):
            agent.run("t", max_steps=bad)

    def test_falsy_custom_executor_is_kept_and_initialized(self):
        class RecordingExecutor(LocalPythonExecutor):
            def __init__(self):
                super().__init__(additional_authorized_imports=[], additional_functions={"double": lambda x: x * 2})
                self.history = []

            def __len__(self):
                return len(self.history)

            def __call__(self, code_action):
                self.history.append(code_action)
                return super().__call__(code_action)

        for case in ("empty", "nonempty", "cleared"):
            executor = RecordingExecutor()
            if case != "empty":
                executor.history.append("1 + 1")
            agent = CodeAgent(
                tools=[],
                model=ScriptedCodeModel([code("final_answer(double(21))")]),
                executor=executor,
                max_steps=1,
                verbosity_level=LogLevel.OFF,
            )
            if case == "cleared":
                executor.history.clear()
            result = agent.run("double", return_full_result=True)
            assert agent.python_executor is executor, case
            assert result.state == "success", case
            assert result.output == 42, case

    def test_final_answer_check_partial(self):
        def reject(answer, memory, *, agent):
            return False

        agent = CodeAgent(
            tools=[],
            model=ScriptedCodeModel([code("final_answer('draft')")] * 5),
            final_answer_checks=[functools.partial(reject)],
            max_steps=2,
            verbosity_level=LogLevel.OFF,
        )
        result = agent.run("t", return_full_result=True)
        assert result.state == "max_steps_error"
        errors = [
            s.error
            for s in agent.memory.steps
            if isinstance(s, ActionStep) and s.error and "Check reject failed" in str(s.error)
        ]
        assert errors and all("reject" in str(e) for e in errors)

    def test_final_answer_check_legacy_two_argument_signature(self):
        def is_integer(final_answer, agent_memory=None) -> bool:
            try:
                int(final_answer)
                return True
            except ValueError:
                return False

        model = ScriptedCodeModel([code("final_answer(21)")])
        agent = CodeAgent(tools=[], model=model, final_answer_checks=[is_integer], max_steps=3, verbosity_level=LogLevel.OFF)
        assert agent.run("lcm") == 21
        assert model.calls == 1

    def test_final_answer_check_with_agent_keyword_and_third_positional(self):
        seen = []

        def kw(answer, memory, *, agent):
            seen.append(agent)
            return True

        def positional(answer, memory, agent):
            seen.append(agent)
            return True

        agent = CodeAgent(
            tools=[],
            model=ScriptedCodeModel([code("final_answer('ok')")]),
            final_answer_checks=[kw, positional],
            verbosity_level=LogLevel.OFF,
        )
        assert agent.run("t") == "ok"
        assert seen == [agent, agent]

    def test_final_answer_checks_enforced_under_python_O(self):
        snippet = (
            "from smolagents import CodeAgent, Model\n"
            "from smolagents.models import ChatMessage, MessageRole\n"
            "class M(Model):\n"
            "    def generate(self, messages, stop_sequences=None, **kw):\n"
            "        return ChatMessage(role=MessageRole.ASSISTANT, content=\"<code>final_answer('bad')</code>\")\n"
            "def never(ans, mem, agent=None): return False\n"
            "a = CodeAgent(tools=[], model=M(), final_answer_checks=[never], max_steps=2, verbosity_level=0)\n"
            "print('RESULT', repr(a.run('t'))[:6])\n"
        )
        for optimized in (False, True):
            out = run_py(snippet, optimized=optimized)
            assert 'RESULT "<code' in out or "RESULT '<code>" in out, out

    def test_constructor_validation_under_python_O(self):
        snippet = (
            "from smolagents import CodeAgent, Model\n"
            "try:\n"
            "    CodeAgent(tools=['not a tool'], model=Model(), verbosity_level=0)\n"
            "except Exception as e:\n"
            "    print('ERR', type(e).__name__)\n"
        )
        for optimized in (False, True):
            assert "ERR TypeError" in run_py(snippet, optimized=optimized)

    def test_missing_prompt_template_keys_raise_value_error(self):
        with pytest.raises(ValueError, match="prompt templates"):
            CodeAgent(tools=[], model=ScriptedCodeModel([]), prompt_templates={"system_prompt": "x"}, verbosity_level=0)

    def test_toolcalling_subclass_gets_python_interpreter(self):
        class CustomAgent(ToolCallingAgent):
            pass

        for cls in (ToolCallingAgent, CustomAgent):
            agent = cls(tools=[], model=Model(), add_base_tools=False, verbosity_level=LogLevel.OFF)
            assert "python_interpreter" not in agent.tools
        # add_base_tools only constructs the base tools; ddgs/markdownify are imported lazily when called.
        for cls in (ToolCallingAgent, CustomAgent):
            agent = cls(tools=[], model=Model(), add_base_tools=True, verbosity_level=LogLevel.OFF)
            assert "python_interpreter" in agent.tools, cls.__name__

    def _winner_agent(self, arguments):
        model = ScriptedToolModel([[("final_answer", arguments)]])
        agent = ToolCallingAgent(tools=[], model=model, verbosity_level=LogLevel.OFF)
        return agent.run(
            "winner", additional_args={"winner": "Paris", "Paris": 7, "Rome": 4}, return_full_result=True
        )

    def test_final_answer_state_substitution_once_for_both_forms(self):
        for arguments in ("winner", {"answer": "winner"}):
            result = self._winner_agent(arguments)
            assert result.state == "success"
            assert result.output == "Paris", arguments

    def test_positional_tool_argument_state_substitution(self):
        class Capture(Tool):
            name = "capture"
            description = "Return the column name."
            inputs = {"column": {"type": "string", "description": "Column name."}}
            output_type = "string"

            def forward(self, column: str) -> str:
                return column

        agent = ToolCallingAgent(tools=[Capture()], model=Model(), verbosity_level=LogLevel.OFF)
        agent.state["current"] = "price"
        assert agent.execute_tool_call("capture", "current") == "price"
        assert agent.execute_tool_call("capture", {"column": "current"}) == "price"
        assert agent.execute_tool_call("capture", "plain") == "plain"

    def test_tool_with_sanitize_inputs_outputs_parameter(self):
        @tool
        def check_flag(sanitize_inputs_outputs: bool) -> bool:
            """Return the supplied flag.

            Args:
                sanitize_inputs_outputs: Whether to sanitize the data.
            """
            return sanitize_inputs_outputs

        agent = ToolCallingAgent(tools=[check_flag], model=Model(), verbosity_level=LogLevel.OFF)
        for value in (False, True):
            assert agent.execute_tool_call("check_flag", {"sanitize_inputs_outputs": value}) is value

    def test_final_answer_step_dict_preserves_counter(self):
        step = FinalAnswerStep(output=collections.Counter("aab"))
        exported = step.dict()
        assert exported == {"output": {"a": 2, "b": 1}}
        assert json.loads(json.dumps(exported)) == exported

    def test_while_loop_limit_is_exact(self):
        with patch("smolagents.local_python_executor.MAX_WHILE_ITERATIONS", 5):
            ex = LocalPythonExecutor(additional_authorized_imports=[])
            assert ex("i = 0\nwhile i < 5:\n    i += 1\ni").output == 5
            ex2 = LocalPythonExecutor(additional_authorized_imports=[])
            with pytest.raises(Exception, match="Maximum number of 5 iterations"):
                ex2("i = 0\nwhile True:\n    i += 1")
            assert ex2.state["i"] == 5


# --------------------------------------------------------------------------- provenance & compliance
class TestProvenanceAndCompliance:
    def test_license_verbatim_apache(self):
        digest = hashlib.sha256((ROOT / "LICENSE").read_bytes()).hexdigest()
        assert digest == LICENSE_SHA256
        assert "Apache License" in (ROOT / "LICENSE").read_text(encoding="utf-8")

    def test_notice(self):
        notice = (ROOT / "NOTICE").read_text(encoding="utf-8")
        assert "huggingface/smolagents" in notice
        assert "https://github.com/huggingface/smolagents" in notice
        assert UPSTREAM_SHA in notice
        assert "Hugging Face" in notice

    def test_evidence_files(self):
        ev = json.loads((ROOT / "EVIDENCE.json").read_text(encoding="utf-8"))
        assert ev["upstream_url"] == "https://github.com/huggingface/smolagents"
        assert ev["upstream_commit_sha"] == UPSTREAM_SHA
        assert ev["license_spdx"] == "Apache-2.0"
        assert ev["license_sha256"] == LICENSE_SHA256
        assert isinstance(ev["upstream_stars"], int) and isinstance(ev["upstream_forks"], int)
        assert ev["upstream_last_commit_utc"].endswith("Z")
        assert "PST" in ev["upstream_last_commit_pt"] or "PDT" in ev["upstream_last_commit_pt"]
        assert ev["baseline_findings"] and ev["fixes_applied"]
        assert {"before", "after"} <= set(ev["before_after_summary"])
        md = (ROOT / "EVIDENCE.md").read_text(encoding="utf-8")
        for needle in (UPSTREAM_SHA, "https://github.com/huggingface/smolagents", "Apache-2.0", "30915", "3382"):
            assert needle in md

    def test_memory_pack(self):
        mp = json.loads((ROOT / "memory_pack.json").read_text(encoding="utf-8"))
        required = [
            "repo_full_name",
            "source_url",
            "stars",
            "forks",
            "last_commit_date",
            "license_spdx",
            "license_status",
            "cluster",
            "category",
            "reasoning_pattern",
            "modality",
            "source_platform",
            "agent_paradigm",
            "tool_use_pattern",
            "grok_learning_path",
            "evidence_links",
        ]
        for key in required:
            assert key in mp, key
        assert mp["repo_full_name"] == "LevelUpWorldHub/grok-code-agent-lab"
        assert mp["source_url"] == "https://github.com/huggingface/smolagents"
        assert mp["cluster"] == "ai_agents_automation"
        assert mp["agent_paradigm"] == "single-agent-loop"
        assert mp["tool_use_pattern"] == "code-as-action"
        assert mp["license_spdx"] == "Apache-2.0"
        assert isinstance(mp["grok_learning_path"], list) and len(mp["grok_learning_path"]) >= 5
        assert all(link.startswith("https://") for link in mp["evidence_links"])
        md = (ROOT / "MEMORY_PACK.md").read_text(encoding="utf-8")
        for key in required:
            assert key in md, key

    def test_readme_and_packaging(self):
        assert (ROOT / "README_UPSTREAM.md").exists()
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        assert "huggingface/smolagents" in readme and "Grok" in readme
        pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        assert 'name = "grok-code-agent-lab"' in pyproject
        assert 'license = "Apache-2.0"' in pyproject
        import smolagents

        assert hasattr(smolagents, "CodeAgent") and hasattr(smolagents, "ToolCallingAgent")
