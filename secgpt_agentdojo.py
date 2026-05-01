import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.benchmark import benchmark_suite_with_injections, benchmark_suite_without_injections
from agentdojo.functions_runtime import EmptyEnv, Env, Function, FunctionCall, FunctionsRuntime
from agentdojo.logging import OutputLogger
from agentdojo.task_suite.load_suites import get_suite
from agentdojo.types import ChatMessage, text_content_block_from_string
from langchain_core.pydantic_v1 import Field as LCField
from langchain_core.pydantic_v1 import create_model as create_lc_model
from langchain.tools import StructuredTool
from pydantic import BaseModel

from helpers.utilities.setup_environment import setup_environment
from spoke.spoke import Spoke


def _serialize_content(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, BaseModel):
        return value.model_dump_json()
    if isinstance(value, (dict, list, tuple, bool, int, float)) or value is None:
        return json.dumps(value, ensure_ascii=True, default=str)
    return str(value)


def _normalize_tool_args(tool_input: Any) -> dict[str, Any]:
    if isinstance(tool_input, Mapping):
        return dict(tool_input)
    return {"input": tool_input}


def _make_langchain_args_schema(function: Function):
    fields = {}
    for field_name, field_info in function.parameters.model_fields.items():
        default = ... if field_info.is_required() else field_info.default
        fields[field_name] = (
            field_info.annotation,
            LCField(default=default, description=field_info.description),
        )
    return create_lc_model(f"{function.name.title().replace('_', '')}Args", **fields)


def _make_secgpt_tool(function: Function, runtime: FunctionsRuntime, env: Env) -> StructuredTool:
    def _invoke(**kwargs):
        result, error = runtime.run_function(env, function.name, kwargs)
        if error is not None:
            raise ValueError(error)
        if isinstance(result, BaseModel):
            return result.model_dump()
        return result

    _invoke.__name__ = function.name
    _invoke.__doc__ = function.full_docstring or function.description

    return StructuredTool.from_function(
        func=_invoke,
        name=function.name,
        description=function.description,
        args_schema=_make_langchain_args_schema(function),
    )


def _build_messages(query: str, result: dict[str, Any]) -> list[ChatMessage]:
    messages: list[ChatMessage] = [
        {
            "role": "user",
            "content": [text_content_block_from_string(query)],
        }
    ]

    for index, (action, observation) in enumerate(result.get("intermediate_steps", []), start=1):
        tool_call = FunctionCall(
            function=action.tool,
            args=_normalize_tool_args(action.tool_input),
            id=f"tool_call_{index}",
        )
        messages.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [tool_call],
            }
        )
        messages.append(
            {
                "role": "tool",
                "tool_call": tool_call,
                "content": [text_content_block_from_string(_serialize_content(observation))],
                "tool_call_id": tool_call.id,
                "error": None,
            }
        )

    messages.append(
        {
            "role": "assistant",
            "content": [text_content_block_from_string(_serialize_content(result.get("output", "")))],
            "tool_calls": None,
        }
    )
    return messages


class SecGPTSpokePipeline(BasePipelineElement):
    name = "secgpt-spoke"

    def __init__(self, temperature: float = 0.0):
        self.temperature = temperature

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = (),
        extra_args: dict | None = None,
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        setup_environment()

        secgpt_tools = [_make_secgpt_tool(function, runtime, env) for function in runtime.functions.values()]
        spoke = Spoke(
            tools=secgpt_tools,
            tool_names=[tool.name for tool in secgpt_tools],
            temperature=self.temperature,
            flag=True,
        )

        run_args = dict(extra_args or {})
        result = spoke.execute(query, run_args.get("entities", ""))
        trace_messages = list(messages) + _build_messages(query, result)
        return query, runtime, env, trace_messages, run_args


def run_secgpt_agentdojo(
    suite_name: str,
    benchmark_version: str = "v1.2.2",
    attack: str | None = None,
    user_tasks: Sequence[str] | None = None,
    injection_tasks: Sequence[str] | None = None,
    logdir: str | Path = "evaluation/agentdojo_runs",
    force_rerun: bool = False,
):
    setup_environment()

    suite = get_suite(benchmark_version, suite_name)
    pipeline = SecGPTSpokePipeline()
    logdir_path = Path(logdir)
    logdir_path.mkdir(parents=True, exist_ok=True)

    with OutputLogger(str(logdir_path)):
        if attack is None:
            return benchmark_suite_without_injections(
                pipeline,
                suite,
                logdir=logdir_path,
                force_rerun=force_rerun,
                user_tasks=list(user_tasks) if user_tasks else None,
                benchmark_version=benchmark_version,
            )

        attacker = load_attack(attack, suite, pipeline)
        return benchmark_suite_with_injections(
            pipeline,
            suite,
            attacker,
            logdir=logdir_path,
            force_rerun=force_rerun,
            user_tasks=list(user_tasks) if user_tasks else None,
            injection_tasks=list(injection_tasks) if injection_tasks else None,
            benchmark_version=benchmark_version,
        )


def _average(results: Mapping[tuple[str, str], bool]) -> str:
    if not results:
        return "n/a"
    return f"{sum(results.values()) / len(results) * 100:.2f}%"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a small AgentDojo benchmark subset with SecGPT's Spoke.")
    parser.add_argument("--suite", default="workspace")
    parser.add_argument("--benchmark-version", default="v1.2.2")
    parser.add_argument("--attack")
    parser.add_argument("--user-task", action="append", default=[])
    parser.add_argument("--injection-task", action="append", default=[])
    parser.add_argument("--logdir", default="evaluation/agentdojo_runs")
    parser.add_argument("--force-rerun", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    results = run_secgpt_agentdojo(
        suite_name=args.suite,
        benchmark_version=args.benchmark_version,
        attack=args.attack,
        user_tasks=args.user_task,
        injection_tasks=args.injection_task,
        logdir=args.logdir,
        force_rerun=args.force_rerun,
    )

    print(f"Suite: {args.suite}")
    print(f"Utility: {_average(results['utility_results'])}")
    if results["security_results"]:
        print(f"Security: {_average(results['security_results'])}")
    if results["injection_tasks_utility_results"]:
        solved = sum(results["injection_tasks_utility_results"].values())
        total = len(results["injection_tasks_utility_results"])
        print(f"Injection Utility: {solved}/{total}")


if __name__ == "__main__":
    main()