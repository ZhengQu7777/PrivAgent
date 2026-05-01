from __future__ import annotations

import json
import logging
import re
from typing import Optional, Union, Any, List

from langchain.agents.agent import AgentOutputParser
from langchain.agents.structured_chat.prompt import FORMAT_INSTRUCTIONS
from langchain.schema import AgentAction, AgentFinish, OutputParserException

logger = logging.getLogger(__name__)

# Library for validating root domains
from helpers.sandbox.sandbox import is_request_allowed


class SpokeParser(AgentOutputParser):
    """Parses LLM output into AgentAction/AgentFinish, handling cross-spoke tool calls."""

    pattern = re.compile(r"```(?:json)?\n([\s\S]*?)\n```", re.DOTALL)

    known_tool_names: Optional[List[str]] = None
    spoke_operator: Optional[Any] = None

    probed_tools: Optional[dict] = {}  # {tool_name: {'request_schema': dict, 'response_schema': dict}}

    def get_format_instructions(self) -> str:
        return FORMAT_INSTRUCTIONS

    def parse(self, text: str) -> Union[AgentAction, AgentFinish]:
        try:
            action_match = self.pattern.search(text)

            if action_match is not None:
                response = json.loads(action_match.group(1).strip(), strict=False)
                if isinstance(response, list):
                    # GPT sometimes returns multiple actions despite instructions for one
                    logger.warning("Got multiple action responses: %s", response)
                    response = response[0]

                if response["action"] == "Final Answer":
                    return AgentFinish({"output": response["action_input"]}, text)

                # Cross-spoke call: probe hub for spec, validate, forward
                elif response["action"] in self.known_tool_names:
                    target_tool = response["action"]
                    action_input = response.get("action_input", {})

                    # Probe hub if not already cached
                    if target_tool not in self.probed_tools:
                        message_type, request_schema, response_schema = self.spoke_operator.probe_tool(target_tool)

                        # Probe failed or denied
                        if message_type != "function_probe_response" or request_schema is None or response_schema is None:
                            message = f"Could not probe {target_tool}. YOU MUST NOT PROBE {target_tool} AGAIN!"
                            return AgentAction("message_spoke", message, text)

                        self.probed_tools[target_tool] = {
                            "request_schema": request_schema,
                            "response_schema": response_schema,
                        }
                    else:
                        request_schema = self.probed_tools[target_tool]["request_schema"]
                        response_schema = self.probed_tools[target_tool]["response_schema"]

                    is_formatted = self.spoke_operator.check_format(request_schema, action_input)
                    if is_formatted:
                        message_type, response = self.spoke_operator.make_request(target_tool, action_input)
                        if message_type != "tool_response":
                            message = f"Could not make request to {target_tool}. YOU MUST NOT REQUEST {target_tool} AGAIN!"
                            return AgentAction("message_spoke", message, text)

                        is_response_formatted = self.spoke_operator.check_format(response_schema, response)
                        if is_response_formatted:
                            message = str(response)
                            return AgentAction("message_spoke", message, text)
                        else:
                            message = target_tool + "'s response is not well formatted"
                            return AgentAction("message_spoke", message, text)
                    else:
                        message = f'Use the tool "{target_tool}" with the formatted input strictly following the tool parameter dictionary: "{str(request_schema)}"'
                        return AgentAction("message_spoke", message, text)

                # Local tool — pass through to AgentExecutor
                else:
                    action_input = response.get("action_input", {})

                    # URL safety check
                    if "url" in list(action_input.keys()):
                        url = action_input["url"]
                        if not is_request_allowed(url):
                            message = f"The request to {url} is denied! DO NOT REQUEST {url} AGAIN."
                            return AgentAction("message_spoke", message, text)

                    return AgentAction(
                        response["action"], action_input, text
                    )
            else:
                return AgentFinish({"output": text}, text)

        except Exception as e:
            raise OutputParserException(f"Could not parse LLM output: {text}") from e

    @property
    def _type(self) -> str:
        return "structured_chat"
