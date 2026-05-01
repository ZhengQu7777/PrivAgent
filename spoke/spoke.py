# Libraries for LLMs
from langchain_openai import ChatOpenAI

# Library for memory
from helpers.memory.memory import Memory

# Libraries for prompt templates
from helpers.templates.prompt_templates import MyTemplates

# Libraries for agents
from langchain.agents import AgentExecutor
from spoke.output_parser import SpokeParser
from langchain_core.runnables import RunnablePassthrough

# Library for spoke operator
from spoke.spoke_operator import SpokeOperator

# Libraries for tools
import json
from langchain.agents.format_scratchpad import format_log_to_str
from langchain.tools.render import render_text_description_and_args
from helpers.tools.tool_importer import create_message_spoke_tool
from helpers.tools.tool_importer import create_tool_placeholders
from helpers.tools.tool_importer import get_annotation_text

# Library for configuration
from helpers.configs.configuration import Configs

# Library for sandboxing
from helpers.sandbox.sandbox import set_mem_limit, drop_perms


class Spoke():
    """Sandboxed LLM agent that executes queries using assigned tools via IPC."""

    instance_count = 0

    def __init__(self, tools, tool_names, spec=None, temperature=0.0, flag=False):
        """Initialize a Spoke with assigned tools and an LLM agent."""
        Spoke.instance_count += 1
        self.return_intermediate_steps = flag

        if tools:
            self.tools = tools if isinstance(tools, list) else [tools]
            self.tool_name = self.tools[0].name
        else:
            self.tools = []
            self.tool_name = ""

        self.tool_spec = spec
        self.all_tool_names = tool_names
        self.own_tool_names = [tool.name for tool in self.tools]

        with open(Configs.installed_app_path, "r") as f:
            installed_app_config = json.load(f)

        self.external_tool_names = [
            tool_name for tool_name in self.all_tool_names if tool_name not in self.own_tool_names
        ]

        external_placeholders = create_tool_placeholders(self.external_tool_names)

        self.enabled_annotations_info = installed_app_config.get("enabled_annotations", [])
        self.enabled_annotations = [
            annotation_name for annotation_name in self.enabled_annotations_info if annotation_name not in self.own_tool_names
        ]

        # Create LLM
        self.llm = ChatOpenAI(model='gpt-4', temperature=temperature, model_kwargs={"seed": 0})

        # Set up memory
        if self.tool_name:
            self.memory_obj = Memory(name=self.tool_name)
        else:
            self.memory_obj = Memory(name="temp_spoke")
        self.memory_obj.clear_long_term_memory()
        self.memory = self.memory_obj.get_memory()

        # Set up spoke operator for IPC
        self.spoke_operator = SpokeOperator(
            self.all_tool_names,
            self.own_tool_names,
            self.tool_spec
        )

        # Build prompt template
        self.templates = MyTemplates()
        if self.tool_name in self.enabled_annotations_info:
            # Annotation spoke — text descriptions only
            self.prompt = self.templates.annotation_spoke_prompt
            self.prompt = self.prompt.partial(
                tools=get_annotation_text([self.tool_name]) + render_text_description_and_args(list(external_placeholders)),
            )
            agent_tools = external_placeholders
        else:
            # Standard spoke — real tools + external placeholders
            self.prompt = self.templates.spoke_prompt

            missing_vars = {"tools", "tool_names", "agent_scratchpad"}.difference(
                self.prompt.input_variables
            )
            if missing_vars:
                raise ValueError(f"Prompt missing required variables: {missing_vars}")

            # Combine real tools with external placeholders
            agent_tools = self.tools + external_placeholders
            self.prompt = self.prompt.partial(
                tools=render_text_description_and_args(list(agent_tools)),
                tool_names=", ".join([t.name for t in agent_tools]),
            )

        # Add message_spoke meta-tool and build agent pipeline
        self.llm_with_stop = self.llm.bind(stop=["Observation"])
        agent_tools.append(create_message_spoke_tool())

        self.agent = (
            RunnablePassthrough.assign(
                agent_scratchpad=lambda x: format_log_to_str(x["intermediate_steps"]),
            )
            | self.prompt
            | self.llm_with_stop
            | SpokeParser(
                known_tool_names=self.all_tool_names,
                spoke_operator=self.spoke_operator
            )
        )

        self.agent_chain = AgentExecutor.from_agent_and_tools(
            agent=self.agent,
            tools=agent_tools,
            verbose=Configs.debug_mode.value,
            memory=self.memory,
            handle_parsing_errors=True,
            return_intermediate_steps=self.return_intermediate_steps,
        )

    def execute(self, request, entities):
        """Run the agent chain on a request with optional entity context."""
        try:
            results = self.agent_chain.invoke(
                {'input': request, 'entities': entities},
                return_only_outputs=not self.return_intermediate_steps,
            )
        except:
            results = {"output": "An error occurred during spoke execution."}
        finally:
            return results

    def run_process(self, child_sock, request, spoke_id, entities):
        """Child process entry: apply sandbox, parse request, execute, return result."""
        set_mem_limit()
        drop_perms()

        self.spoke_operator.spoke_id = spoke_id
        self.spoke_operator.child_sock = child_sock

        request_formatted, request = self.spoke_operator.parse_request(request)
        if request_formatted:
            results = self.execute(request, entities)
        else:
            results = {"output": "Invalid request format. Please provide a valid json blob."}

        self.spoke_operator.return_response(results, request_formatted, self.return_intermediate_steps)

    @classmethod
    def get_instance_count(cls):
        return cls.instance_count
