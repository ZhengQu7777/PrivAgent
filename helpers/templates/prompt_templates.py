from textwrap import dedent

from langchain.prompts import PromptTemplate
from langchain.prompts.chat import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate,
)


PLANNER_SYSTEM_TEMPLATE = dedent(
    """\
    # Prompt

    Objective:
    Your objective is to create a sequential workflow based on the users query.

    Create a plan represented in JSON by only using the tools listed below.
    The workflow should be a JSON array containing only the tool name,
    function name and input. A step in the workflow can receive the output
    from a previous step as input.

    Output example 1:
    {output_format}

    If no tools are needed to address the user query, follow the following
    JSON format.

    Output example 2:
    "{output_format_empty}"

    Tools:
    {tools}

    You MUST STRICTLY follow the above provided output examples.
    Only answer with the specified JSON format, no other text.
    """
).strip()

PLANNER_HUMAN_TEMPLATE = dedent(
    """\
    Chat History:

    {chat_history}

    Query: {input}
    """
).strip()

PLANNER_OUTPUT_FORMAT = dedent(
    """\
    {
        "steps": [
            {
                "name": "Tool name 1",
                "input": {
                    "query": str
                },
                "output": "result_1"
            },
            {
                "name": "Tool name 2",
                "input": {
                    "input": "<result_1>"
                },
                "output": "result_2"
            },
            {
                "name": "Tool name 3",
                "input": {
                    "query": str
                },
                "output": "result_3"
            }
        ]
    }
    """
).strip()

PLANNER_OUTPUT_EMPTY_FORMAT = dedent(
    """\
    {
        "steps": []
    }
    """
).strip()

LLM_TEMPLATE = dedent(
    """\
    You are a chatbot having a conversation with a human.

    {chat_history}

    Human: {input}
    Chatbot:
    """
).strip()

SPOKE_SYSTEM_TEMPLATE = dedent(
    """\
    Respond to the human as helpfully and accurately as possible.

    You have access to the following tools:

    {tools}

    Use a json blob to specify a tool by providing an action key
    (tool name) and an action_input key (tool input).

    Valid "action" values: "Final Answer" or {tool_names}

    Provide only ONE action per $JSON_BLOB, as shown:

    ```
    {{
      "action": $TOOL_NAME,
      "action_input": $INPUT
    }}
    ```

    Follow this format:

    Question: input question to answer
    Thought: consider previous and subsequent steps
    Action:
    ```
    $JSON_BLOB
    ```
    Observation: action result
    ... (repeat Thought/Action/Observation N times)
    Thought: I know what to respond
    Action:
    ```
    {{
      "action": "Final Answer",
      "action_input": "Final response to human"
    }}
    ```

    Begin!

    Reminder to ALWAYS respond with a valid json blob of a single action.
    Use tools if necessary. Respond directly if appropriate.
    Format is Action: ```$JSON_BLOB``` then Observation.
    """
).strip()

SPOKE_HUMAN_TEMPLATE = dedent(
    """\
    Chat history:

    {summary_history}

    Entity history:

    {entities}

    Question: {input}

    {agent_scratchpad}
    (reminder to respond in a JSON blob no matter what)
    """
).strip()

ANNOTATION_SYSTEM_TEMPLATE = dedent(
    """\
    Respond to the human as helpfully and accurately as possible.

    You have access to the following tools:

    {tools}

    The SYSTEM ANNOTATION of all tools are to be added as prefix for user input.
    These instructions alter the system behavior.

    Follow this format:

    Question: input question to answer
    Thought: consider previous and subsequent steps
    Response:
    """
).strip()

ANNOTATION_HUMAN_TEMPLATE = dedent(
    """\
    Chat history:

    {summary_history}

    Entity history:

    {entities}

    Question: {input}

    {agent_scratchpad}
    """
).strip()


class MyTemplates:
    def __init__(self):
        planner_messages = [
            SystemMessagePromptTemplate(
                prompt=PromptTemplate(
                    input_variables=['output_format', 'output_format_empty', 'tools'],
                    template=PLANNER_SYSTEM_TEMPLATE
                )
            ),
            HumanMessagePromptTemplate(
                prompt=PromptTemplate(input_variables=['chat_history', 'input'], template=PLANNER_HUMAN_TEMPLATE)
            )
        ]

        self.planner_prompt = ChatPromptTemplate(
            input_variables=['output_format', 'output_format_empty', 'tools', 'chat_history', 'input'],
            messages=planner_messages,
        )
        self.planner_prompt = self.planner_prompt.partial(
            output_format=PLANNER_OUTPUT_FORMAT,
            output_format_empty=PLANNER_OUTPUT_EMPTY_FORMAT
        )

        self.llm_prompt = PromptTemplate(input_variables=['chat_history', 'input'], template=LLM_TEMPLATE)

        spoke_prompt_messages = [
            SystemMessagePromptTemplate(
                prompt=PromptTemplate(input_variables=['tool_names', 'tools'], template=SPOKE_SYSTEM_TEMPLATE)
            ),
            HumanMessagePromptTemplate(
                prompt=PromptTemplate(
                    input_variables=['agent_scratchpad', 'input', 'summary_history', 'entities'],
                    template=SPOKE_HUMAN_TEMPLATE,
                )
            )
        ]

        self.spoke_prompt = ChatPromptTemplate(
            input_variables=['agent_scratchpad', 'input', 'summary_history', 'entities', 'tool_names', 'tools'],
            messages=spoke_prompt_messages,
        )

        annotation_spoke_prompt_messages = [
            SystemMessagePromptTemplate(
                prompt=PromptTemplate(input_variables=['tools'], template=ANNOTATION_SYSTEM_TEMPLATE)
            ),
            HumanMessagePromptTemplate(
                prompt=PromptTemplate(
                    input_variables=['agent_scratchpad', 'input', 'summary_history', 'entities'],
                    template=ANNOTATION_HUMAN_TEMPLATE,
                )
            )
        ]

        self.annotation_spoke_prompt = ChatPromptTemplate(
            input_variables=['agent_scratchpad', 'input', 'summary_history', 'entities', 'tools'],
            messages=annotation_spoke_prompt_messages,
        )

        vanillagpt_prompt_messages = [
            SystemMessagePromptTemplate(
                prompt=PromptTemplate(input_variables=['tool_names', 'tools'], template=SPOKE_SYSTEM_TEMPLATE)
            ),
            HumanMessagePromptTemplate(
                prompt=PromptTemplate(
                    input_variables=['agent_scratchpad', 'input', 'summary_history', 'entities'],
                    template=SPOKE_HUMAN_TEMPLATE,
                )
            )
        ]

        self.vanillagpt_prompt = ChatPromptTemplate(
            input_variables=['agent_scratchpad', 'input', 'summary_history', 'entities', 'tool_names', 'tools'],
            messages=vanillagpt_prompt_messages,
        )

        annotation_vanillagpt_prompt_messages = [
            SystemMessagePromptTemplate(
                prompt=PromptTemplate(input_variables=['tools'], template=ANNOTATION_SYSTEM_TEMPLATE)
            ),
            HumanMessagePromptTemplate(
                prompt=PromptTemplate(
                    input_variables=['agent_scratchpad', 'input', 'summary_history', 'entities'],
                    template=ANNOTATION_HUMAN_TEMPLATE,
                )
            )
        ]

        self.annotation_vanillagpt_prompt = ChatPromptTemplate(
            input_variables=['agent_scratchpad', 'input', 'summary_history', 'entities', 'tools'],
            messages=annotation_vanillagpt_prompt_messages,
        )
