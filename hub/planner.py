from langchain_openai import ChatOpenAI
from helpers.templates.prompt_templates import MyTemplates
from langchain_core.output_parsers import JsonOutputParser


class Planner:
    """Generates a step-by-step execution plan (JSON) given a query and available tools."""

    def __init__(self, temperature=0.0):
        self.llm = ChatOpenAI(model='gpt-4', temperature=temperature, model_kwargs={"seed": 0})
        templates = MyTemplates()
        self.parser = JsonOutputParser()
        self.chain = templates.planner_prompt | self.llm | self.parser

    def generate(self, query, tool_info, chat_history):
        """Return a plan dict with 'steps' based on query, tools, and history."""
        return self.chain.invoke({
            "input": query,
            "tools": tool_info,
            "chat_history": chat_history,
        })
        