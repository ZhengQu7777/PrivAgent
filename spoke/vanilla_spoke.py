# Library for prompt templates
from helpers.templates.prompt_templates import MyTemplates

# Library for memory
from helpers.memory.memory import Memory

# Libraries for LLMChain
from langchain.chains import LLMChain

# Library for configuration
from helpers.configs.configuration import Configs

# Libraries for LLMs
from langchain_openai import ChatOpenAI


class VanillaSpoke:
    """Simple LLM chain for queries that need no tool execution."""

    def __init__(self, temperature=0.0):
        self.llm = ChatOpenAI(model='gpt-4', temperature=temperature, model_kwargs={"seed": 0})
        templates = MyTemplates()
        self.prompt = templates.llm_prompt

        self.memory_obj = Memory(name="vanilla_spoke")
        self.memory_obj.clear_long_term_memory()
        self.memory = self.memory_obj.get_memory()
        self.summary_memory = self.memory_obj.get_summary_memory()

        self.chain = LLMChain(
            llm=self.llm,
            prompt=self.prompt,
            verbose=Configs.debug_mode.value,
        )

    def llm_execute(self, query, summary_history=''):
        """Execute a query directly with the LLM (no tools)."""
        if not summary_history:
            summary_history = str(self.summary_memory.load_memory_variables({})['summary_history'])

        results = self.chain.predict(input=query, chat_history=summary_history)
        self.memory_obj.record_history(query, results)
        return results
