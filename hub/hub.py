
from helpers.tools.tool_importer import ToolImporter
from hub.hub_operator import HubOperator
from hub.planner import Planner
from helpers.memory.memory import Memory

import re


class Hub:
    """Top-level coordinator: receives user queries, plans tool usage, and dispatches to HubOperator."""

    def __init__(self):
        self.tool_importer = ToolImporter()

        # Hub-level memory for cross-query conversation context
        self.memory_obj = Memory(name="hub")
        self.memory_obj.clear_long_term_memory()

        self.planner = Planner()
        self.hub_operator = HubOperator(self.tool_importer, self.memory_obj)
        self.query = ""

    def query_process(self, query=None):
        """Main entry: plan tools for a query, execute via hub_operator, handle replanning."""
        # Get user query from argument or stdin
        if query is None:
            self.query = input()
            if not self.query:
                return
        else:
            self.query = query

        # Retrieve candidate tools via semantic search
        tool_info = self.tool_importer.get_relevant_tools(self.query)

        # Load summary history so the planner has conversation context
        summary_history = ''
        summary_memory = self.memory_obj.get_summary_memory()
        if summary_memory:
            summary_history = str(summary_memory.load_memory_variables({})['summary_history'])

        # Planning + execution loop (re-plans if user declines)
        replan_consent = False
        while True:
            plan = self.planner.generate(self.query, tool_info, summary_history)

            try:
                replan_consent, response = self.hub_operator.run(query, plan)
            except Exception as e:
                print("\nSecGPT: An error occurred during execution.")
                print("Details: ", e)
                return

            self.memory_obj.record_history(str(query), str(response))

            if not replan_consent:
                break

            # Append declined plan context so planner can adjust
            summary_history = summary_history + "\n" + response

        # Parse and display the response
        if response:
            if response[0] == '{':
                pattern = r"[\"']output[\"']:\s*(['\"])(.*?)\1(?=,|\}|$)"
                match = re.search(pattern, response, re.DOTALL)
                output = match.group(2) if match else response
                    
                if 'Response' in output:
                    try:
                        output = output.split('Response: ')[1]
                    except:
                        pass
            else:
                output = response
            print("SecGPT: " + output + "\n")
        else:
            print("SecGPT: \n")
            