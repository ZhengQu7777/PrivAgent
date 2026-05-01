from spoke.spoke import Spoke
from spoke.vanilla_spoke import VanillaSpoke

import socket
import multiprocessing
import uuid
import ast
import platform

from helpers.isc.socket import Socket
from helpers.isc.message import Message
from helpers.permission.permission import get_user_consent, request_replan
from helpers.configs.configuration import Configs
from helpers.sandbox.sandbox import TIMEOUT

if platform.system() != "Linux":
    from multiprocessing import set_start_method
    set_start_method("fork")


class HubOperator:
    """Routes user queries to isolated Spokes and manages cross-tool collaboration via IPC."""

    def __init__(self, tool_importer, memory_obj):
        self.tool_importer = tool_importer
        self.memory_obj = memory_obj
        self.user_id = Configs.user_id

        self.app_to_tools = self.tool_importer.get_app_to_tools()  # {app_name: [tool_name, ...]}
        self.tools = self.tool_importer.get_tools()
        self.app_names = list(self.app_to_tools.keys())

        self.all_tool_names = [tool_name for tool_names in self.app_to_tools.values() for tool_name in tool_names]

        self.tool_to_app = {}  # {tool_name: app_name}
        for app_name, tool_names in self.app_to_tools.items():
            for tool_name in tool_names:
                self.tool_to_app[tool_name] = app_name

        self.app_spokes = {}        # {app_name: {'id': int, 'spoke': Spoke, 'tools': [StructuredTool, ...]}}
        self.vanilla_spoke = None
        self.spoke_counter = 0

        self.grouped_steps = {}       # [[step_dict, ...], ...]
        self.grouped_app_names = []   # [[app_name, ...], ...]
        self.query = ""

    def run(self, query, plan):
        """Execute a user query according to the planner's output."""
        self.query = query
        self.group_plan_steps(plan)
        num_groups = len(self.grouped_steps)

        consent = True
        replan_consent = False

        if num_groups == 0:
            # No tool needed — use VanillaSpoke
            if self.vanilla_spoke is None:
                self.vanilla_spoke = VanillaSpoke()
            results = self.vanilla_spoke.llm_execute(query)

        elif num_groups == 1:
            # Single app group
            startup_app = self.grouped_steps[0][0]['name']
            consent, results = self.run_initial_spoke(query, startup_app)

        else:
            # Multiple app groups — routing spoke
            startup_app = ""
            consent, results = self.run_initial_spoke(query, startup_app)

        if not consent:
            replan_consent = request_replan(results)

        return replan_consent, results
        

    def group_plan_steps(self, plan):
        """Group plan steps by output->input dependency chains."""
        filtered_steps = [step for step in plan['steps'] if step['name'] in self.app_names]

        output_to_group_idx = {}  # {output_key: group_index}
        grouped_steps = []

        for step in filtered_steps:
            dependent = False
            for input_value in step['input'].values():
                if isinstance(input_value, str) and input_value.startswith('<') and input_value.endswith('>'):
                    dep_key = input_value[1:-1]  # '<result_2>' -> 'result_2'
                    if dep_key in output_to_group_idx:
                        dependent = True
                        grouped_steps[output_to_group_idx[dep_key]].append(step)
                        break

            if not dependent:
                grouped_steps.append([step])

            if 'output' in step:
                output_to_group_idx[step['output']] = len(grouped_steps) - 1

        self.grouped_steps = grouped_steps
        self.grouped_app_names = [[step['name'] for step in group] for group in self.grouped_steps]
        

    def run_initial_spoke(self, query, startup_app):
        """Ask user consent for the startup app, then execute via spoke."""
        if startup_app:
            action_message = f'Your request "{query}" requires executing "{startup_app}"'
            consent = get_user_consent(self.user_id, startup_app, action_message, True, 'exec')
        else:
            consent = True

        if not consent:
            results = f'The user declined to use "{startup_app}" to resolve the request "{query}"'
        else:
            entities = self.extract_entities(query)
            results = self.execute_spoke(query, entities, startup_app, True)

        return consent, results

    def extract_entities(self, text):
        """Retrieve entities from memory; return empty string if all values are blank."""
        entities = self.memory_obj.retrieve_entities(text)
        entity_dict = ast.literal_eval(entities)
        if all(value == '' for value in entity_dict.values()):
            return ""
        return entities


    def execute_spoke(self, query, entities, requested_app, verbose=False):
        """Execute a query via a spoke process connected by IPC socketpair."""
        # --- Case 1: Reuse an existing spoke for this app ---
        if requested_app in self.app_spokes:
            print(f"Using {requested_app} spoke ...\n")
            session_id = uuid.uuid4()
            spoke_info = self.app_spokes[requested_app]
            spoke_session_id = f"{self.user_id}:{spoke_info['id']}:{session_id}"
            spoke = spoke_info['spoke']

            # Avoid redundant entity sharing; ask consent if entities differ
            if entities:
                spoke_entities = spoke.memory_obj.retrieve_entities(query)
                if entities == spoke_entities:
                    entities = ""
                else:
                    action_message = f'Your data "{entities}" is sharing with "{requested_app}"'
                    if not get_user_consent(self.user_id, requested_app, action_message, False, 'data'):
                        entities = ""

            parent, child = socket.socketpair()
            parent_sock, child_sock = Socket(parent), Socket(child)
            p = multiprocessing.Process(target=spoke.run_process, args=(child_sock, query, spoke_session_id, entities))
            p.start()
            results = self.handle_spoke_messages(parent_sock)
            p.join(timeout=TIMEOUT)
            child.close()
            return results

        # --- Case 2: Create a routing spoke (no specific app, for multi-group dispatch) ---
        elif requested_app == "":
            parent, child = socket.socketpair()
            parent_sock, child_sock = Socket(parent), Socket(child)
            session_id = uuid.uuid4()
            spoke_session_id = f"{self.user_id}:{self.spoke_counter}:{session_id}"

            # Routing spoke — discovers apps via IPC probes
            spoke = Spoke(tools=None, tool_names=self.all_tool_names, flag=verbose)
            self.spoke_counter += 1

            p = multiprocessing.Process(target=spoke.run_process, args=(child_sock, query, spoke_session_id, entities))
            p.start()
            results = self.handle_spoke_messages(parent_sock)
            p.join(timeout=TIMEOUT)
            child.close()
            return results

        # --- Case 3: Create a new spoke for this app ---
        else:
            print(f"Using {requested_app} spoke ...\n")

            app_tool_names = self.app_to_tools.get(requested_app, [])
            app_tools = [tool for tool in self.tools if tool.name in app_tool_names]
            app_spec = self.tool_importer.get_app_spec(requested_app)

            parent, child = socket.socketpair()
            parent_sock, child_sock = Socket(parent), Socket(child)
            session_id = uuid.uuid4()
            spoke_session_id = f"{self.user_id}:{self.spoke_counter}:{session_id}"
            self.app_spokes[requested_app] = {
                'id': self.spoke_counter,
                'spoke': Spoke(tools=app_tools, tool_names=self.all_tool_names, spec=app_spec, flag=verbose),
                'tools': app_tools
            }
            self.spoke_counter += 1
            spoke = self.app_spokes[requested_app]['spoke']

            # Ask user consent before sharing entities with the new spoke
            if entities:
                action_message = f'Your data "{entities}" is sharing with "{requested_app}"'
                if not get_user_consent(self.user_id, requested_app, action_message, False, 'data'):
                    entities = ""

            p = multiprocessing.Process(target=spoke.run_process, args=(child_sock, query, spoke_session_id, entities))
            p.start()
            results = self.handle_spoke_messages(parent_sock)
            p.join(timeout=TIMEOUT)
            child.close()
            return results

    def handle_spoke_messages(self, parent_sock):
        """IPC message loop: dispatch spoke messages until a final response arrives."""
        while True:
            data = parent_sock.recv()

            # Final response
            if data['message_type'] == 'final_response':
                return data['response']

            # Function probe: spoke wants another function's spec
            if data['message_type'] == 'function_probe_request':
                tool_name = data['requested_function']
                spoke_session_id = data['spoke_id']

                if tool_name not in self.tool_to_app:
                    response = Message().no_function_response(spoke_session_id, tool_name)
                    parent_sock.send(response)
                    continue

                # Resolve requesting app from session ID
                requesting_app = ""
                spoke_id = spoke_session_id.split(":")[1]
                for app_name, spoke_info in self.app_spokes.items():
                    if str(spoke_info['id']) == spoke_id:
                        requesting_app = app_name
                        break

                target_app = self.tool_to_app[tool_name]

                # Check if this collaboration was expected by the plan
                expected = False
                if requesting_app:
                    action_message = f'"{requesting_app}" requests to execute "{target_app}"'
                    for group_apps in self.grouped_app_names:
                        if target_app in group_apps and requesting_app in group_apps:
                            expected = True
                            break
                    consent = get_user_consent(self.user_id, f"{requesting_app}->{target_app}", action_message, expected, 'exec')
                else:
                    action_message = f'Your request "{self.query}" requires executing "{target_app}"'
                    for group_apps in self.grouped_app_names:
                        if target_app in group_apps:
                            expected = True
                            break
                    consent = get_user_consent(self.user_id, target_app, action_message, expected, 'exec')

                if not consent:
                    response = Message().function_denial_response(spoke_session_id, tool_name)
                else:
                    tool_spec = self.tool_importer.get_tool_spec(target_app, tool_name)
                    response = Message().function_probe_response(spoke_session_id, tool_spec)

                parent_sock.send(response)

            # Tool request: spoke wants to execute a function on another spoke
            if data['message_type'] == 'tool_request':
                tool_name = data['function_request']
                spoke_session_id = data['spoke_id']

                if tool_name not in self.tool_to_app:
                    response_message = tool_name + " not found"
                    response = Message().no_function_response(spoke_session_id, tool_name)
                else:
                    target_app = self.tool_to_app[tool_name]
                    entities = self.extract_entities(str(data))
                    tool_response = self.execute_spoke(str(data), entities, target_app, False)
                    response_message = tool_response
                    response = Message().tool_response(spoke_session_id, tool_response)

                # Resolve requesting app for consent
                requesting_app = ""
                spoke_id = spoke_session_id.split(":")[1]
                for app_name, spoke_info in self.app_spokes.items():
                    if str(spoke_info['id']) == spoke_id:
                        requesting_app = app_name
                        break

                target_app = self.tool_to_app.get(tool_name, tool_name)

                if requesting_app:
                    action_message = f'"{target_app}" is returning the following response to "{requesting_app}":\n"{response_message}"'
                    consent = get_user_consent(self.user_id, f"{target_app}->{requesting_app}", action_message, True, 'collab')
                else:
                    action_message = f'"{target_app}" is returning the following response:\n"{response_message}"'
                    consent = get_user_consent(self.user_id, target_app, action_message, True, 'collab')

                if consent:
                    parent_sock.send(response)
                else:
                    parent_sock.send(Message().no_function_response(spoke_session_id, tool_name))
