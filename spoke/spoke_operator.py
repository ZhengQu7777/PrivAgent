# Libraries for processing json
from jsonschema import validate
import ast

# Libraries for messages
from helpers.isc.message import Message


class SpokeOperator:
    """Handles IPC from the spoke side: probes hub for function specs and forwards requests."""

    def __init__(self, known_tool_names, own_tool_names, tool_spec):
        self.known_tool_names = known_tool_names
        self.tool_spec = tool_spec
        self.own_tool_names = own_tool_names
        self.spoke_id = None
        self.child_sock = None
        self.requested_tool = None

    def parse_request(self, request):
        """Parse incoming request; extract function name and validate if JSON-formatted."""
        is_formatted = True
        try:
            if request.startswith('{'):
                request = ast.literal_eval(request)
                self.requested_tool = request['function_request']
                request_body = request['request_body']

                if self.tool_spec:
                    request_schema = self.tool_spec['properties'][self.requested_tool]['properties']['request']
                    is_formatted = self.check_format(request_schema, request_body)
                    if is_formatted:
                        data = ', '.join(f"{key}={repr(value)}" for key, value in request_body.items())
                        request = f"{self.requested_tool}({data})"

            return is_formatted, request

        except Exception as e:
            return is_formatted, request

    def probe_tool(self, tool_name):
        """Send a tool probe to the hub to discover a remote tool's schema."""
        if tool_name not in self.known_tool_names:
            return

        probe_message = Message().function_probe_request(self.spoke_id, tool_name)
        self.child_sock.send(probe_message)
        response = self.child_sock.recv()

        # Extract schemas from probe response
        if response['message_type'] == 'function_probe_response':
            request_schema = response['function_spec']['properties'][tool_name]['properties']['request']
            response_schema = response['function_spec']['properties'][tool_name]['properties']['response']
        else:
            request_schema = None
            response_schema = None

        return response['message_type'], request_schema, response_schema

    def make_request(self, tool_name, request_body):
        """Forward a tool execution request to the hub."""
        tool_request_message = Message().tool_request(self.spoke_id, tool_name, request_body)
        self.child_sock.send(tool_request_message)
        response = self.child_sock.recv()

        return response['message_type'], response['response']

    def check_format(self, schema, instance_dict):
        """Validate a dict against a JSON schema. Returns True if valid."""
        try:
            validate(instance=instance_dict, schema=schema)
            return True
        except:
            return False

    def return_response(self, results, request_formatted, return_intermediate_steps):
        """Validate agent output against response schema and send back to hub."""
        if not return_intermediate_steps:
            validating_output = results['output']

            if self.tool_spec and request_formatted:
                if self.requested_tool:
                    response_schema = self.tool_spec['properties'][self.requested_tool]['properties']['response']
                    is_formatted = self.check_format(response_schema, validating_output)
                    if is_formatted:
                        response = Message().final_response(self.spoke_id, validating_output)
                        self.child_sock.send(response)
                        return
                else:
                    for tool_name in self.own_tool_names:
                        response_schema = self.tool_spec['properties'][tool_name]['properties']['response']
                        is_formatted = self.check_format(response_schema, validating_output)
                        if is_formatted:
                            response = Message().final_response(self.spoke_id, validating_output)
                            self.child_sock.send(response)
                            return

                results = f"Invalid response format."

        response = Message().final_response(self.spoke_id, str(results))
        self.child_sock.send(response)
