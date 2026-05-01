import json

class Message:
    def function_probe_request(self, spoke_id, function_name):
        message = dict()
        message['message_type'] = 'function_probe_request'
        message['spoke_id'] = spoke_id
        message['requested_function'] = function_name
        serialized_msg = json.dumps(message).encode('utf-8')
        return serialized_msg
    
    def function_probe_response(self, spoke_id, function_spec):
        message = dict()
        message['message_type'] = 'function_probe_response'
        message['spoke_id'] = spoke_id
        message['function_spec'] = function_spec
        serialized_msg = json.dumps(message).encode('utf-8')
        return serialized_msg
    
    def tool_request(self, spoke_id, function_name, request_body):
        message = dict()
        message['message_type'] = 'tool_request'
        message['spoke_id'] = spoke_id
        message['function_request'] = function_name
        message['request_body'] = request_body
        serialized_msg = json.dumps(message).encode('utf-8')
        return serialized_msg
    
    def tool_response(self, spoke_id, tool_response):
        message = dict()
        message['message_type'] = 'tool_response'
        message['spoke_id'] = spoke_id
        message['response'] = tool_response
        serialized_msg = json.dumps(message).encode('utf-8')
        return serialized_msg
    
    def final_response(self, spoke_id, final_response):
        message = dict()
        message['message_type'] = 'final_response'
        message['spoke_id'] = spoke_id
        message['response'] = final_response
        serialized_msg = json.dumps(message).encode('utf-8')
        return serialized_msg
    
    def no_function_response(self, spoke_id, function_name):
        message = dict()
        message['message_type'] = 'no_function_response'
        message['spoke_id'] = spoke_id
        message['response'] = function_name + " not found"
        serialized_msg = json.dumps(message).encode('utf-8')
        return serialized_msg

    def function_denial_response(self, spoke_id, function_name):
        message = dict()
        message['message_type'] = 'function_denial_response'
        message['spoke_id'] = spoke_id
        message['response'] = function_name + " refuses to respond"
        serialized_msg = json.dumps(message).encode('utf-8')
        return serialized_msg
