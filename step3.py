"""
Personal AI Task Assistant with Tool Calling and Conversation Memory

A conversational AI assistant that can create, search, and update tasks using
natural language. Built with the OpenAI Responses API and tool calling, it
demonstrates how to give an LLM agent persistent memory and the ability to
take real actions on behalf of the user.

Key concepts implemented:
    - **Tool calling**: The LLM decides when to invoke functions (create_task,
      find_task, update_task_status) and the assistant executes them automatically.
    - **Conversation memory**: A ContextManager maintains the full message history
      so the assistant remembers what was said earlier in the session.
    - **Context compaction**: An optional optimization that strips internal
      function-call metadata from the context, keeping only human-readable
      messages to reduce token usage.
    - **Persistent storage**: Tasks are stored in a TinyDB JSON file so they
      survive across restarts.

Usage:
    $ export OPENAI_API_KEY="sk-..."
    $ python step3.py

    User: Create a task called "Buy groceries"
    Assistant: Task 'Buy groceries' created with status 'todo'.
    User: What tasks do I have?
    Assistant: You have one task: Buy groceries (todo).
    User: Mark "Buy groceries" as done
    Assistant: Task 'Buy groceries' status updated to 'done'.
    User: /flush       # clears all tasks and resets conversation
    User: /q           # quits

Requirements:
    openai, tinydb, python-dotenv
"""

from openai import OpenAI
import os
import dotenv
from tinydb import TinyDB, Query
from enum import Enum

dotenv.load_dotenv()

# --------------------------------------------------------------------------- #
#  OpenAI client – reads OPENAI_API_KEY (and optional OPENAI_BASE_URL) from
#  a .env file so credentials never appear in source code.
# --------------------------------------------------------------------------- #
CLIENT = OpenAI(
    base_url=os.getenv("OPENAI_BASE_URL"),
    api_key=os.getenv("OPENAI_API_KEY")
)

class ContextManager:
    """Maintains the conversation history between the user and the LLM.

    The context is a list of messages that mixes plain dicts (user messages,
    tool-call outputs) with SDK response objects (assistant messages, function
    calls).  ContextManager provides helpers to append, inspect, compact, and
    reset this list so the rest of the code doesn't need to worry about the
    mixed types.
    """

    def __init__(self):
        self.messages: list[dict] = []

    def add_user_message(self, message: str):
        """Append a new user message to the conversation history."""
        self.messages.append({
            "role": "user", "content": message
        })

    def update_messages(self, messages: list[dict]):
        """Replace the full message list (used after an LLM round-trip)."""
        self.messages = messages

    def get_repr(self):
        """Return a human-readable summary of the current context (debugging helper)."""
        msgs = []
        for elem in self.messages:
            if type(elem) is dict:
                if 'role' in elem:
                    msgs.append(elem['role'] + ': ' + elem['content'][:15] + '...')
                else:
                    msgs.append(elem['type'] + ': ' + elem['output'][:15] + '...')
            else:
                msgs.append(str(elem.type))
        return 'Context:\n\t' + "\n\t".join(msgs) + '\n-------'

    def get_context(self) -> list[dict]:
        """Return a shallow copy of the message list."""
        return self.messages.copy()

    def compact(self):
        """Remove tool-call metadata, keeping only user and assistant messages.

        After each LLM round-trip the context accumulates function_call and
        function_call_output entries.  Compacting strips those out so the
        context stays small and token-efficient while still preserving the
        conversational thread.
        """
        new_messages = []
        for msg in self.messages:
            if isinstance(msg, dict) and 'role' in msg:
                new_messages.append(msg)
            elif hasattr(msg, 'type') and msg.type == 'message':
                new_messages.append({
                    "role": "assistant",
                    "content": msg.content[0].text
                })
        self.messages = new_messages

    def reset(self):
        """Clear all messages (used alongside TasksStore.flush)."""
        self.messages = []
        
class MatchType(Enum):
    """Supported search strategies for TasksStore.find_task."""
    EQ = "eq"
    CONTAINS = "contains"


class TasksStore:
    """Thin persistence layer around TinyDB for managing tasks.

    Each task is a JSON document with at least two fields:
        - **name** (str): a short description of what needs to be done.
        - **status** (str): current state, e.g. ``"todo"``, ``"in_progress"``,
          or ``"done"``.

    The database is stored in ``todo.json`` in the working directory so tasks
    persist between runs.
    """

    def __init__(self):
        self.db = TinyDB('todo.json')

    def create_task(self, name: str, status: str = 'todo') -> str:
        """Insert a new task document and return a confirmation string."""
        self.db.insert({'name': name, 'status': status})
        return f"Task '{name}' created with status '{status}'"

    def find_task(self, key: str, value: str, match: MatchType = MatchType.EQ) -> str:
        """Search tasks by an exact field value or a regex pattern.

        Args:
            key:   The document field to search (e.g. ``"name"`` or ``"status"``).
            value: The value (or regex pattern) to match against.
            match: ``"eq"`` for exact equality, ``"contains"`` for regex matching.

        Returns:
            A string representation of the matching documents, or a
            "not found" message.
        """
        TaskQuery = Query()
        if match == MatchType.EQ.value:
            results = self.db.search(TaskQuery[key] == value)
        else:
            results = self.db.search(TaskQuery[key].matches(value))

        if not results:
            return f"No tasks found with {key}='{value}'"
        return str(results)

    def update_task_status(self, name: str, new_status: str) -> str:
        """Change the status of every task whose name matches exactly."""
        TaskQuery = Query()
        self.db.update({'status': new_status}, TaskQuery.name == name)
        return f"Task '{name}' status updated to '{new_status}'"

    def flush(self):
        """Delete all tasks from the database."""
        self.db.truncate()


class PersonalAssistant:
    """Orchestrates the conversation loop between the user, the LLM, and task tools.

    On each ``send_message`` call the assistant:
        1. Adds the user message to the context.
        2. Sends the context + tool definitions to the LLM.
        3. If the LLM returns tool calls, executes them and feeds the results
           back (recursively, so chained tool calls work).
        4. Compacts the context to save tokens.
        5. Returns the final assistant text to the caller.
    """

    def __init__(self):
        # ------------------------------------------------------------------ #
        #  Tool definitions – these JSON schemas tell the LLM what functions
        #  are available and how to call them.  The ``name`` field must match
        #  a key in ``self.tool_map`` so the dispatcher can route calls.
        # ------------------------------------------------------------------ #
        self.tools = [
            {
                "type": "function",
                "name": "find_task",
                "description": "Find tasks by field value or by field value pattern. Use this to list tasks or search for specific ones.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "key": {"type": "string",
                                "description": "The field name to search by (e.g., 'name', 'status')"},
                        "value": {"type": "string", "description": "The value to search for"},
                        "match": {"type": "string", "enum": ["eq", "contains"],
                                  "description": "Match type: 'eq' for exact match, 'contains' for pattern match"}
                    },
                    "required": ["key", "value"]
                }
            },
            {
                "type": "function",
                "name": "create_task",
                "description": "Create a new task with a given name and status. If status is not provided, it defaults to 'todo'.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "The name of the task"},
                        "status": {"type": "string", "description": "The status of the task. Defaults to 'todo'."}
                    },
                    "required": ["name"]
                }
            },
            {
                "type": "function",
                "name": "update_task_status",
                "description": "Update the status of an existing task by its name.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "The name of the task to update"},
                        "new_status": {"type": "string", "description": "The new status for the task"}
                    },
                    "required": ["name", "new_status"]
                }
            }
        ]
        # Persistent task storage (TinyDB-backed)
        self.tasks_store = TasksStore()

        # Maps tool names to their Python implementations so the dispatcher
        # can call the right function when the LLM emits a function_call.
        self.tool_map = {
            "find_task": self.tasks_store.find_task,
            "create_task": self.tasks_store.create_task,
            "update_task_status": self.tasks_store.update_task_status
        }

        # Conversation memory
        self.context_manager = ContextManager()
        
    def send_message(self, message: str) -> str:
        """Process a single user message and return the assistant's reply.

        This is the main entry point for the conversation loop.  It handles
        the full round-trip: context update -> LLM call (with possible tool
        calls) -> context compaction -> extract and return the reply text.
        """
        self.context_manager.add_user_message(message)
        context = self.context_manager.get_context()
        context = self._call_llm(context)
        self.context_manager.update_messages(context)
        self.context_manager.compact()

        # Walk backwards through the context to find the latest assistant reply
        for item in reversed(self.context_manager.get_context()):
            if isinstance(item, dict) and item.get("role") == "assistant":
                return item.get("content")
            elif hasattr(item, "type") and item.type == "message":
                return item.content[0].text
        return "No response from assistant"
    
    def _call_llm(self, messages: list[dict]) -> list[dict]:
        """Send the conversation to the LLM and execute any requested tool calls.

        The method works recursively: if the LLM's response contains one or
        more ``function_call`` items, each tool is invoked, its result is
        appended as a ``function_call_output``, and the updated context is
        sent back to the LLM so it can incorporate the results into its
        final reply.  Recursion stops when the LLM responds with a plain
        message (no tool calls).
        """
        response = CLIENT.responses.create(
            model="gpt-4o-mini",
            input=messages,
            tools=self.tools
        )
        messages += response.output

        # Execute every tool the LLM decided to call
        has_tool_call = False
        for item in response.output:
            if item.type == "function_call":
                has_tool_call = True
                tool_result = self.tool_map[item.name](
                    **eval(item.arguments)
                )
                # Feed the tool output back in the format the Responses API expects
                messages.append({
                    "type": "function_call_output",
                    "call_id": item.call_id,
                    "output": tool_result
                })

        if not has_tool_call:
            return messages

        # The LLM still needs to see the tool results, so recurse
        return self._call_llm(messages)

    def flush(self):
        """Wipe all tasks and conversation history (hard reset)."""
        self.tasks_store.flush()
        self.context_manager.reset()


# --------------------------------------------------------------------------- #
#  Interactive REPL
# --------------------------------------------------------------------------- #

def main():
    """Launch an interactive chat session with the personal assistant.

    Special commands:
        /q      – quit the session
        /flush  – clear all tasks and reset conversation memory
    """
    assistant = PersonalAssistant()
    while True:
        try:
            user_input = input("User: ").strip()
            if not user_input:
                continue

            if user_input == "/q":
                break
            elif user_input == "/flush":
                assistant.flush()
                print("[INFO] Flushed")
                continue

            response = assistant.send_message(user_input)
            print(f"Assistant: {response}")
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break


if __name__ == "__main__":
    main()
