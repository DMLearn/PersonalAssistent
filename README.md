# Personal AI Task Assistant

A conversational AI assistant that manages your to-do list through natural language. Built with the **OpenAI Responses API** and **tool calling**, it demonstrates how to give an LLM persistent memory and the ability to take real actions.

## What it does

Talk to the assistant like you would to a human:

```
User: Create a task called "Buy groceries"
Assistant: Task 'Buy groceries' created with status 'todo'.

User: What tasks do I have?
Assistant: You have one task: Buy groceries (todo).

User: Mark "Buy groceries" as done
Assistant: Task 'Buy groceries' status updated to 'done'.
```

Behind the scenes the LLM decides **which tool to call** and **with what arguments** — you never need to use a specific syntax.

## Architecture

```
┌─────────────┐       ┌──────────────────┐       ┌────────────┐
│  User REPL  │──────▶│ PersonalAssistant │──────▶│  OpenAI    │
│  (main())   │◀──────│                  │◀──────│  LLM API   │
└─────────────┘       │  ┌──────────────┐│       └────────────┘
                      │  │ContextManager││
                      │  │ (memory)     ││
                      │  └──────────────┘│
                      │  ┌──────────────┐│
                      │  │  TasksStore   ││──────▶ todo.json
                      │  │  (TinyDB)    ││       (persistent)
                      │  └──────────────┘│
                      └──────────────────┘
```

### Key components

| Component | Role |
|---|---|
| **`PersonalAssistant`** | Orchestrates the conversation loop: user → LLM → tool execution → LLM → reply |
| **`ContextManager`** | Maintains conversation history and compacts it to save tokens |
| **`TasksStore`** | CRUD operations on tasks backed by TinyDB (`todo.json`) |
| **`_call_llm()`** | Recursive method that keeps calling the LLM until all tool calls are resolved |

### Tool calling flow

1. The user's message is added to the conversation context.
2. The context + tool definitions are sent to the LLM.
3. If the LLM returns `function_call` items, the assistant executes each one and appends the results.
4. The updated context is sent back to the LLM (recursive call) so it can generate a natural-language reply incorporating the tool results.
5. The context is compacted (tool-call metadata stripped) to keep token usage low.

## Setup

```bash
# Clone the repo
git clone <repo-url>
cd personal_assistant

# Install dependencies
pip install openai tinydb python-dotenv

# Configure your API key
echo 'OPENAI_API_KEY=sk-...' > .env

# Run
python step3.py
```

### Commands

| Command | Action |
|---|---|
| `/flush` | Clear all tasks and reset conversation memory |
| `/q` | Quit the assistant |

## Concepts demonstrated

- **LLM tool calling** — letting the model decide when and how to invoke functions
- **Recursive tool resolution** — handling chained tool calls until the LLM produces a final answer
- **Conversation memory management** — maintaining context across turns
- **Context compaction** — stripping internal metadata to reduce token usage
- **Persistent storage** — tasks survive across restarts via TinyDB

## Requirements

- Python 3.10+
- `openai >= 2.6`
- `tinydb >= 4.8`
- `python-dotenv`
