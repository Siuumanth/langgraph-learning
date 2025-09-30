# Lang graph

LangGraph is a Python framework built on LangChain that allows you to define **stateful, multi-step AI workflows** as a **graph** structure.1 It is designed specifically for building complex, reliable AI **agents** by managing cycles, branches, and persistent state.2

---

## 1. LangGraph Core Concepts (Theory) 🧠

LangGraph is modeled after a **state machine**, where the execution flow is determined by the output of the current step and the overall state.3

| Concept          | Description                                                                                                                                                  | Analogy                                                          |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------- |
| **State**        | The **shared, mutable memory** (like a whiteboard) that all components read from and write to. It's typically defined using a `TypedDict` or Pydantic model. | A **whiteboard** visible to all workstations (nodes).            |
| **Nodes**        | The **computational units** that perform actions. A node is usually a simple Python function, an LLM call, or a tool executor.                               | A **workstation** in a factory (each does one specific job).     |
| **Edges**        | The **connections** between nodes that define the flow of execution. Edges determine which node runs next.                                                   | **Conveyor belts** or **railway switches** guiding product flow. |
| **Cycles**       | The ability to **loop** back to a previous node. This is the key feature that enables agentic behavior (e.g., plan, execute tool, re-plan).                  | A **feedback loop** for refinement or iteration.                 |
| **`StateGraph`** | The main class used to define and compile the graph structure and its state schema.                                                                          | The **blueprint** of the entire workflow.                        |

---

## 2. Nodes and Edges Implementation (Basic Code)

To build a basic LangGraph, you need three things: a **State** (memory), **Nodes** (functions), and **Edges** (flow definition) using the `StateGraph` builder.4

### Step 1: Define the Shared State Schema

We define the shared memory structure using `TypedDict`. This example uses a simple list of strings, with `operator.add` as the **reducer** to ensure new values are appended, not overwritten.

Python

```python
from typing import Annotated, List
from typing_extensions import TypedDict
from operator import add
from langgraph.graph import StateGraph, START, END

# Define the shared state structure
class GraphState(TypedDict):
    """Represents the state of our graph."""
    # Annotated[List[str], add] means that any update to 'messages' 
    # will be ADDED to the existing list, not replace it.
    messages: Annotated[List[str], add] 
```

### Step 2: Define the Nodes (Functions)

Nodes are simple Python functions that accept the `state` as input, perform work, and return a dictionary of **state updates**.5

Python

```python
def research_node(state: GraphState) -> dict:
    """A node that performs a research step."""
    input_message = state["messages"][-1]
    
    # Simple logic: assume research is finding a fact
    fact = f"The capital of LangLand is GraphCity, based on query: {input_message}"
    
    print(f"-> RESEARCH: Found fact for '{input_message}'")
    
    # Return an update dictionary
    return {"messages": [fact]}

def format_answer_node(state: GraphState) -> dict:
    """A node that formats the final answer."""
    fact = state["messages"][-1]
    final_answer = f"The final answer is: {fact}"
    
    print("-> FORMAT: Finalizing answer.")
    
    # Return the final update
    return {"messages": [final_answer]}
```

### Step 3: Build and Compile the Graph

We connect the nodes using edges and define the starting and ending points.

Python

```python
# 1. Initialize the StateGraph with the schema
builder = StateGraph(GraphState)

# 2. Add the nodes to the graph
builder.add_node("researcher", research_node)
builder.add_node("formatter", format_answer_node)

# 3. Add Edges to define the flow

# Set the entry point: Start -> researcher
builder.add_edge(START, "researcher")

# Simple/Direct Edge: researcher -> formatter
builder.add_edge("researcher", "formatter")

# Set the finish point: formatter -> END
builder.add_edge("formatter", END)

# 4. Compile the graph into a runnable object
app = builder.compile()

print("Graph compiled successfully!")
```

### Step 4: Invoke the Graph

The graph is invoked with an initial state dictionary that contains the user's input.

Python

```python
# Initial State must match the schema keys
initial_input = {"messages": ["What is the capital of LangLand?"]}

# Invoke the graph
final_state = app.invoke(initial_input)

print("\n--- Final State ---")
# The final list contains the original message + all updates
for msg in final_state["messages"]:
    print(msg)
```

**Output:**

```python
Graph compiled successfully!
-> RESEARCH: Found fact for 'What is the capital of LangLand?'
-> FORMAT: Finalizing answer.

--- Final State ---
What is the capital of LangLand?
The capital of LangLand is GraphCity, based on query: What is the capital of LangLand?
The final answer is: The capital of LangLand is GraphCity, based on query: What is the capital of LangLand?
```



---


# Reducers in lang graph

**LangGraph reducers** are a fundamental concept that defines **how state updates are applied** to specific keys or "channels" within your graph's state object.1

In essence, a reducer is a function that tells LangGraph how to combine the **old value** of a state key with the **new value** returned by a node.2 This is crucial for managing complex, multi-step, and especially parallel workflows in AI agents.3

## Purpose and Function

The core purpose of a reducer is to prevent **data loss** and manage **conflicts** when a node returns an update.4

|Scenario|Default Behavior (No Reducer)|Behavior **With** a Reducer|
|---|---|---|
|**Basic Update**|The new value **overwrites** the old value.|The reducer function is executed to merge `old_value` and `new_value`.|
|**Accumulation**|If a node returns a new message list, the old history is **lost**.|A reducer (like `operator.add` or `add_messages`) **appends** the new message to the existing list.|
|**Parallel Execution**|If two parallel nodes update the same key, one update **overwrites** the other, causing an `InvalidUpdateError`.|The reducer **combines** the two updates logically (e.g., merging two lists of suggestions) to avoid the error.|

---
## How to Use Reducers

Reducers are specified in the **State Schema** (a `TypedDict` or Pydantic model) by using the `Annotated` type hint.

### 1. Using Built-in Reducers
LangGraph provides specialized reducers, especially for message histories:6

|Reducer|Use Case|
|---|---|
|`operator.add`|Concatenating lists or adding numerical values.|
|`add_messages`|The standard reducer for adding new messages to a chat history list, correctly handling `AnyMessage` types.|

**Example (using Python's `operator.add`):**

Python

```python
from typing import Annotated, List
from typing_extensions import TypedDict
from operator import add
from langchain_core.messages import AnyMessage

class AgentState(TypedDict):
    # The 'messages' key will use the 'add_messages' reducer to append new messages
    messages: Annotated[List[AnyMessage], add_messages] 
    
    # The 'count' key will use 'operator.add' to sum numerical updates
    count: Annotated[int, add]
```

### 2. Custom Reducers

You can define any Python function as a custom reducer to handle complex merging logic.7

**Example (for merging unique lists):**

Python

```python
def merge_unique_list(old_list: list, new_list: list) -> list:
    """Merges two lists, keeping only unique elements from the new list."""
    return old_list + [item for item in new_list if item not in old_list]

class CustomState(TypedDict):
    suggestions: Annotated[List[str], merge_unique_list] 
```

The video below offers a detailed tutorial on implementing reducers in LangGraph for state management.

Understanding Reducers in LangGraph: How State Updates Work (With Examples!)







## LLM API:

When you chat with a model in a **UI** (like ChatGPT, Gemini, Claude website):
- The frontend (chat box) feels natural → you type text, model replies.
- Behind the scenes, the UI converts your input into the **structured API format**:
    ```json
    [
      {"role": "system", "content": "You are ChatGPT."},
      {"role": "user", "content": "Hi"},
      {"role": "assistant", "content": "Hello! How can I help?"}
    ]
    ```

---
When you use the **API directly**:
- You have to build that message list yourself.
- That’s why you see `"role": "user"` and `"content": "..."` in your code.
- Each turn, you add new entries to the `messages` list and send it again.

---





---




# Agent with tools 


# 📝 Detailed Notes on the LLM + Tools Graph Setup

---

## 1. Introduction

The goal of this program is to create a chatbot that can **answer normal text queries** _and_ intelligently decide when to call a **custom tool** (a Python function) to fetch data. The **tool** here is a stock price retriever.

Instead of writing an `if`/`else` ourselves, we let the **LLM decide**:

- If the user asks something factual (e.g., _"What’s AMZN price?"_), the LLM issues a tool call.
- If not, it just responds directly.

The **LangGraph `StateGraph`** acts as a workflow engine that wires the steps (chatbot node → tools node → back to chatbot → end).

---

```python
from dotenv import load_dotenv
from typing import TypedDict, Annotated

load_dotenv()

from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode, tools_condition
from IPython.display import display, Image

# ---- State Definition ----
class State(TypedDict):
    messages: Annotated[list, add_messages]  # conversation history

# ---- Define a Tool ----
@tool
def get_stock_price(symbol: str) -> float:
    '''Return the current price of a stock given the stock symbol.'''
    return {
        "MSFT": 200.3,
        "AAPL": 100.4,
        "AMZN": 150.0,
        "RIL": 87.6
    }.get(symbol, 0.0)

tools = [get_stock_price]  

# ---- LLM with Tools ----
llm = init_chat_model("google_genai:gemini-2.0-flash")
llm_with_tools = llm.bind_tools(tools)

# ---- Chatbot Node ----
def chatbot(state: State) -> State:  
    return {
        "messages": llm_with_tools.invoke(state["messages"])
    }

# ---- Build Graph ----
builder = StateGraph(State)
builder.add_node(chatbot)
builder.add_node("tools", ToolNode(tools))

# Flow: START → chatbot
builder.add_edge(START, "chatbot")

# Conditional edges: if tool call → go to "tools"; else → END
builder.add_conditional_edges("chatbot", tools_condition,
    {
        "tools": "tools", 
        END: END 
    }
)

# If a tool is called, feed its result back to chatbot → then END
builder.add_edge("tools", "chatbot")
builder.add_edge("chatbot", END)

graph = builder.compile()

# ---- Run Graph ----
state = graph.invoke({
    "messages": [{"role": "user", "content": "What is the price of AMZN stock right now?"}]
})

print(state["messages"][-1].content)

```

## 2. Step-by-Step Explanation

### **(a) Imports and Setup**

```python
from dotenv import load_dotenv
from typing import TypedDict, Annotated
load_dotenv()
```

- `dotenv` loads API keys from `.env` (needed if you’re using services like OpenAI/Gemini).
    
- `TypedDict` defines a structured state object. `Annotated` with `add_messages` lets LangGraph know _this field holds conversation history_.
    

So: the **graph state** = a dictionary with a `messages` list.

---

### **(b) Defining the Tool**

```python
@tool
def get_stock_price(symbol: str) -> float:
    '''Return the current price of a stock given the stock symbol.'''
    return {
        "MSFT": 200.3,
        "AAPL": 100.4,
        "AMZN": 150.0,
        "RIL": 87.6
    }.get(symbol, 0.0)
```

- `@tool` is a LangChain decorator. It:
    
    1. Wraps the function with metadata (docstring, params, return type).
        
    2. Exposes it to the LLM in the same way as an API schema (like OpenAPI spec).
        
    3. Lets the LLM say: _"Call get_stock_price with symbol=AMZN"_ instead of guessing text.
        

This is why LLMs can “decide” to use your Python function.

---

### **(c) Initializing the Model**

```python
llm = init_chat_model("google_genai:gemini-2.0-flash")
llm_with_tools = llm.bind_tools(tools)
```

- `llm` is just a plain chat model (like a text generator).
    
- `bind_tools(tools)` reconfigures the model:
    
    - It now knows about `get_stock_price`.
        
    - Its output schema changes: instead of only `"role": "assistant", "content": "..."`, it may return `"tool_calls": [...]` when it decides a tool is needed.
        

Without this binding, your tool would never be triggered.

---

### **(d) Chatbot Node**

```python
def chatbot(state: State) -> State:  
    return {
        "messages": llm_with_tools.invoke(state["messages"])
    }
```

- This is the **brain node**:
    
    - Input = conversation history.
        
    - Output = either (a) text response or (b) a structured tool call.
        

Because we used `llm_with_tools`, it can produce tool calls.

---

### **(e) Tool Node**

```python
builder.add_node("tools", ToolNode(tools))
```

- `ToolNode` takes any tool call the LLM emits and executes the actual Python function.
    
- It transforms _intention_ → _action_.
    
- E.g., LLM says: `{ "tool": "get_stock_price", "args": {"symbol": "AMZN"} }` → Python runs `get_stock_price("AMZN")`.
    

---

### **(f) Graph Construction**

```python
builder = StateGraph(State)
builder.add_node(chatbot)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "chatbot")
```

- Graph always begins at `START`.
    
- First step: run the chatbot node.
    

---

### **(g) Conditional Routing**

```python
builder.add_conditional_edges("chatbot", tools_condition,
    {
        "tools": "tools", 
        END: END 
    }
)
```

- After chatbot runs, we check:
    
    - If output includes a tool call → go to `tools`.
        
    - If no tool call → go directly to `END`.
        

This decision is automated by `tools_condition`.

---

### **(h) Feeding Tool Results Back**

```python
builder.add_edge("tools", "chatbot")
builder.add_edge("chatbot", END)
```

- If a tool executes, its raw result goes back into `chatbot`.
    
- The chatbot then **phrases the result nicely** into a natural sentence.
    
- Finally → `END`.
    

Without this loop, user would just see `150.0` instead of:  
_"The current price of AMZN is 150.0."_

---

### **(i) Running the Graph**

```python
graph = builder.compile()
state = graph.invoke({
    "messages": [{"role": "user", "content": "What is the price of AMZN stock right now?"}]
})
print(state["messages"][-1].content)
```

- `graph.invoke` runs the whole flow:
    
    1. User input is passed to chatbot.
        
    2. Chatbot decides → tool call.
        
    3. Tool executes.
        
    4. Result fed back to chatbot.
        
    5. Final response returned.
        

---

## 3. Output Example

User query:

```
What is the price of AMZN stock right now?
```

Final chatbot output:

```
The current price of AMZN stock is 150.0.
```

---

## 4. Key Insights

- **LLM is the planner, tools are executors.**
    
- `@tool` converts normal functions into callable APIs for the model.
    
- `bind_tools` is critical: without it, LLM doesn’t know your tool exists.
    
- **LangGraph flow** ensures modular orchestration: you can add more tools or nodes without changing chatbot logic.
    
- Returning tool results into the chatbot makes responses user-friendly.
    

---

⚡ In essence: This pattern is how you move from a plain chatbot → a real **agentic assistant** that mixes reasoning with action.

---

Do you want me to expand this further into a **real-world analogy** (like how the LLM acts as a manager who assigns tasks to employees = tools), so it sticks more intuitively?