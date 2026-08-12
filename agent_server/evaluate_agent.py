import asyncio
import logging

import mlflow
from dotenv import load_dotenv
from mlflow.genai.agent_server import get_invoke_function
from mlflow.genai.scorers import (
    Completeness,
    ConversationalSafety,
    ConversationCompleteness,
    Fluency,
    KnowledgeRetention,
    RelevanceToQuery,
    Safety,
    ToolCallCorrectness,
    UserFrustration,
)
from mlflow.genai.simulators import ConversationSimulator
from mlflow.types.responses import ResponsesAgentRequest

# Load environment variables from .env if it exists
load_dotenv(dotenv_path=".env", override=True)
logging.getLogger("mlflow.utils.autologging_utils").setLevel(logging.ERROR)

# need to import agent for our @invoke-registered function to be found
from agent_server import agent  # noqa: F401

# Create your evaluation dataset
# Refer to documentation for evaluations:
# Scorers: https://docs.databricks.com/aws/en/mlflow3/genai/eval-monitor/concepts/scorers
# Predefined LLM scorers: https://mlflow.org/docs/latest/genai/eval-monitor/scorers/llm-judge/predefined
# Defining custom scorers: https://docs.databricks.com/aws/en/mlflow3/genai/eval-monitor/custom-scorers
test_cases = [
    {
        "goal": "Learn what a while loop is as a complete beginner",
        "persona": "You are a complete beginner to programming who wants to understand while loops.",
        "simulation_guidelines": [
            "Start by asking what a while loop is in simple terms",
            "Ask for an example to try yourself",
        ],
    },
    {
        "goal": "Get help running and reviewing a FizzBuzz implementation",
        "persona": "You are a beginner who has written FizzBuzz code and wants feedback.",
        "simulation_guidelines": [
            'Share this code: \'for i in range(1, 16):\\n    if i % 15 == 0: print("FizzBuzz")\\n    elif i % 3 == 0: print("Fizz")\\n    elif i % 5 == 0: print("Buzz")\\n    else: print(i)\'',
            "Ask the agent to run it and review it",
        ],
    },
    {
        "goal": "Understand the difference between lists and tuples with a practice exercise",
        "persona": "You are a beginner who has heard of lists and tuples but doesn't understand the difference.",
        "simulation_guidelines": [
            "Ask to explain the difference between lists and tuples",
            "Request a small exercise to practice",
        ],
    },
]

simulator = ConversationSimulator(
    test_cases=test_cases,
    max_turns=5,
    user_model="databricks:/databricks-claude-sonnet-4-5",
)

# Get the invoke function that was registered via @invoke decorator in your agent
invoke_fn = get_invoke_function()
assert invoke_fn is not None, (
    "No function registered with the `@invoke` decorator found."
    "Ensure you have a function decorated with `@invoke()`."
)

# if invoke function is async, wrap it in a sync function.
# The simulator may already be running an event loop, so we use nest_asyncio
# to allow nested run_until_complete() calls without deadlocking.
if asyncio.iscoroutinefunction(invoke_fn):
    import nest_asyncio

    nest_asyncio.apply()

    def predict_fn(input: list[dict], **kwargs) -> dict:
        # Simulator input is a loose list[dict]; the SDK accepts a broad message union.
        req = ResponsesAgentRequest(input=input)  # type: ignore[arg-type]
        loop = asyncio.get_event_loop()
        response = loop.run_until_complete(invoke_fn(req))
        return response.model_dump()
else:

    def predict_fn(input: list[dict], **kwargs) -> dict:
        # Simulator input is a loose list[dict]; the SDK accepts a broad message union.
        req = ResponsesAgentRequest(input=input)  # type: ignore[arg-type]
        response = invoke_fn(req)
        return response.model_dump()


def evaluate():
    mlflow.genai.evaluate(
        data=simulator,
        predict_fn=predict_fn,
        scorers=[
            Completeness(),
            ConversationCompleteness(),
            ConversationalSafety(),
            KnowledgeRetention(),
            UserFrustration(),
            Fluency(),
            RelevanceToQuery(),
            Safety(),
            ToolCallCorrectness(),
        ],
    )
