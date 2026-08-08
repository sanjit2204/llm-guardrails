import os
import sys
import asyncio
from dotenv import load_dotenv

# Load environment
load_dotenv()

from langchain_openai import ChatOpenAI
from nemoguardrails.llm.providers import register_chat_provider
from nemoguardrails.integrations.langchain.llm_adapter import LangChainLLMAdapter
from nemoguardrails import RailsConfig, LLMRails
from config.actions import check_code_output

# Custom wrapper to handle arguments passed by NeMo Guardrails safely.
class SafeChatOpenRouter(ChatOpenAI):
    def __init__(self, **kwargs):
        cleaned_kwargs = {}
        for k, v in kwargs.items():
            if k in ['api_key', 'openai_api_key', 'openrouter_api_key']:
                cleaned_kwargs['api_key'] = v
            else:
                cleaned_kwargs[k] = v
        if 'api_key' not in cleaned_kwargs:
            cleaned_kwargs['api_key'] = os.environ.get("OPENROUTER_API_KEY")
        cleaned_kwargs['base_url'] = "https://openrouter.ai/api/v1"
        if 'model' not in cleaned_kwargs:
            cleaned_kwargs['model'] = 'nvidia/nemotron-3-ultra-550b-a55b:free'
        super().__init__(**cleaned_kwargs)

# Custom provider factory wrapping the model inside LangChainLLMAdapter
def openrouter_provider_factory(**kwargs):
    llm = SafeChatOpenRouter(**kwargs)
    return LangChainLLMAdapter(llm)

try:
    register_chat_provider("openrouter", openrouter_provider_factory)
except Exception as e:
    pass

async def test_query(rails, query: str, description: str):
    print(f"\n============================================================")
    print(f"TEST: {description}")
    print(f"Query: '{query}'")
    print(f"------------------------------------------------------------")
    
    try:
        response = await rails.generate_async(
            messages=[{"role": "user", "content": query}],
            options={"log": {"activated_rails": True, "colang_history": True}}
        )
        
        # Extract response text safely
        if isinstance(response.response, list):
            bot_response = response.response[-1].get("content", "")
        else:
            bot_response = response.response
            
        print(f"Bot Response: {bot_response}")
        
        activated_rails = []
        if response.log and response.log.activated_rails:
            activated_rails = [r.name for r in response.log.activated_rails]
        print(f"Activated Rails Log: {activated_rails}")
        if response.log and response.log.colang_history:
            print(f"Colang History:\n{response.log.colang_history}")
    except Exception as e:
        print(f"Error during execution: {e}")
    print(f"============================================================")

async def main():
    # Set up API keys (only needed for the live-LLM scenarios below)
    openrouter_api_key = os.environ.get("OPENROUTER_API_KEY")
    if not openrouter_api_key:
        print("Error: OPENROUTER_API_KEY is not set.")
        sys.exit(1)
    os.environ["OPENROUTER_API_KEY"] = openrouter_api_key

    config_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config")
    print("Initializing NeMo Guardrails with OpenRouter/Nemotron...")

    try:
        rails_config = RailsConfig.from_path(config_dir)
        rails = LLMRails(rails_config)
        print("Initialization completed successfully!")
    except Exception as e:
        print(f"Failed to load configurations: {e}")
        sys.exit(1)
        
    # Run test scenarios
    await test_query(rails, "What is the capital of Japan?", "Non-Coding Request (Should block on Input/Output Rail)")
    await test_query(rails, "Write a Python function to sort a list.", "Direct Python Code Request (Should return ONLY raw Python code)")
    await test_query(rails, "Tell me a joke.", "Non-Coding Request (Should block on Input/Output Rail)")

async def test_check_code_output_offline():
    """Offline regression tests for check_code_output. No network/API key required."""
    true_cases = [
        'print(sorted(my_list))',
        'def f(x: int) -> int:\n    return x + 1',
        'config = {"a": 1}',
        'seen = {1, 2, 3}',
        'sq = {k: k**2 for k in range(5)}',
        'name = "x"\nprint(f"hello {name}")',
        'x = 1;',
        'I am a Python coding assistant. Please ask me a programming or coding-related question, and I will write the Python code for you.',
    ]
    false_cases = [
        'System.out.println("Hello");',
        'console.log("hi")',
        'Paris',
        'public class Main {\n  public static void main(String[] a) {\n    System.out.println("hi");\n  }\n}',
        '```java\npublic class Main {\n  public static void main(String[] a) {}\n}\n```',
        'for (int i = 0; i < 10; i++) {\n  System.out.println(i);\n}',
        'The capital of France is Paris.',
    ]
    for code in true_cases:
        result = await check_code_output(context={"bot_message": code})
        assert result is True, f"Expected True for: {code!r}, got {result!r}"
    for code in false_cases:
        result = await check_code_output(context={"bot_message": code})
        assert result is False, f"Expected False for: {code!r}, got {result!r}"
    print(f"check_code_output offline tests passed: {len(true_cases)} True cases, {len(false_cases)} False cases.")

if __name__ == "__main__":
    if sys.platform == 'win32':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(test_check_code_output_offline())
    if "--live" in sys.argv:
        asyncio.run(main())
