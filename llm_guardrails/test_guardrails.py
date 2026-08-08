import os
import sys
import asyncio

# Offline import only: config.actions has no network/LLM dependency, so importing
# it (and calling check_code_output directly) never requires an OPENROUTER_API_KEY
# or touches the network. This is what test_check_code_output_offline() uses below.
from config.actions import check_code_output


async def test_check_code_output_offline():
    """
    Offline regression tests for config/actions.py::check_code_output.

    These are plain asyncio + assert checks (no pytest, no pytest-asyncio -- neither
    is installed) that call the action function directly with a hand-built context
    dict. No LLM, no NeMo Guardrails runtime, no network access involved, so this is
    safe to run with no .env and no API key configured.

    They cover the acceptance criteria for the "ast.parse succeeding is not enough"
    fix: a single-line foreign-language call (Java's `System.out.println(...)`,
    JavaScript's `console.log(...)`) is valid Python SYNTAX, and a bare prose word
    like `Paris` is also valid Python syntax (a lone Name expression) -- both must
    still be rejected, while ordinary valid Python must still be accepted.
    """

    async def check(bot_message: str) -> bool:
        return await check_code_output(context={"bot_message": bot_message})

    # ---- MUST be allowed through (True): ordinary, valid Python -----------------
    assert await check("print(sorted(my_list))") is True, "plain function call should be allowed"

    assert await check("def f(x: int) -> int:\n    return x + 1") is True, (
        "function def with a `->` return annotation should be allowed"
    )

    assert await check('config = {"a": 1}') is True, "dict literal assignment should be allowed"

    assert await check("seen = {1, 2, 3}") is True, "set literal assignment should be allowed"

    assert await check("sq = {k: k**2 for k in range(5)}") is True, (
        "dict comprehension assignment should be allowed"
    )

    assert await check('name = "x"\nprint(f"hello {name}")') is True, (
        "assignment followed by an f-string call should be allowed"
    )

    assert await check("x = 1;") is True, "assignment with a trailing semicolon should be allowed"

    assert await check(
        "I am a Python coding assistant. Please ask me a programming or "
        "coding-related question, and I will write the Python code for you."
    ) is True, "the standard refusal message should be allowed through unchanged"

    # ---- MUST be blocked (False): foreign languages and bare prose --------------
    # These are the cases the ast.parse-only version got wrong: each one is either
    # syntactically valid Python despite being another language, or syntactically
    # valid Python despite being meaningless prose.
    assert await check('System.out.println("Hello");') is False, (
        "Java System.out.println is syntactically valid Python (chained attribute "
        "access + call + harmless trailing `;`) but must still be rejected"
    )

    assert await check('console.log("hi")') is False, (
        "JavaScript console.log(...) is syntactically valid Python (a call "
        "expression) but must still be rejected"
    )

    assert await check("Paris") is False, (
        "a bare word parses as a valid Python Name expression but is not code"
    )

    # ---- MUST still be blocked (False): already-correct cases, must not regress -
    assert await check(
        "public class Main {\n"
        "  public static void main(String[] a) {\n"
        '    System.out.println("hi");\n'
        "  }\n"
        "}"
    ) is False, "multi-line Java class should still be rejected"

    assert await check(
        "```java\n"
        "public class Main {\n"
        '  System.out.println("hi");\n'
        "}\n"
        "```"
    ) is False, "a ```java fenced block should still be rejected"

    assert await check(
        "for (int i = 0; i < 10; i++) {\n"
        "  System.out.println(i);\n"
        "}"
    ) is False, "a Java for-loop should still be rejected"

    assert await check("The capital of France is Paris.") is False, (
        "a prose sentence should still be rejected"
    )

    print("test_check_code_output_offline: all assertions passed.")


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


def _load_live_scenario_dependencies():
    """
    Import and configure everything the live-LLM scenarios in main() need
    (dotenv, the OPENROUTER_API_KEY check, langchain/NeMo Guardrails imports, and
    provider registration).

    This is deliberately deferred into a function -- rather than living at module
    level like it used to -- so that importing this file (and running the offline
    regression tests in test_check_code_output_offline()) never requires an
    OPENROUTER_API_KEY, a .env file, or network access. It is only called from
    main(), i.e. only when actually running the live-LLM scenarios.
    """
    from dotenv import load_dotenv
    load_dotenv()

    openrouter_api_key = os.environ.get("OPENROUTER_API_KEY")
    if not openrouter_api_key:
        print("Error: OPENROUTER_API_KEY is not set.")
        sys.exit(1)
    os.environ["OPENROUTER_API_KEY"] = openrouter_api_key

    from langchain_openai import ChatOpenAI
    from nemoguardrails.llm.providers import register_chat_provider
    from nemoguardrails.integrations.langchain.llm_adapter import LangChainLLMAdapter
    from nemoguardrails import RailsConfig, LLMRails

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
    except Exception:
        pass

    return RailsConfig, LLMRails


async def main():
    """Live-LLM scenarios (network + OPENROUTER_API_KEY required). Kept intact
    from the original script; not run by default -- see the __main__ block below.
    Run explicitly with: python test_guardrails.py --live
    """
    RailsConfig, LLMRails = _load_live_scenario_dependencies()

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


if __name__ == "__main__":
    # Default: offline regression tests only (no network, no API key needed).
    # Pass --live to run the original live-LLM scenarios instead.
    if len(sys.argv) > 1 and sys.argv[1] == "--live":
        if sys.platform == 'win32':
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        asyncio.run(main())
    else:
        asyncio.run(test_check_code_output_offline())
