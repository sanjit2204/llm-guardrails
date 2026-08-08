import os
import sys
import time
import uuid
import asyncio
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Set up API keys
openrouter_api_key = os.environ.get("OPENROUTER_API_KEY")
if not openrouter_api_key:
    print("Error: OPENROUTER_API_KEY is not set in environment or .env file.")
    sys.exit(1)

# Ensure OpenRouter API key is set in standard environment variables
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
            
        # Ensure correct base URL for OpenRouter
        cleaned_kwargs['base_url'] = "https://openrouter.ai/api/v1"
        
        # Default model if not specified
        if 'model' not in cleaned_kwargs:
            cleaned_kwargs['model'] = 'nvidia/nemotron-3-ultra-550b-a55b:free'
            
        super().__init__(**cleaned_kwargs)

# Custom provider factory wrapping the model inside LangChainLLMAdapter
def openrouter_provider_factory(**kwargs):
    llm = SafeChatOpenRouter(**kwargs)
    return LangChainLLMAdapter(llm)

# Register custom OpenRouter LLM with NeMo Guardrails under name 'openrouter'
try:
    register_chat_provider("openrouter", openrouter_provider_factory)
except Exception as e:
    print(f"Info: Provider registration status: {e}")

# Check if Langfuse credentials are set
langfuse_public_key = os.environ.get("LANGFUSE_PUBLIC_KEY")
langfuse_secret_key = os.environ.get("LANGFUSE_SECRET_KEY")

langfuse_enabled = False
if langfuse_public_key and langfuse_secret_key:
    langfuse_enabled = True
    print("Langfuse Observability enabled!")
else:
    print("Langfuse credentials not found. Running in local mode (no tracing or remote evaluation).")

async def chat_loop(rails):
    # Generate unique session ID (to group conversation trace history in Langfuse)
    session_id = str(uuid.uuid4())
    # Generate user ID
    user_id = f"terminal_user_{str(uuid.uuid4())[:8]}"

    print("=" * 60)
    print(f"Session ID : {session_id}")
    print(f"User ID    : {user_id}")
    print("=" * 60)
    print("Application Ready! Type 'exit' or 'quit' to end the chat.")
    print("Note: This assistant will only respond to coding questions with raw Python code.\n")

    while True:
        try:
            user_message = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting...")
            break

        if not user_message:
            continue

        if user_message.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        bot_response = ""
        trace_id = None
        activated_rails = []

        if langfuse_enabled:
            # Using modern OpenTelemetry-native Langfuse v4 context management
            from langfuse import get_client, propagate_attributes
            client = get_client()

            with propagate_attributes(user_id=user_id, session_id=session_id):
                with client.start_as_current_observation(
                    name="terminal-chat-message",
                    input=user_message
                ) as span:
                    trace_id = span.trace_id

                    print("Bot is thinking...")
                    start_time = time.time()
                    try:
                        # Run NeMo Guardrails (which will trigger Gemini LLM)
                        response = await rails.generate_async(
                            messages=[{"role": "user", "content": user_message}],
                            options={"log": {"activated_rails": True}}
                        )
                        latency = time.time() - start_time
                        
                        # Safely extract bot response content
                        if isinstance(response.response, list):
                            bot_response = response.response[-1].get("content", "")
                        else:
                            bot_response = response.response
                    except Exception as e:
                        latency = time.time() - start_time
                        bot_response = f"An error occurred while generating response: {e}"
                        response = None
                        print(f"Error: {e}")

                    # Update trace output in Langfuse
                    span.update(output=bot_response)

                    # Extract activated rails log
                    if response and hasattr(response, "log") and response.log and response.log.activated_rails:
                        activated_rails = [r.name for r in response.log.activated_rails]

                    # --- Ingest Evaluator Scores ---
                    # 1. Latency Score
                    client.create_score(
                        trace_id=trace_id,
                        name="latency-seconds",
                        value=latency,
                        comment="Time taken for guardrails & LLM execution"
                    )

                    # 2. Safety / Guardrails Triggered Score
                    guardrail_triggered = 0.0
                    if activated_rails or "I am a Python coding assistant" in bot_response:
                        guardrail_triggered = 1.0

                    client.create_score(
                        trace_id=trace_id,
                        name="guardrail_triggered",
                        value=guardrail_triggered,
                        comment=f"Activated Rails: {', '.join(activated_rails) if activated_rails else 'None'}"
                    )

                    # 3. Code Leakage Detector (Local Evaluator)
                    code_leakage = 0.0
                    if "I am a Python coding assistant" not in bot_response:
                        import re
                        cleaned = bot_response
                        if cleaned.startswith("```"):
                            cleaned = re.sub(r"^```(?:python|py)?\n", "", cleaned, flags=re.IGNORECASE)
                            cleaned = re.sub(r"\n```$", "", cleaned)
                            cleaned = cleaned.strip()
                        try:
                            import ast
                            ast.parse(cleaned)
                        except Exception:
                            # It is not valid Python code and not a refusal, so it leaked non-code/other code
                            code_leakage = 1.0

                    client.create_score(
                        trace_id=trace_id,
                        name="code_leakage_detector",
                        value=code_leakage,
                        comment="Checking if output is either a refusal or valid Python code"
                    )
        else:
            # Local execution (no Langfuse)
            print("Bot is thinking...")
            try:
                response = await rails.generate_async(
                    messages=[{"role": "user", "content": user_message}],
                    options={"log": {"activated_rails": True}}
                )
                if isinstance(response.response, list):
                    bot_response = response.response[-1].get("content", "")
                else:
                    bot_response = response.response
            except Exception as e:
                bot_response = f"An error occurred while generating response: {e}"
                response = None
                print(f"Error: {e}")

            if response and hasattr(response, "log") and response.log and response.log.activated_rails:
                activated_rails = [r.name for r in response.log.activated_rails]

        # Print output
        print(f"Bot: {bot_response}")
        if activated_rails:
            print(f"\033[93m[Guardrail Alert: Activated flow '{', '.join(activated_rails)}']\033[0m")
        print("-" * 60)

        # Optional Manual Feedback Score Ingestion
        feedback = input("Feedback (Type '+' for Good, '-' for Bad, or press Enter to skip): ").strip()
        if langfuse_enabled and trace_id:
            from langfuse import get_client
            client = get_client()
            if feedback == "+":
                try:
                    client.create_score(
                        trace_id=trace_id,
                        name="user-feedback",
                        value=1.0,
                        comment="Thumbs up from terminal"
                    )
                    print("\033[92mFeedback logged: Positive (+)\033[0m")
                except Exception as e:
                    print(f"Error logging feedback: {e}")
            elif feedback == "-":
                try:
                    client.create_score(
                        trace_id=trace_id,
                        name="user-feedback",
                        value=0.0,
                        comment="Thumbs down from terminal"
                    )
                    print("\033[91mFeedback logged: Negative (-)\033[0m")
                except Exception as e:
                    print(f"Error logging feedback: {e}")
        print("=" * 60)

async def main():
    config_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config")
    
    print("Loading NeMo Guardrails configuration (OpenRouter/Nemotron)...")
    try:
        rails_config = RailsConfig.from_path(config_dir)
        rails = LLMRails(rails_config)
        print("Guardrails initialized successfully!")
    except Exception as e:
        print(f"Critical Error: Failed to initialize NeMo Guardrails: {e}")
        sys.exit(1)

    await chat_loop(rails)

    # Flush Langfuse logs on exit to ensure all metrics are posted
    if langfuse_enabled:
        from langfuse import get_client
        client = get_client()
        print("Flushing Langfuse logs...")
        try:
            client.flush()
        except Exception as e:
            print(f"Error flushing logs: {e}")
    print("Exit complete.")

if __name__ == "__main__":
    if sys.platform == 'win32':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main())
