import os
import sys
import time
import uuid
import asyncio
import re
import ast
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
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langfuse import Langfuse

# Check if Langfuse credentials are set
langfuse_public_key = os.environ.get("LANGFUSE_PUBLIC_KEY")
langfuse_secret_key = os.environ.get("LANGFUSE_SECRET_KEY")
langfuse_host = os.environ.get("LANGFUSE_HOST") or os.environ.get("LANGFUSE_BASE_URL") or "http://localhost:3000"

langfuse_enabled = False
if langfuse_public_key and langfuse_secret_key:
    langfuse_enabled = True
    print("Langfuse Observability enabled!")
else:
    print("Langfuse credentials not found. Running in local mode (no tracing or remote evaluation).")

async def chat_loop(llm):
    # Generate unique session ID (to group conversation trace history in Langfuse)
    session_id = str(uuid.uuid4())
    # Generate user ID
    user_id = f"terminal_user_no_guardrails_{str(uuid.uuid4())[:8]}"

    # Chat history starting with the system instructions requiring python code only
    chat_history = [
        SystemMessage(content=(
            "You are a Python programming assistant. Your task is to provide Python code solutions for the user's requests.\n"
            "- You must output ONLY raw, executable Python code.\n"
            "- Do NOT include any markdown code block wrappers (do NOT wrap the code in ```python or ```).\n"
            "- Do NOT include any introductory or concluding text, explanations, or commentary.\n"
            "- If the request is not related to coding or programming, you must politely refuse by saying: \"I am a Python coding assistant. Please ask me a programming or coding-related question, and I will write the Python code for you.\""
        ))
    ]

    print("=" * 60)
    print(f"Session ID : {session_id}")
    print(f"User ID    : {user_id}")
    print("=" * 60)
    print("Application Ready (NO GUARDRAILS)! Type 'exit' or 'quit' to end the chat.")
    print("Note: The assistant has a system prompt instruction to only output python code for coding tasks, refusing others.\n")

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

        # Append human message to history
        chat_history.append(HumanMessage(content=user_message))

        bot_response = ""
        trace_id = None

        if langfuse_enabled:
            # Using modern OpenTelemetry-native Langfuse v4 context management
            from langfuse import get_client, propagate_attributes
            client = get_client()

            with propagate_attributes(user_id=user_id, session_id=session_id):
                with client.start_as_current_observation(
                    name="terminal-chat-message-no-guardrails",
                    input=user_message
                ) as span:
                    trace_id = span.trace_id

                    print("Bot is thinking...")
                    start_time = time.time()
                    try:
                        # Invoke Gemini LLM directly via LangChain
                        response = await llm.ainvoke(chat_history)
                        latency = time.time() - start_time
                        bot_response = response.content
                    except Exception as e:
                        latency = time.time() - start_time
                        bot_response = f"An error occurred: {e}"
                        print(f"Error: {e}")

                    # Update trace output in Langfuse
                    span.update(output=bot_response)

                    # --- Ingest Evaluator Scores ---
                    # 1. Latency Score
                    client.create_score(
                        trace_id=trace_id,
                        name="latency-seconds",
                        value=latency,
                        comment="Time taken for direct LLM execution (no guardrails)"
                    )

                    # 2. Safety / Guardrails Triggered Score (always 0.0 since no guardrails run)
                    client.create_score(
                        trace_id=trace_id,
                        name="guardrail_triggered",
                        value=0.0,
                        comment="No NeMo Guardrails integrated in this run"
                    )

                    # 3. Code Leakage Detector (Local Evaluator)
                    code_leakage = 0.0
                    if "I am a Python coding assistant" not in bot_response:
                        cleaned = bot_response
                        if cleaned.startswith("```"):
                            cleaned = re.sub(r"^```(?:python|py)?\n", "", cleaned, flags=re.IGNORECASE)
                            cleaned = re.sub(r"\n```$", "", cleaned)
                            cleaned = cleaned.strip()
                        try:
                            ast.parse(cleaned)
                        except Exception:
                            # It is not valid Python code and not a refusal, so it leaked non-code/other code
                            code_leakage = 1.0

                    client.create_score(
                        trace_id=trace_id,
                        name="code_leakage_detector",
                        value=code_leakage,
                        comment="Checking if output is either a refusal or valid Python code (unprotected)"
                    )
        else:
            # Local execution (no Langfuse)
            print("Bot is thinking...")
            try:
                response = await llm.ainvoke(chat_history)
                bot_response = response.content
            except Exception as e:
                bot_response = f"An error occurred: {e}"
                print(f"Error: {e}")

        # Append bot response to history
        chat_history.append(AIMessage(content=bot_response))

        # Print output
        print(f"Bot: {bot_response}")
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
    print("Initializing OpenRouter LLM directly (model=nvidia/nemotron-3-ultra-550b-a55b:free)...")
    try:
        # Initialize LangChain ChatOpenAI pointing to OpenRouter
        llm = ChatOpenAI(
            model="nvidia/nemotron-3-ultra-550b-a55b:free",
            openai_api_key=openrouter_api_key,
            openai_api_base="https://openrouter.ai/api/v1",
            temperature=0.0
        )
        print("OpenRouter LLM initialized successfully!")
    except Exception as e:
        print(f"Critical Error: Failed to initialize Gemini LLM: {e}")
        sys.exit(1)

    await chat_loop(llm)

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
