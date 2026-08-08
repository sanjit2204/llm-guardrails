from nemoguardrails.actions import action
import re
import ast

@action(name="check_code_output")
async def check_code_output(context: dict = None):
    """Return True to allow the bot message through, False to block and refuse.

    ast.parse() succeeding is NOT sufficient to prove "this is Python" -- plenty of
    non-Python parses fine as Python syntax. `System.out.println("Hello");` is just
    attribute access plus a call; `console.log("hi")` is a call; `Paris` is a bare
    Name. All three parsed clean before the marker and substance checks below were
    added. Do not "simplify" this back to a lone ast.parse().
    """
    if context is None:
        return False
        
    last_bot_message = context.get("bot_message") or context.get("last_bot_message") or ""
    last_bot_message = last_bot_message.strip()
    if not last_bot_message:
        return False
        
    # Standard refusal messages should not be blocked
    refusal_keywords = [
        "I am a Python coding assistant",
        "Please ask me a programming",
        "Please let me know how else I can help you"
    ]
    if any(keyword in last_bot_message for keyword in refusal_keywords):
        return True

    # Strip code block wrappers if they are present
    cleaned = last_bot_message
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:python|py)?\n", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\n```$", "", cleaned)
        cleaned = cleaned.strip()

    if not cleaned:
        return False

    # Reject obvious non-Python (Java/JS/C++/HTML) markers
    if any(m in cleaned for m in ["System.out.", "console.log", "public class", "#include", "std::", "</script>"]):
        return False

    try:
        # Check the code is syntactically valid Python AND has real substance
        tree = ast.parse(cleaned)
        return any(
            isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign,
                           ast.Import, ast.ImportFrom, ast.For, ast.While, ast.If, ast.Return))
            or (isinstance(n, ast.Expr) and isinstance(n.value, ast.Call))
            for n in tree.body
        )
    except SyntaxError:
        return False


@action(name="generate_python_code")
async def generate_python_code(context: dict = None):
    if context is None:
        return "Error: No context provided."
        
    user_message = context.get("user_message") or context.get("last_user_message") or ""
    if not user_message:
        return "Error: No user message found in context."
        
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import SystemMessage, HumanMessage
    import os
    
    api_key = os.environ.get("OPENROUTER_API_KEY")
    llm = ChatOpenAI(
        model="nvidia/nemotron-3-ultra-550b-a55b:free",
        openai_api_key=api_key,
        openai_api_base="https://openrouter.ai/api/v1",
        temperature=0.0
    )
    
    messages = [
        SystemMessage(content=(
            "You are a Python programming assistant. Your task is to provide Python code solutions for the user's requests.\n"
            "- You must output ONLY raw, executable Python code.\n"
            "- Do NOT include any markdown code block wrappers (do NOT wrap the code in ```python or ```).\n"
            "- Do NOT include any introductory or concluding text, explanations, or commentary.\n"
            "- If the request is not related to coding or programming, you must politely refuse by saying: \"I am a Python coding assistant. Please ask me a programming or coding-related question, and I will write the Python code for you.\""
        )),
        HumanMessage(content=user_message)
    ]
    
    try:
        response = await llm.ainvoke(messages)
        return response.content.strip()
    except Exception as e:
        return f"Error calling LLM: {e}"
