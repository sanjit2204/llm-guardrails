from nemoguardrails.actions import action
import re
import ast

# Substrings that only show up in non-Python source (Java/JS/C/C++/HTML <script>
# tags), used by `_contains_foreign_language_marker` below.
#
# NOTE: this list deliberately does NOT include generic punctuation such as `->`,
# `{`, `}`, or `;`. Those are all legal in ordinary Python (`->` is a return-type
# annotation, `{}` shows up in dict/set literals, set/dict comprehensions, and
# f-strings, and a trailing `;` is a harmless no-op statement separator). Adding
# them here would reject valid Python like `def f(x: int) -> int: ...` or
# `config = {"a": 1}`. Verified against the acceptance snippets in
# test_guardrails.py -- do not add punctuation-only markers without re-checking
# those.
FOREIGN_LANGUAGE_MARKERS = (
    "System.out.",
    "console.log",
    "public class",
    "#include",
    "std::",
    "</script>",
)

# Statement types that only appear in an actual Python program body (as opposed to
# a single stray literal/identifier). Used by `_has_python_program_structure`.
_SUBSTANTIVE_STATEMENT_TYPES = (
    ast.FunctionDef,
    ast.ClassDef,
    ast.Assign,
    ast.AnnAssign,
    ast.Import,
    ast.ImportFrom,
    ast.For,
    ast.While,
    ast.If,
    ast.Return,
)


def _contains_foreign_language_marker(text: str) -> bool:
    """True if `text` contains a substring that is characteristic of some other
    programming language (Java/JavaScript/C/C++/HTML) and never appears in real
    Python.

    This exists because some non-Python one-liners are ALSO syntactically valid
    Python, so `ast.parse` succeeding is not enough to tell them apart. For example
    `System.out.println("Hello");` parses fine as Python -- it's just chained
    attribute access (`System.out.println`) called with a string argument, plus a
    harmless trailing `;` -- even though it is Java, not Python.
    """
    return any(marker in text for marker in FOREIGN_LANGUAGE_MARKERS)


def _is_call_expression_statement(node: ast.stmt) -> bool:
    """True if `node` is a bare expression statement whose value is a call, e.g.
    `print(x)` or `some_function()`. Such a statement isn't captured by
    `_SUBSTANTIVE_STATEMENT_TYPES` (it's an `ast.Expr`, not one of those node
    types), but a top-level function/method call is clearly real code."""
    return isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)


def _has_python_program_structure(tree: ast.Module) -> bool:
    """True if the parsed module body contains at least one statement that only
    shows up in an actual Python program, rather than being valid-but-meaningless
    Python syntax.

    This exists because `ast.parse("Paris")` succeeds -- a bare word is a legal
    Python expression statement (just a `Name` node) -- even though "Paris" is not
    code at all, it's a scrap of English prose. Requiring at least one "does
    something" statement (a def/class, an assignment, an import, control flow, an
    explicit `return`, or a call like `print(...)`) filters that out while still
    accepting ordinary snippets.
    """
    return any(
        isinstance(node, _SUBSTANTIVE_STATEMENT_TYPES) or _is_call_expression_statement(node)
        for node in tree.body
    )


@action(name="check_code_output")
async def check_code_output(context: dict = None):
    """
    Output guardrail for the "Python-only coding assistant" persona.

    Return value contract (checked by the calling flow):
      True  -> the bot message is allowed through to the user unchanged.
      False -> the bot message is blocked and replaced with a refusal.

    Why `ast.parse` succeeding is NOT sufficient to decide "this is Python", on its
    own: Python's grammar is small and permissive enough that plenty of snippets
    written for OTHER languages parse as valid Python even though they are not
    Python at all. Concretely:
      - `System.out.println("Hello");` parses fine: it's just chained attribute
        access (`System.out.println`) called with a string argument, followed by a
        harmless trailing `;` -- but it's Java.
      - `console.log("hi")` parses fine as a function call -- but it's JavaScript.
      - `Paris` parses fine as a single `Name` expression statement -- but it's not
        code at all, just an English word.
    A guardrail that only checks `ast.parse(...)` succeeding would let all three of
    these through. This action adds two more checks, run in order, to catch that:
      1. `_contains_foreign_language_marker`: reject text containing a substring
         that is characteristic of another language (e.g. "System.out.",
         "console.log", "public class", "#include", "std::", "</script>") before
         even attempting to parse it as Python.
      2. `_has_python_program_structure`: after a successful `ast.parse`, require
         the parsed module to contain at least one statement that "does something"
         (def/class/assignment/import/control flow/return/call), rejecting bare
         literals or identifiers that merely happen to be syntactically valid.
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

    # Strip code block wrappers if they are present.
    #
    # This regex is intentionally narrow: it only strips a leading fence that is
    # bare or explicitly tagged ```python / ```py. A fence tagged with another
    # language, e.g. ```java, is left untouched so that the backticks remain part
    # of the text handed to ast.parse() below and it correctly fails to parse.
    # Do not broaden this to strip arbitrary ```<lang> fences.
    cleaned = last_bot_message
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:python|py)?\n", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\n```$", "", cleaned)
        cleaned = cleaned.strip()

    if not cleaned:
        return False

    # Step 1: reject known foreign-language snippets outright. Some of them (see
    # the docstring above) are ALSO syntactically valid Python, so this must run
    # before/independently of the ast.parse check rather than relying on it.
    if _contains_foreign_language_marker(cleaned):
        return False

    try:
        tree = ast.parse(cleaned)
    except SyntaxError:
        # Not valid Python syntax at all (e.g. multi-line Java, prose sentences).
        return False

    # Step 2: syntactic validity alone isn't proof of being a real code snippet --
    # reject bare literals/identifiers (e.g. "Paris") that parse but don't do
    # anything.
    return _has_python_program_structure(tree)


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
