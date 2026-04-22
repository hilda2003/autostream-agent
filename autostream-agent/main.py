"""
main.py
Entry point for the AutoStream Social-to-Lead Agentic CLI.

Run:
    python main.py

Make sure ANTHROPIC_API_KEY is set in your environment.
"""

import sys
import os

# ── path setup so sub-packages resolve correctly ───────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

from langchain_core.messages import HumanMessage

from agent.autostream_agent import build_graph, initial_state


# ── ANSI colour helpers ────────────────────────────────────────────────────────

CYAN   = "\033[96m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RESET  = "\033[0m"
BOLD   = "\033[1m"


def _print_banner():
    print(f"""
{CYAN}{BOLD}
╔══════════════════════════════════════════════════════╗
║   🎬  AutoStream  –  AI Sales Assistant  (Aria)      ║
║   Powered by LangGraph + Gemini 1.5 Flash            ║
╚══════════════════════════════════════════════════════╝
{RESET}
Type your message and press Enter.  Type {YELLOW}exit{RESET} or {YELLOW}quit{RESET} to leave.
""")


def _print_user(text: str):
    print(f"\n{YELLOW}You:{RESET} {text}")


def _print_aria(text: str):
    print(f"\n{GREEN}{BOLD}Aria:{RESET} {text}\n")


# ── Main conversation loop ─────────────────────────────────────────────────────

def main():
    _print_banner()

    graph = build_graph()
    state = initial_state()

    while True:
        # ── get user input ──────────────────────────────────────────────────
        try:
            user_input = input(f"{CYAN}You: {RESET}").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye! 👋")
            break

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit", "bye", "goodbye"):
            print("\nAria: Thanks for stopping by! Feel free to return anytime. 👋\n")
            break

        _print_user(user_input)

        # ── append human message and run graph ──────────────────────────────
        state["messages"] = state["messages"] + [HumanMessage(content=user_input)]

        try:
            state = graph.invoke(state)
        except Exception as exc:
            print(f"\n[Error] Agent raised an exception: {exc}")
            raise

        # ── print the latest AI reply ───────────────────────────────────────
        ai_messages = [m for m in state["messages"] if hasattr(m, "type") and m.type == "ai"]
        if ai_messages:
            _print_aria(ai_messages[-1].content)

        # ── exit when lead is fully captured ────────────────────────────────
        if state.get("lead_captured"):
            print(f"{CYAN}[Session complete – lead successfully captured]{RESET}\n")
            break


if __name__ == "__main__":
    main()
