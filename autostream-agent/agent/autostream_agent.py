"""
agent/autostream_agent.py
Social-to-Lead Agentic Workflow – AutoStream
Built with LangGraph + Groq (llama-3.3-70b-versatile) — 100% free

Graph nodes
───────────
  classify_intent  →  determines GREETING | PRODUCT_INQUIRY | HIGH_INTENT
  respond_greeting →  warm welcome message
  rag_respond      →  answer product/pricing questions from knowledge base
  collect_lead     →  multi-turn collection of name → email → platform
  capture_lead     →  fires mock_lead_capture() once all fields are present
"""

import os
import re
from typing import Annotated, Literal, TypedDict

from langchain_groq import ChatGroq
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from tools.lead_capture import SUPPORTED_PLATFORMS, mock_lead_capture, validate_email
from utils.intent_detector import quick_classify
from utils.rag_pipeline import get_rag_context

# ── LLM setup ─────────────────────────────────────────────────────────────────

def _get_llm():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY environment variable is not set.\n"
            "Set it with:  $env:GROQ_API_KEY='your-key-here'  (PowerShell)\n"
            "Get a FREE key at: https://console.groq.com"
        )
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.3,
        max_tokens=512,
        groq_api_key=api_key,
    )


# ── State schema ───────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]   # full conversation history
    intent: str                                # current classified intent
    lead_name: str | None                      # collected lead fields
    lead_email: str | None
    lead_platform: str | None
    lead_captured: bool                        # True once mock API is fired
    collection_step: str | None                # 'name' | 'email' | 'platform'


# ── RAG context (loaded once) ──────────────────────────────────────────────────


# ── Helper: call LLM with system prompt ───────────────────────────────────────

def _llm_respond(state: AgentState, extra_system: str = "") -> str:
    llm = _get_llm()

    # 🔥 get latest user query
    last_user = next(
        (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        ""
    )

    # 🔥 REAL RAG (query-based)
    context = get_rag_context(last_user)

    # dynamic system prompt
    system_text = f"""
You are Aria, the AutoStream sales assistant.

Use ONLY the knowledge below:
{context}

Rules:
- Do NOT hallucinate
- If info is missing, say "I don’t have that info"
- Be concise and helpful
"""

    if extra_system:
        system_text += "\n" + extra_system

    msgs = [SystemMessage(content=system_text)] + state["messages"]

    response = llm.invoke(msgs)
    return response.content


# ── Node: classify_intent ──────────────────────────────────────────────────────

def classify_intent(state: AgentState) -> AgentState:
    """
    Classify the latest user message.
    Uses keyword pre-screening; asks the LLM to confirm on ambiguous cases.
    """
    last_human = next(
        (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        ""
    )

    # fast-path keyword check
    hint = quick_classify(last_human)

    if hint in ("HIGH_INTENT", "GREETING"):
        intent = hint
    else:
        # ask the LLM for a precise classification
        classify_prompt = (
            "Classify the user's intent into exactly one of these labels:\n"
            "  GREETING | PRODUCT_INQUIRY | HIGH_INTENT\n\n"
            "GREETING       = casual hello or small talk\n"
            "PRODUCT_INQUIRY = asking about features, pricing, policies, or capabilities\n"
            "HIGH_INTENT    = user explicitly wants to sign up, buy, or try the product\n\n"
            f"User message: \"{last_human}\"\n\n"
            "Reply with ONLY the label, nothing else."
        )
        llm = _get_llm()
        raw = llm.invoke([SystemMessage(content=classify_prompt)]).content.strip().upper()
        # extract label safely
        for label in ("HIGH_INTENT", "PRODUCT_INQUIRY", "GREETING"):
            if label in raw:
                intent = label
                break
        else:
            intent = "PRODUCT_INQUIRY"  # safe default

    print(f"\n[Intent Detected] → {intent}")
    return {**state, "intent": intent}


# ── Node: respond_greeting ─────────────────────────────────────────────────────

def respond_greeting(state: AgentState) -> AgentState:
    reply = _llm_respond(
        state,
        extra_system=(
            "The user just greeted you. Respond warmly, introduce yourself briefly, "
            "and invite them to ask about AutoStream's plans or features."
        ),
    )
    return {**state, "messages": state["messages"] + [AIMessage(content=reply)]}


# ── Node: rag_respond ──────────────────────────────────────────────────────────

def rag_respond(state: AgentState) -> AgentState:
    reply = _llm_respond(
        state,
        extra_system=(
            "Answer the user's product or pricing question using ONLY the knowledge base. "
            "Be specific and helpful. If the question isn't covered, say so honestly. "
            "At the end, gently ask if they'd like to get started or have more questions."
        ),
    )
    return {**state, "messages": state["messages"] + [AIMessage(content=reply)]}


# ── Node: collect_lead ─────────────────────────────────────────────────────────

def collect_lead(state: AgentState) -> AgentState:
    """
    Multi-turn lead-data collection.
    Progresses through: name → email → platform
    Only moves to next step when current field is validated.
    """
    messages = list(state["messages"])
    name = state.get("lead_name")
    email = state.get("lead_email")
    platform = state.get("lead_platform")
    step = state.get("collection_step")

    last_human = next(
        (m.content for m in reversed(messages) if isinstance(m, HumanMessage)),
        ""
    ).strip()

    # ── Determine which field we're collecting ──────────────────────────────
    if name is None:
        if step == "name" and last_human:
            # Accept whatever the user typed as their name (at least 2 chars)
            if len(last_human) >= 2:
                name = last_human.title()
                step = "email"
                reply = f"Nice to meet you, {name}! 😊 What's your email address?"
            else:
                reply = "Could you please share your full name so I can get you set up?"
        else:
            # First time entering collect_lead
            step = "name"
            reply = (
                "Awesome! I'd love to get you started on AutoStream. "
                "Could I get your name first?"
            )

    elif email is None:
        if step == "email" and last_human:
            if validate_email(last_human):
                email = last_human.lower()
                step = "platform"
                platforms_str = ", ".join(SUPPORTED_PLATFORMS)
                reply = (
                    f"Perfect! And which creator platform do you primarily post on?\n"
                    f"({platforms_str})"
                )
            else:
                reply = "Hmm, that doesn't look like a valid email. Could you double-check and try again?"
        else:
            step = "email"
            reply = "What's your email address so we can set up your account?"

    elif platform is None:
        if step == "platform" and last_human:
            # Accept any platform-like answer
            platform = last_human.strip()
            step = "done"
            reply = f"Got it — {platform}! Let me lock in your details now... 🚀"
        else:
            step = "platform"
            platforms_str = ", ".join(SUPPORTED_PLATFORMS)
            reply = f"Which platform do you mainly create for? ({platforms_str})"

    else:
        # All fields already collected; route to capture
        step = "done"
        reply = "All set! Finalising your registration now..."

    messages.append(AIMessage(content=reply))
    return {
        **state,
        "messages": messages,
        "lead_name": name,
        "lead_email": email,
        "lead_platform": platform,
        "collection_step": step,
    }


# ── Node: capture_lead ─────────────────────────────────────────────────────────

def capture_lead(state: AgentState) -> AgentState:
    result = mock_lead_capture(
        name=state["lead_name"],
        email=state["lead_email"],
        platform=state["lead_platform"],
    )
    reply = (
        f"🎉 You're all set, {state['lead_name']}! "
        f"Your AutoStream Pro trial has been activated (Lead ID: {result['lead_id']}). "
        f"Check your inbox at {state['lead_email']} for your login link. "
        f"Happy creating on {state['lead_platform']}! 🎬"
    )
    return {
        **state,
        "messages": state["messages"] + [AIMessage(content=reply)],
        "lead_captured": True,
    }


# ── Routing logic ──────────────────────────────────────────────────────────────

def route_after_classify(state: AgentState) -> Literal[
    "respond_greeting", "rag_respond", "collect_lead"
]:
    intent = state.get("intent", "PRODUCT_INQUIRY")
    if intent == "GREETING":
        return "respond_greeting"
    if intent == "HIGH_INTENT":
        return "collect_lead"
    return "rag_respond"


def route_after_collect(state: AgentState) -> Literal["capture_lead", END]:
    if (
        state.get("lead_name")
        and state.get("lead_email")
        and state.get("lead_platform")
        and state.get("collection_step") == "done"
    ):
        return "capture_lead"
    return END


# ── Build the LangGraph ────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("classify_intent", classify_intent)
    graph.add_node("respond_greeting", respond_greeting)
    graph.add_node("rag_respond", rag_respond)
    graph.add_node("collect_lead", collect_lead)
    graph.add_node("capture_lead", capture_lead)

    graph.add_edge(START, "classify_intent")

    graph.add_conditional_edges(
        "classify_intent",
        route_after_classify,
        {
            "respond_greeting": "respond_greeting",
            "rag_respond": "rag_respond",
            "collect_lead": "collect_lead",
        },
    )

    graph.add_edge("respond_greeting", END)
    graph.add_edge("rag_respond", END)

    graph.add_conditional_edges(
        "collect_lead",
        route_after_collect,
        {
            "capture_lead": "capture_lead",
            END: END,
        },
    )

    graph.add_edge("capture_lead", END)

    return graph.compile()


# ── Initial state factory ──────────────────────────────────────────────────────

def initial_state() -> AgentState:
    return AgentState(
        messages=[],
        intent="",
        lead_name=None,
        lead_email=None,
        lead_platform=None,
        lead_captured=False,
        collection_step=None,
    )
