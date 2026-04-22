"""
telegram_bot.py
AutoStream – Aria AI Sales Agent on Telegram
Uses python-telegram-bot + LangGraph + Groq (free)

Each Telegram user gets their own isolated AgentState,
so multiple users can chat simultaneously without interference.

Setup:
  1. Message @BotFather on Telegram → /newbot → copy the token
  2. Set env vars:
       $env:TELEGRAM_BOT_TOKEN="your-token"
       $env:GROQ_API_KEY="your-groq-key"
  3. Run:  python telegram_bot.py
"""

import asyncio
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from langchain_core.messages import HumanMessage
from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from agent.autostream_agent import build_graph, initial_state

# ── logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# ── compile graph once (shared across all users) ──────────────────────────────
graph = build_graph()

# ── per-user state store  { telegram_user_id: AgentState } ───────────────────
user_sessions: dict = {}


# ── /start command ────────────────────────────────────────────────────────────
async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    user_sessions[user_id] = initial_state()          # fresh session

    welcome = (
        "🎬 *Welcome to AutoStream!*\n\n"
        "Hi! I'm *Aria*, your AI sales assistant. I can help you with:\n"
        "• Pricing plans & features\n"
        "• Platform compatibility\n"
        "• Getting started with a free trial\n\n"
        "What would you like to know? 👇"
    )
    await update.message.reply_text(welcome, parse_mode="Markdown")


# ── /reset command ────────────────────────────────────────────────────────────
async def cmd_reset(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    user_sessions[user_id] = initial_state()
    await update.message.reply_text(
        "🔄 Conversation reset! Start fresh — what can I help you with?",
        parse_mode="Markdown",
    )


# ── /help command ─────────────────────────────────────────────────────────────
async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    help_text = (
        "🤖 *Aria – AutoStream AI Assistant*\n\n"
        "*Commands:*\n"
        "/start  – Start a new conversation\n"
        "/reset  – Clear conversation history\n"
        "/help   – Show this message\n"
        "/plans  – View pricing plans\n\n"
        "*Try asking:*\n"
        "• _Tell me about the Pro plan_\n"
        "• _How much does Basic cost?_\n"
        "• _Do you offer refunds?_\n"
        "• _I want to sign up for Pro!_"
    )
    await update.message.reply_text(help_text, parse_mode="Markdown")


# ── /plans quick shortcut ──────────────────────────────────────────────────────
async def cmd_plans(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    plans = (
        "📦 *AutoStream Plans*\n\n"
        "🔹 *Basic — $29/month*\n"
        "  • 10 videos/month\n"
        "  • 720p resolution\n"
        "  • Email support\n\n"
        "🔸 *Pro — $79/month*\n"
        "  • Unlimited videos\n"
        "  • 4K resolution\n"
        "  • AI-powered captions\n"
        "  • 24/7 dedicated support\n"
        "  • Analytics dashboard\n\n"
        "✨ *7-day free Pro trial* — no credit card needed!\n\n"
        "Type _I want to sign up_ to get started 🚀"
    )
    await update.message.reply_text(plans, parse_mode="Markdown")


# ── main message handler ───────────────────────────────────────────────────────
async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id   = update.effective_user.id
    user_text = update.message.text.strip()

    # create session if first message (user skipped /start)
    if user_id not in user_sessions:
        user_sessions[user_id] = initial_state()

    state = user_sessions[user_id]

    # skip if lead already captured — politely close
    if state.get("lead_captured"):
        await update.message.reply_text(
            "🎉 You're all set! Your AutoStream Pro trial is already activated.\n"
            "Check your inbox for the login link.\n\n"
            "Type /reset to start a new conversation.",
            parse_mode="Markdown",
        )
        return

    # show "typing…" indicator while processing
    await context.bot.send_chat_action(
        chat_id=update.effective_chat.id,
        action=ChatAction.TYPING,
    )

    # append user message and run graph
    state["messages"] = state["messages"] + [HumanMessage(content=user_text)]

    try:
        state = graph.invoke(state)
        user_sessions[user_id] = state          # persist updated state
    except Exception as exc:
        logger.error("Graph error for user %s: %s", user_id, exc)
        await update.message.reply_text(
            "⚠️ Something went wrong on my end. Please try again in a moment.",
        )
        return

    # extract latest AI reply
    ai_msgs = [m for m in state["messages"] if hasattr(m, "type") and m.type == "ai"]
    if not ai_msgs:
        return

    reply = ai_msgs[-1].content

    # send reply (Telegram Markdown)
    await update.message.reply_text(reply, parse_mode="Markdown")

    # if lead was just captured, log it and send confirmation
    if state.get("lead_captured"):
        logger.info(
            "✅ Lead captured — Name: %s | Email: %s | Platform: %s",
            state.get("lead_name"),
            state.get("lead_email"),
            state.get("lead_platform"),
        )


# ── entry point ───────────────────────────────────────────────────────────────
def main() -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise EnvironmentError(
            "TELEGRAM_BOT_TOKEN is not set.\n"
            "1. Message @BotFather on Telegram\n"
            "2. Send /newbot and follow the steps\n"
            "3. Copy the token and run:\n"
            "   $env:TELEGRAM_BOT_TOKEN='your-token-here'"
        )

    groq_key = os.getenv("GROQ_API_KEY")
    if not groq_key:
        raise EnvironmentError(
            "GROQ_API_KEY is not set.\n"
            "Get a free key at https://console.groq.com\n"
            "Then run: $env:GROQ_API_KEY='your-key-here'"
        )

    print("\n" + "=" * 52)
    print("  🎬  AutoStream Telegram Bot  |  Aria AI Agent")
    print("  Powered by LangGraph + Groq (llama-3.3-70b)")
    print("=" * 52)
    print("  Bot is running... Press Ctrl+C to stop.")
    print("  Open Telegram and message your bot to start!\n")

    app = Application.builder().token(token).build()

    # register handlers
    app.add_handler(CommandHandler("start",  cmd_start))
    app.add_handler(CommandHandler("reset",  cmd_reset))
    app.add_handler(CommandHandler("help",   cmd_help))
    app.add_handler(CommandHandler("plans",  cmd_plans))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    # start polling
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
