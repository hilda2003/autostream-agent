# 🎬 AutoStream – Social-to-Lead Agentic Workflow (Telegram Bot)

> **ServiceHive × Inflx** | Machine Learning Intern Assignment  
> AI-powered Telegram bot that converts conversations into qualified leads.  
> **Stack:** LangGraph + Groq (free) + python-telegram-bot

---

## Quick Start (3 Steps)

### Step 1 — Get your free API keys

**Groq API Key** (for the LLM — completely free):
1. Go to [console.groq.com](https://console.groq.com)
2. Sign up → API Keys → Create API Key
3. Copy the key

**Telegram Bot Token:**
1. Open Telegram → search `@BotFather`
2. Send `/newbot` → give it a name (e.g. `AutoStream`) and username (e.g. `autostream_aria_bot`)
3. Copy the token it gives you

---

### Step 2 — Install & configure

```powershell
# In VS Code terminal (with venv active)
pip install -r requirements.txt

# Set your keys
$env:GROQ_API_KEY="gsk_your_groq_key_here"
$env:TELEGRAM_BOT_TOKEN="123456789:ABCdef_your_token_here"
```

---

### Step 3 — Run the bot

```powershell
python telegram_bot.py
```

Now open Telegram, find your bot, and start chatting! 🎉

---

## Telegram Bot Commands

| Command | Description |
|---|---|
| `/start` | Start a fresh conversation |
| `/plans` | View pricing plans instantly |
| `/reset` | Clear conversation and start over |
| `/help`  | Show all commands |

---

## Expected Conversation Flow

```
You:  /start
Aria: Welcome to AutoStream! I'm Aria...

You:  Tell me about the Pro plan
Aria: The Pro Plan is $79/month and includes:
      • Unlimited videos · 4K · AI captions · 24/7 support...

You:  I want to sign up for Pro for my YouTube channel!
Aria: Awesome! Could I get your name first?

You:  Alex Johnson
Aria: Nice to meet you, Alex! What's your email address?

You:  alex@example.com
Aria: Perfect! Which platform do you mainly post on?

You:  YouTube
Aria: 🎉 You're all set, Alex! Your Pro trial is now active...

[Console logs: 🎯 LEAD CAPTURED — Alex Johnson | alex@example.com | YouTube]
```

---

## Architecture

### Why LangGraph?
LangGraph models the workflow as a **directed graph** where each node has a single responsibility. The `AgentState` TypedDict carries full conversation history + lead fields across every turn, providing true multi-turn memory without a database.

### Graph Flow
```
START → classify_intent
           ├─ GREETING       → respond_greeting → END
           ├─ PRODUCT_INQUIRY → rag_respond      → END
           └─ HIGH_INTENT    → collect_lead
                                  ├─ (fields missing) → END (continues next turn)
                                  └─ (all filled)      → capture_lead → END
```

### Per-User State
Each Telegram `user_id` maps to its own `AgentState` in the `user_sessions` dict. Users are fully isolated — their conversations never interfere.

### RAG Pipeline
The `knowledge_base/autostream_kb.json` is loaded once at startup and injected into the LLM system prompt on every call — fast, accurate, no hallucination.

---

## WhatsApp Deployment (Bonus)

To deploy on WhatsApp instead of Telegram, replace `telegram_bot.py` with a FastAPI webhook server:

```python
from fastapi import FastAPI, Request
import httpx

app = FastAPI()
sessions = {}   # { whatsapp_number: AgentState }

@app.post("/webhook")
async def receive(request: Request):
    data = await request.json()
    sender = data["entry"][0]["changes"][0]["value"]["messages"][0]["from"]
    text   = data["entry"][0]["changes"][0]["value"]["messages"][0]["text"]["body"]

    state = sessions.get(sender) or initial_state()
    state["messages"].append(HumanMessage(content=text))
    state = graph.invoke(state)
    sessions[sender] = state

    reply = [m for m in state["messages"] if m.type == "ai"][-1].content
    await send_whatsapp(sender, reply)
    return {"status": "ok"}
```

Register the `/webhook` URL in the Meta Developer Console under WhatsApp → Configuration.
