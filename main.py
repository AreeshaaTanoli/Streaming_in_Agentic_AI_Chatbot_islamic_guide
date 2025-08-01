import os
from dotenv import load_dotenv
from agents import Agent, Runner, AsyncOpenAI, OpenAIChatCompletionsModel
import chainlit as cl
from agents.run import RunConfig
from typing import cast

load_dotenv()
gemini_api_key = os.getenv("GEMINI_API_KEY")

if not gemini_api_key:
    raise ValueError("GEMINI_API_KEY is not set. Please ensure it is defined in your .env file.")

@cl.on_chat_start
async def chat_start():
    # Reference: https://ai.google.dev/gemini-api/docs/openai
    external_client = AsyncOpenAI(
        api_key=gemini_api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )

    model = OpenAIChatCompletionsModel(
        model="gemini-2.0-flash",
        openai_client=external_client
    )

    config = RunConfig(
        model=model,
        model_provider=external_client,
        tracing_disabled=True
    )

    cl.user_session.set("chat_history", [])
    cl.user_session.set("config", config)

    agent = Agent(
        name="Islamic Guide",
        instructions="You are an Islamic scholar. You will answer the user's questions using Quranic references in simple language and sime time provide some Islamic knowledge and some time use urdu for translation .",

        model=model
    )
    cl.user_session.set("agent", agent)
    await cl.Message(content="Welcome to the Islamic Guide! What would you like to talk about?").send()


@cl.on_message
async def chat_message(message: cl.Message):
    history = cl.user_session.get("chat_history") or []
    history.append({"role": "user", "content": message.content})

    msg = cl.Message(content="")
    await msg.send()

    agent: Agent = cast(Agent, cl.user_session.get("agent"))
    config: RunConfig = cast(RunConfig, cl.user_session.get("config"))

    try:
        print("\n[CALLING_AGENT_WITH_CONTENT]\n", history, "\n")

        result = Runner.run_streamed(agent, history, run_config=config)
        final_response = ""

        async for event in result.stream_events():
            if event.type == "raw_response_event" and hasattr(event.data, "delta"):
                token = event.data.delta
                final_response += token
                await msg.stream_token(token)

        msg.content = final_response  # Assign final streamed content
        history.append({"role": "assistant", "content": msg.content})
        cl.user_session.set("chat_history", history)

        print(f"User: {message.content}")
        print(f"Motivator: {msg.content}")

    except Exception as e:
        # await msg.update(f"Error: {str(e)}")
        await msg.update(content=f"Error: {str(e)}")

        print(f"Error: {str(e)}")
