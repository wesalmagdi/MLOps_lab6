import json
import requests
import gradio as gr
from fastapi import FastAPI

MODEL = "llama3.2:3b"
OLLAMA_URL = "http://localhost:11434"


def check_status():
    try:
        response = requests.get(
            f"{OLLAMA_URL}/api/tags",
            timeout=3
        )
        response.raise_for_status()

        models = response.json().get("models", [])

        if any(m["name"] == MODEL for m in models):
            return "ONLINE · Model available"

        return "Model not found"

    except requests.RequestException:
        return "OFFLINE · Ollama unavailable"


def respond(message, history, temperature, max_tokens):
    history = list(history or [])

    if not message.strip():
        yield "", history
        return

    history.append({
        "role": "user",
        "content": message
    })

    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful AI assistant. "
                "Provide accurate, structured answers. "
                "Use Markdown and formatted code blocks "
                "when appropriate."
            )
        },
        *history
    ]

    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": True,
        "options": {
            "temperature": temperature,
            "num_predict": int(max_tokens)
        }
    }

    history.append({
        "role": "assistant",
        "content": ""
    })

    yield "", history

    try:
        with requests.post(
            f"{OLLAMA_URL}/api/chat",
            json=payload,
            stream=True,
            timeout=300
        ) as response:

            response.raise_for_status()

            answer = ""

            for line in response.iter_lines():

                if line:
                    data = json.loads(line)

                    if "error" in data:
                        raise RuntimeError(data["error"])

                    answer += data.get(
                        "message", {}
                    ).get("content", "")

                    history[-1]["content"] = answer

                    yield "", history

    except Exception as e:
        history[-1]["content"] += f"\n\nError: {e}"
        yield "", history


css = """
body, .gradio-container {
    background: #09090f !important;
    color: #f4f4f5 !important;
}

.gradio-container {
    max-width: 1600px !important;
    margin: auto !important;
    padding: 24px !important;
    font-family: 'Inter', sans-serif !important;

    --body-background-fill: #09090f;
    --body-text-color: #f4f4f5;
    --block-background-fill: #111118;
    --block-border-color: #27272f;
    --block-label-text-color: #a1a1aa;
    --background-fill-primary: #111118;
    --background-fill-secondary: #18181f;
    --border-color-primary: #27272f;
    --input-background-fill: #18181f;
    --input-border-color: #34343f;
    --body-text-color-subdued: #a1a1aa;
    --color-accent: #8b5cf6;
}

#sidebar {
    background: #111118 !important;
    border: 1px solid #27272f !important;
    border-radius: 18px !important;
    padding: 22px !important;
}

#brand {
    padding: 10px 0 20px;
}

#brand h1 {
    font-size: 30px !important;
    font-weight: 700 !important;
    letter-spacing: -1.5px;
    color: #c4b5fd !important;
}

#header {
    border-bottom: 1px solid #27272f;
    padding: 10px 4px 18px;
}

#chatbot {
    background: #0e0e15 !important;
    border: 1px solid #27272f !important;
    border-radius: 20px !important;
}

#status textarea {
    color: #34d399 !important;
    font-size: 12px !important;
}

#composer {
    background: #18181f !important;
    border: 1px solid #34343f !important;
    border-radius: 16px !important;
    padding: 12px !important;
}

textarea {
    color: #f4f4f5 !important;
    background: #18181f !important;
}

#send {
    background: #7c3aed !important;
    border: none !important;
    color: white !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
}

#send:hover {
    background: #6d28d9 !important;
}

button.secondary {
    background: #1c1c26 !important;
    color: #d4d4d8 !important;
    border: 1px solid #30303b !important;
    border-radius: 10px !important;
}

#footer {
    text-align: center;
    color: #71717a;
    font-size: 12px;
    padding: 12px;
}

footer {
    display: none !important;
}
"""


theme = gr.themes.Base(
    primary_hue="violet",
    secondary_hue="slate",
    neutral_hue="slate"
)


with gr.Blocks(title="Your Ai assistant") as gui:

    with gr.Row():

        # SIDEBAR
        with gr.Column(scale=1, min_width=260,
                       elem_id="sidebar"):

            gr.Markdown(
                """
                # Your AI Assistant
                Local Intelligence
                """,
                elem_id="brand"
            )

            new_chat = gr.Button("+ New conversation")

            gr.Markdown("### Model")

            gr.Markdown(
                """
                **Llama 3.2**

                3.2B parameters · Q4_K_M

                GGUF · Local inference
                """
            )

            status = gr.Textbox(
                value="Checking Ollama...",
                label="Connection status",
                interactive=False,
                elem_id="status"
            )

            refresh = gr.Button("Refresh connection")

            gr.Markdown("---")
            gr.Markdown("### Generation settings")

            temperature = gr.Slider(
                minimum=0,
                maximum=1.5,
                value=0.7,
                step=0.1,
                label="Temperature"
            )

            max_tokens = gr.Slider(
                minimum=128,
                maximum=4096,
                value=2048,
                step=128,
                label="Maximum output tokens"
            )

            gr.Markdown("---")

            gr.Markdown(
                """
                ### Privacy

                Inference runs on your machine.

                No cloud API or API key required.
                """
            )

        # MAIN CHAT AREA
        with gr.Column(scale=4):

            gr.Markdown(
                """
                ## Your local AI workspace
                Powered by Llama 3.2 and Ollama
                """,
                elem_id="header"
            )

            chatbot = gr.Chatbot(
                label="Conversation",
                height=540,
                show_label=False,
                elem_id="chatbot"
            )

            with gr.Row(elem_id="composer"):

                prompt = gr.Textbox(
                    placeholder="Ask anything...",
                    show_label=False,
                    lines=2,
                    scale=8
                )

                send = gr.Button(
                    "Send",
                    variant="primary",
                    scale=1,
                    elem_id="send"
                )

            gr.Examples(
                examples=[
                    ["Write a Python function to check prime numbers."],
                    ["Explain neural networks simply."],
                    ["Compare REST APIs and WebSockets."],
                    ["Implement binary search in Python."]
                ],
                inputs=prompt,
                label="Try something"
            )

            gr.Markdown(
                " Local AI Assistant / MLOps",
                elem_id="footer"
            )

    # EVENTS
    inputs = [
        prompt,
        chatbot,
        temperature,
        max_tokens
    ]

    outputs = [prompt, chatbot]

    send.click(
        fn=respond,
        inputs=inputs,
        outputs=outputs
    )

    prompt.submit(
        fn=respond,
        inputs=inputs,
        outputs=outputs
    )

    new_chat.click(
        fn=lambda: ("", []),
        outputs=[prompt, chatbot]
    )

    refresh.click(
        fn=check_status,
        outputs=status
    )

    gui.load(
        fn=check_status,
        outputs=status
    )


app = FastAPI(title="Your AI Assistant")

app = gr.mount_gradio_app(
    app,
    gui.queue(),
    path="/",
    theme=theme,
    css=css
)