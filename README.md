# Your Local AI Assistant

A locally hosted AI assistant powered by Llama 3.2, developed for the MLOps LLM Serving Lab.

## Features

- Fully local LLM inference using Ollama.
- Custom dark-themed Gradio interface.
- FastAPI integration.
- Real-time response streaming.
- Conversation history.
- Adjustable temperature and maximum output tokens.
- Model availability monitoring.
- Markdown and code generation support.

## Technologies

- Python
- Ollama
- Llama 3.2:3B (Q4_K_M)
- FastAPI
- Gradio
- Uvicorn

## Installation

Install the dependencies:

```bash
pip install -r requirements.txt
```

Download the model:

```bash
ollama pull llama3.2:3b
```

Ensure Ollama is running, then launch the application:

```bash
uvicorn app.main:app --port 8000
```

Open http://localhost:8000 in your browser.

## Architecture

User → Gradio → FastAPI-hosted Python application → Ollama API → Llama 3.2

All model inference is performed locally without external APIs or API keys.

## Application Screenshot

![An AI Assistant Interface](main.png)
## Code Generation Demonstration

Your AI assistant can generate Python functions and provide explanations
using the locally hosted Llama 3.2 model.

![Code Generation Demo](main_code.png)