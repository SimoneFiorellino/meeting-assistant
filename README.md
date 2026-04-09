# Meeting Assistant

This project turns an uploaded meeting recording into:

- a transcript
- cleaned product terminology for finance-related conversations
- meeting minutes
- a task list

The main app is implemented in [speech_analyzer.py](/home/prez/projects/meeting-assistant/speech_analyzer.py).

## What It Uses

The project is built around a small set of libraries that each handle a distinct part of the pipeline:

- `gradio`
  Provides the web UI for uploading audio, showing generated notes, and downloading the output file.

- `transformers`
  Runs automatic speech recognition through the Hugging Face `pipeline()` API using `openai/whisper-tiny.en`.

- `torch`
  Backend runtime used by the speech recognition model.

- `langchain`
  Builds the prompt flow that turns processed transcript text into meeting minutes and task items.

- `langchain-ollama`
  Connects the app to a local Ollama model, currently configured for `phi3:mini`.

- `pydantic`
  Included as part of the project dependency stack used by LangChain and related components.

## How The App Works

1. A user uploads an audio file in the Gradio interface.
2. Hugging Face Transformers transcribes the audio with Whisper.
3. The transcript is normalized to ASCII text.
4. A local Ollama-backed model rewrites finance/product terminology into cleaner forms.
5. LangChain applies a prompt template to generate meeting minutes and a task list.
6. The result is saved to `meeting_minutes_and_tasks.txt` and returned through the UI.

## Project Files

- [speech_analyzer.py](/home/prez/projects/meeting-assistant/speech_analyzer.py)
  Main end-to-end app: transcription, transcript cleanup, summarization, and Gradio UI.

- [simple_llm.py](/home/prez/projects/meeting-assistant/simple_llm.py)
  Helper for creating the Ollama chat model used by the app.

- [simple_speech2text.py](/home/prez/projects/meeting-assistant/simple_speech2text.py)
  Smaller transcription-only Gradio example.

- [pyproject.toml](/home/prez/projects/meeting-assistant/pyproject.toml)
  Project metadata and pinned dependencies.

## Requirements

- Python `3.11`
- Ollama installed and running locally
- The `phi3:mini` model available in Ollama

## Installation

Using `uv`:

```bash
uv sync
```

If you need the Ollama model:

```bash
ollama pull phi3:mini
```

## Run

Start the main app with:

```bash
uv run python speech_analyzer.py
```

The Gradio app launches on `http://0.0.0.0:5000`.

## Output

The application returns:

- generated meeting minutes in the browser
- a downloadable text file: `meeting_minutes_and_tasks.txt`
