# LangGraph PDF RAG Chatbot

A chatbot that answers questions from your PDFs. It is built with LangGraph, Gemini 2.5 Flash and FAISS. It can also search the web, check stock prices and do calculations.

## Demo/Screenshots

Asking questions about an uploaded PDF:

![PDF chat](docs/pdf.png)

Using tools (web search, stock price, calculator):

![Tools](docs/tools.png)

## Features
- Upload a PDF to a chat and ask questions about it
- Tools: PDF search, web search, stock prices, calculator
- Each chat has its own PDF index, saved on disk
- Chat history is saved, so old conversations are still there after a restart
- Streamlit interface with live tool status

## How it works

```mermaid
flowchart LR
    U[User] --> S[Streamlit UI]
    S -- upload PDF --> I[Split, embed, save in FAISS]
    S -- message --> C[Gemini chat node]
    C -- needs a tool --> T[Tools]
    T --> C
    C -- answer --> S
    T -- PDF question --> I
```

## Structure
```
app.py            Streamlit frontend
backend/
  config.py       settings (models, chunk size, paths)
  llm.py          Gemini and embedding models
  ingestion.py    PDF loading, splitting, FAISS index
  tools.py        PDF search, web search, stock price, calculator
  graph.py        LangGraph workflow and chat memory
  threads.py      list of past conversations
tests/            basic tests
```

## Setup
1. Install Python 3.10 to 3.12.
2. Open a terminal in the project folder and run:

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

On Mac or Linux, use `source venv/bin/activate` and `cp .env.example .env`.

3. Open the `.env` file and add your keys:
   - GOOGLE_API_KEY from Google AI Studio (https://aistudio.google.com/)
   - ALPHAVANTAGE_API_KEY from Alpha Vantage (https://www.alphavantage.co/support/#api-key)

4. Start the app:

```
python -m streamlit run app.py
```

## Troubleshooting
- "Could not import faiss": run `pip install faiss-cpu`, then start the app again.
- API key errors: make sure the `.env` file is in the same folder as `app.py`.

## Run the tests
```
pytest
```

## Limitations
- Only the last PDF uploaded in a chat can be searched.
- There is no login. Anyone using the same app can see all chats.

## Ideas for the future
- Support several PDFs in one chat
- Show page numbers as sources in answers
- Deploy on Streamlit Cloud
