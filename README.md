# Beacon

Marketing mix modelling for pharma brands: seven stages, an AI agent in each one, and every setting open to you.

## Run it on your computer

You need Python 3.13. The screens are already built, so Node is only needed if you change them.

```
python3.13 -m venv .venv
. .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export OPENAI_API_KEY=...              # optional. Windows PowerShell: $env:OPENAI_API_KEY="..."
uvicorn backend.main:app --port 8000
```

Open http://localhost:8000 and create the first account. Start a workflow, then choose **Load the example data** under Data files for the synthetic FreePso files.

The agents use OpenAI by default. Without a key the app still works: the agent panel says "AI Provider Not Configured" and runs rule-based checks.

`docs/Beacon_Guide.md` covers the workflow, the AI provider and its costs, deployment on Render, changing the app and known limits.
