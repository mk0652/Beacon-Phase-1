# Beacon guide

## 1. The workflow

| Stage | What you control by hand | What the agent does |
|---|---|---|
| 1 Setup | Brief, business questions, value of one TRx, expected impact per channel | Finds gaps and conflicts, sharpens questions, drafts expectations |
| 2 Data files | File type, meaning of every column, row filters, duplicates, split by sub-type | Checks the tags and proposes corrections |
| 3 Data review | Which metric stands for each channel, period, date range, missing sales | Checks totals and says which questions the data can answer |
| 4 Features | Adstock decay, length and delay, saturation curve, units, controls, events, caps, merged channels, model level | Tests settings on your data and proposes the ones it supports |
| 5 Models | Model type, effects, controls, priors, held-out periods, channel list, score weights and overrides, final model | Fits candidates, compares them and proposes a final model |
| 6 Results | Reporting period, spend, budget scenarios, commentary | Explains results against each question |
| 7 Deep-dives | Cuts by group, response tests by group, sub-types | Picks useful cuts and explains them |

Agents cannot change your data or settings. Each proposal waits until you accept, edit or reject it, one item at a time. Every change, yours or an accepted proposal, goes into the history with who, when, before, after and why. You can save a version and restore it.

The model agent can fit candidate models, which appear on the leaderboard labelled "AI agent". Choosing one as final is still a proposal for you to accept.

If you change an early stage, the later ones are marked out of date. Nothing is deleted.

### Your files

CSV, TSV or Excel. The app suggests what each file and column is, and you can change it.

- **Prescriber files** need an NPI column and a date. **Market files** need a DMA code or name and a date.
- **One prescriber file must carry the DMA code**, so that prescriber sales roll up to markets.
- **Event rows are fine.** One row per call, email or daily campaign is added up to months.
- **Speaker programs** can come as an attendee list and an event table that share an event ID. They are joined one event to many attendees. Each event's cost is split over its attendees, so it counts once. Cancelled events are left out with their attendees.
- **Sales split by product:** if product columns add up to a total, only the total is switched on.
- At least 12 months are needed. With less than two years, season cannot be told apart from trend, so the default is one effect per month.

### Adstock and saturation

Features shows what each setting does: the carry-over of one burst, the curve, and a real prescriber or market before and after. **Test** fits every combination on the grid and shows the fit as a heat map. Outlined cells cannot be told apart from the best one. When many cells are outlined, the data cannot settle the choice and it is yours to make.

### Model types

| Type | Use it when |
|---|---|
| OLS | You want the plain benchmark |
| Positive OLS | A channel cannot plausibly reduce sales |
| Ridge | Channels move together |
| Elastic net | You want weak channels dropped |
| Bayesian | You want full ranges, or have prior knowledge to state |
| Bayesian hierarchical | Response differs by segment |

Each can use fixed, random or no entity effects, and last period's sales. The prescriber model runs first. The market model then explains what is left, so nothing is counted twice.

The score is 40% statistical, 30% business sense and 30% benchmark. Parts with no evidence are left out and shown as not assessed. Your expectations score a model. They never change its coefficients unless you enter them as priors in a Bayesian model.

## 2. The AI agents

### Set up Google Gemini

The current application implements the Google Gemini provider. It does not currently implement the OpenAI or Anthropic adapters described in older versions of this guide.

1. Create an API key in Google AI Studio.
2. Set `GEMINI_API_KEY` on the server. Never commit a real key or put it in frontend code.
3. Set `LLM_PROVIDER=gemini` and, optionally, `GEMINI_MODEL=gemini-2.5-flash`.
4. Restart or redeploy the service, then open a workflow stage and check the agent status.

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `gemini` | The implemented provider. |
| `GEMINI_API_KEY` | none | Server-side Google AI Studio key. |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model used by the agent. |
| `LLM_MAX_TOOL_ROUNDS` | `24` | Maximum model/tool rounds per request. |
| `LLM_MAX_TOOL_CALLS` | `80` | Maximum tool calls per request. |
| `LLM_TIMEOUT_SECONDS` | `300` | Timeout for an individual provider call. |
| `LLM_MAX_RETRIES` | `2` | Extra attempts after retryable provider failures. |
| `LLM_MAX_OUTPUT_TOKENS` | `32000` | Maximum output tokens per answer. |
| `BEACON_AGENTS` | `on` | Set to `off` to disable model-backed agents. |

The agent panel reports whether Gemini is connected, configured, unavailable or not configured. A successful run updates the connection status. A failed AI run does not apply any setting changes. You can retry, continue manually, or explicitly run the fixed rule-based checks.

### Rate limits and failure handling

Gemini quota and rate-limit errors are reported as provider errors. The provider retries retryable failures up to `LLM_MAX_RETRIES`, with a short backoff. Keep agent requests focused and avoid launching multiple runs against the same workflow. If quota is exhausted, wait for the quota window to reset or review the project's Google AI Studio limits. Rule-based checks remain available and do not require a model key.

### Approvals and data handling

The agent can inspect workflow context and call server-side tools, but it cannot directly apply proposed settings. Proposals remain pending until a person accepts, edits or rejects them. Accepted changes are written to workflow history.

The provider receives the agent instructions, the stage context returned by Beacon tools, user prompts and tool results. Do not upload confidential client data unless the data handling terms and your client agreement permit processing through the configured Google service. The API key stays on the server and must never be placed in Git or browser code.

### Provider implementation

`backend/agents/providers/gemini.py` implements Gemini calls. `backend/agents/providers/factory.py` selects the provider named by `LLM_PROVIDER`. The agent loop, tool definitions, approvals and screens are provider-independent, but only Gemini is currently registered in the provider factory. OpenAI and Anthropic are not currently supported by this repository's runtime.

## 3. Deploy

The app is one container and one Postgres database. Everything you upload is stored in the database, so the container needs no disk.

### Render, free plan

`render.yaml` is set up for a demo on Render's free plans.

1. Push the contents of this folder to a **private** Git repository, with `render.yaml` at the top level.
2. In Render choose **New**, then **Blueprint**, and connect the repository.
3. Add your Google AI Studio key as `GEMINI_API_KEY` in Render, then choose **Deploy Blueprint**.
4. When the `beacon` service is live, copy `SETUP_CODE` from its **Environment** page.
5. Open the service's address and create the first administrator with that code.
6. Start a workflow, load the example data, and choose **Get recommendations** once to confirm that the agents work.

What to expect on the free plan:

- **It sleeps after 15 minutes without visitors.** The next visit wakes it in about a minute. Saved work stays. Open it a few minutes before a demo.
- **Keep the page open while something runs.** An open page keeps the service awake. If it does stop during a run, that run is marked as failed and can be started again.
- **It is slow.** In our test at the same processor and memory limits, loading and joining the example data took about a minute, the transformation search and the fitting of all model types about 2 to 3 minutes each. Work through the stages once beforehand, so the results are ready to show.
- **One job runs at a time**, and each upload can be up to 30 MB. Files much bigger than the example data may run out of memory.
- **The database lasts 30 days.** Render then locks it, and deletes it 14 days later unless you upgrade.

Gemini API usage and quotas are governed by your Google AI Studio project and are separate from Render's free plan. See Render's [free plan limits](https://render.com/docs/free).

To move off the free plan, change the two `plan` lines in `render.yaml`. `1c-2g` for the service and `0.1c-256mb` for the database cost $25 and $6 a month in December 2026, before storage. See [Render's pricing](https://render.com/pricing). To change the Gemini key later, edit `GEMINI_API_KEY` under Environment. Change the model with `GEMINI_MODEL`.

### Any other container host

Build the `Dockerfile` and set these, plus the settings in section 2.

| Variable | Needed | Meaning |
|---|---|---|
| `DATABASE_URL` | Yes | Postgres address |
| `JWT_SECRET` | Yes | At least 32 random characters. Changing it signs everyone out |
| `SETUP_CODE` | Yes | Protects the first administrator account |
| `GEMINI_API_KEY` | For agents | Turns the agents on |
| `MAX_UPLOAD_MB` | No | 200 by default |
| `BEACON_WORKERS` | No | Jobs at the same time, 2 by default |
| `SESSION_HOURS` | No | 12 by default |

Give it at least 512 MB of memory, or 2 GB for several users or larger files, and let it reach Google's Gemini API. Serve it over HTTPS, because the sign-in cookie needs it. Back up the database.

Administrators add people and choose which brands each can see under **People and benchmarks**.

## 4. Change the app

| To change | Edit |
|---|---|
| What an agent is told, and its tools | `backend/agents/definitions.py`, `backend/agents/tools.py` |
| The AI provider, or how it is called | `backend/agents/providers/` |
| Rule-based checks | `backend/agents/rules.py` |
| Default adstock and curve, or a new curve | `backend/engine/transforms.py` |
| Default controls | `default_stage` in `backend/workflow.py` |
| Model types | `FAMILIES` and `fit` in `backend/engine/model.py` |
| The automatic search list | `CANDIDATES` in `backend/results.py` |
| Score checks | `backend/engine/score.py` |
| How names are recognised in files | Top of `backend/data/ingest.py` |
| The usual metric for a channel | `METRIC_PREFERENCE` in `backend/data/ard.py` |
| A screen | `web/src/stages/` |
| Colours and spacing | `web/src/styles.css` |
| The example data | CSV files in `demo_data/` |

After a screen change: `cd web && npm ci && npm run build`. While working on screens, run `npm run dev` beside the server.

Tests: `pip install -r requirements-dev.txt`, then `python -m pytest tests`. To test on Postgres, set `TEST_DATABASE_URL` to an empty database.

There are no database migrations yet. New tables are created at start, but if you add a column to an existing table you must add it to a live database yourself.

## 5. Known limits

- **No live OpenAI run yet.** The OpenAI connection was tested with the official SDK against a local test server, not with a real key. Do step 6 in section 3 before you rely on it.
- **Uploads only.** There are no connectors to outside data sources yet.
- **One server process.** Progress of running jobs is held in memory, so do not run several copies. A restart stops running jobs, and they can be started again.
- **Ranges are narrower than the real uncertainty.** They cover sampling error for the settings you chose, not the choice of adstock, curve or model. Use Compare to see how far results move.
- **Market channels are harder to measure than prescriber channels.** On the example data, where the built-in answer is known, prescriber channels came within 6% of it. HCP display, HCP paid search and DTC display came out about 30% low, and their ranges did not always cover the true value.
- **It is observational.** Confirm large budget moves with a field test.
