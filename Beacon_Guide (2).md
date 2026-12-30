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

### Set up OpenAI

1. Create a key at https://platform.openai.com/api-keys, in a project with billing on. Give the project a monthly budget.
2. Set `OPENAI_API_KEY` on the server and restart. Never put a key in a file that goes into Git.
3. Open any stage. The agent panel shows the status, and the model in use.

| The panel says | Meaning |
|---|---|
| OpenAI Connected | The key and model were checked with OpenAI, or a run just worked. Rechecked every few minutes |
| OpenAI Configured | A key is set, but the check could not confirm it. Restricted keys can cause this. Agents still run |
| AI Service Unavailable | OpenAI refused or did not answer. The reason is shown, and you can still try again |
| AI Provider Not Configured, Rule-Based Checks Active | No usable key. The reason is shown |

While an agent works, the panel shows each step. Afterwards it lists the checks that were run, which ones failed, the model, tokens and time.

### Settings

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `openai` | `openai` or `anthropic` |
| `OPENAI_API_KEY` | none | Turns the agents on |
| `OPENAI_MODEL` | `gpt-6.2-sol` | Any OpenAI model with the Responses API and function calling |
| `OPENAI_REASONING_EFFORT` | `medium` | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or `off` |
| `LLM_MAX_TOOL_ROUNDS` | `24` | Times the agent may run tools and ask the model again, per request |
| `LLM_TIMEOUT_SECONDS` | `300` | Wait for each answer |
| `LLM_MAX_RETRIES` | `2` | Extra attempts after a timeout, rate limit or server error |
| `LLM_MAX_TOOL_CALLS` | `80` | Tool calls in total, per request |
| `LLM_MAX_OUTPUT_TOKENS` | `32000` | Longest answer, reasoning included |
| `BEACON_AGENTS` | `on` | `off` turns the agents off even when a key is set |

With two retries, a call that keeps timing out can take three times `LLM_TIMEOUT_SECONDS` before you see the error.

### Which model

`gpt-6.2-sol` is the default because OpenAI describes it as its go-to model for everyday work and agents, it supports the Responses API and function calling, and it costs a quarter of the flagship's input price.

| Model | Input / output, per million tokens | Use it when |
|---|---|---|
| `gpt-6.3-astra` | $8 / $40 | Recommendations need deeper reasoning |
| `gpt-6.2-sol` | $2 / $10 | Default |
| `gpt-6.1-terra` | $1 / $5 | Cost matters more |
| `gpt-6-luna` | $0.10 / $0.50 | Trying things out |

**Reasoning effort depends on the model.** `gpt-6.2-sol` and `gpt-6.3-astra` take `low` to `max` and `gpt-6.2-sol` rejects `none`. `gpt-6.1-terra` and `gpt-6-luna` also take `none`. Older models without reasoning reject the setting, so use `off`, which leaves it out. If a model rejects the effort you chose, the panel says so and names the variable to change.

Prices and models as of December 2026. Check [OpenAI's models page](https://developers.openai.com/api/docs/models), [the gpt-6.2-sol page](https://developers.openai.com/api/docs/models/gpt-6.2-sol) and [the reasoning guide](https://developers.openai.com/api/docs/guides/reasoning) before you change them.

### Cost

An agent sends its instructions, tools and growing history on every round. On the example data we estimate about 60,000 input and 8,000 output tokens for a typical request, or roughly $0.20 on the default model. This is an estimate, not a measured bill. The panel shows real token counts after each run. Higher effort and more rounds cost more. Rule-based checks cost nothing.

To limit spend, set a budget on the OpenAI project, lower `LLM_MAX_TOOL_ROUNDS`, or choose a cheaper model.

### What is sent to OpenAI

- **Sent:** your setup text, questions typed to the agent, column and file names, monthly totals, test results and model results, and up to 30 common values of a column when the agent looks at one.
- **Hidden:** prescriber and record IDs, names, emails, territories, and free text with many different values.
- **Never sent:** whole files, passwords, keys or the database address.
- **Kept by OpenAI:** Beacon asks OpenAI not to store responses (`store=false`). OpenAI says API data is not used for training unless you opt in, and that abuse-monitoring logs can be kept for up to 30 days. See [OpenAI's data controls](https://developers.openai.com/api/docs/guides/your-data). Check this against your client agreements before you upload real client data.
- **The key** stays on the server. The screens never receive it, and it is removed from logged error text.

### When something goes wrong

A failed run changes no settings. The panel shows the reason and you can try again, work by hand, or run the rule-based checks. Technical details, without keys, are in the server log.

| Problem | What Beacon does |
|---|---|
| Timeout, rate limit, server error | Retries, then says what to do |
| Wrong key, unknown model, unsupported effort, no credit | Names the variable or account setting to fix |
| Answer cut off, or refused | Stops, and runs none of the tools in that answer |
| A tool fails, or gets wrong arguments | Tells the model, which can correct itself. The step is marked as failed |
| Too many rounds or calls | Stops at the limit |

### Without AI

With no key, the panel's button runs the rule-based checks: the same tests with fixed thresholds, no language model, labelled "Rules" in the panel and "fixed rules" in the history. Their proposals need your approval too. Questions in your own words need an agent. When a key is set but a run fails, Beacon does not swap in the rules by itself. You choose to run them.

### How providers fit in

| File in `backend/agents/` | Job |
|---|---|
| `core.py` | The agent loop, limits and tool checks. Names no provider |
| `definitions.py`, `tools.py` | What each agent is told, and the functions it may use |
| `providers/base.py` | What every provider must offer, and the shared list of error types |
| `providers/openai.py` | Responses API with function calling |
| `providers/anthropic.py` | Optional Claude adapter |
| `providers/factory.py` | Reads `LLM_PROVIDER`, and works out the status shown on screen |

**To use Claude instead:** change the Dockerfile to copy and install `requirements-anthropic.txt` as well as `requirements.txt`, then set `LLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY`. `ANTHROPIC_MODEL` and `ANTHROPIC_EFFORT` are optional. The default model, `claude-opus-5-6`, needs 30-day data retention on the account. If it declines a request, the call falls back to another Claude model.

**To add another provider:** write one class like `OpenAIProvider` and list it in `factory.py`. The agents, tools, approvals and screens stay the same.

## 3. Deploy

The app is one container and one Postgres database. Everything you upload is stored in the database, so the container needs no disk.

### Render, free plan

`render.yaml` is set up for a demo on Render's free plans.

1. Push the contents of this folder to a **private** Git repository, with `render.yaml` at the top level.
2. In Render choose **New**, then **Blueprint**, and connect the repository.
3. Paste your OpenAI key when it asks for `OPENAI_API_KEY`, then choose **Deploy Blueprint**.
4. When the `beacon` service is live, copy `SETUP_CODE` from its **Environment** page.
5. Open the service's address and create the first administrator with that code.
6. Start a workflow, load the example data, and choose **Get recommendations** once to confirm that the agents work.

What to expect on the free plan:

- **It sleeps after 15 minutes without visitors.** The next visit wakes it in about a minute. Saved work stays. Open it a few minutes before a demo.
- **Keep the page open while something runs.** An open page keeps the service awake. If it does stop during a run, that run is marked as failed and can be started again.
- **It is slow.** In our test at the same processor and memory limits, loading and joining the example data took about a minute, the transformation search and the fitting of all model types about 2 to 3 minutes each. Work through the stages once beforehand, so the results are ready to show.
- **One job runs at a time**, and each upload can be up to 30 MB. Files much bigger than the example data may run out of memory.
- **The database lasts 30 days.** Render then locks it, and deletes it 14 days later unless you upgrade.

OpenAI usage is billed by OpenAI and is not part of Render's free plan. See Render's [free plan limits](https://render.com/docs/free).

To move off the free plan, change the two `plan` lines in `render.yaml`. `1c-2g` for the service and `0.1c-256mb` for the database cost $25 and $6 a month in December 2026, before storage. See [Render's pricing](https://render.com/pricing). To change the OpenAI key later, edit it under Environment. Change the model in `render.yaml`.

### Any other container host

Build the `Dockerfile` and set these, plus the settings in section 2.

| Variable | Needed | Meaning |
|---|---|---|
| `DATABASE_URL` | Yes | Postgres address |
| `JWT_SECRET` | Yes | At least 32 random characters. Changing it signs everyone out |
| `SETUP_CODE` | Yes | Protects the first administrator account |
| `OPENAI_API_KEY` | For agents | Turns the agents on |
| `MAX_UPLOAD_MB` | No | 200 by default |
| `BEACON_WORKERS` | No | Jobs at the same time, 2 by default |
| `SESSION_HOURS` | No | 12 by default |

Give it at least 512 MB of memory, or 2 GB for several users or larger files, and let it reach `api.openai.com`. Serve it over HTTPS, because the sign-in cookie needs it. Back up the database.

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
