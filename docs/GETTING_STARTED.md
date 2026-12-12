# Step-by-step: run it, deploy it, show it off

This guide assumes no prior experience with Git or deployment. Allow about an hour the first time.

## 1. Install the tools (once)

- **Python 3.10+**: [python.org/downloads](https://www.python.org/downloads/). On Windows, tick "Add Python to PATH".
- **Git**: [git-scm.com/downloads](https://git-scm.com/downloads).
- **A code editor**: [VS Code](https://code.visualstudio.com/) is a good choice.
- **A GitHub account**: [github.com/signup](https://github.com/signup).
- **One API key**, either:
  - **Gemini (free):** go to [aistudio.google.com/apikey](https://aistudio.google.com/apikey), sign in with a Google account, click **Create API key** and copy it (it starts with `AIza`). The free tier needs no card. Its limits are fine for a demo, and Google may use free-tier prompts to improve its products, so only use sample data like Chinook.
  - **Claude (paid):** sign in at [console.anthropic.com](https://console.anthropic.com), add a small amount of credit under Billing, then create a key under API Keys (it starts with `sk-ant-`).

  Treat the key like a password.

> Use a personal account and your own computer for this project, not your work laptop or work accounts.

## 2. Run it on your computer

Open a terminal in the project folder (in VS Code: Terminal → New Terminal).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pytest                           # should say "21 passed"
cp .env.example .env             # Windows: copy .env.example .env
```

Open `.env` and add your key:

- **Claude:** replace `sk-ant-...` with your key.
- **Gemini:** set `LLM_PROVIDER=gemini`, remove the `#` in front of `GEMINI_API_KEY` and paste your key there.

Then:

```bash
python ask.py "How many customers are there?"
streamlit run app.py             # opens http://localhost:8501
```

## 3. Measure accuracy

```bash
python -m evals.run_eval --limit 5   # quick check
python -m evals.run_eval             # all 30 questions
python -m evals.run_eval --provider gemini   # same test on Gemini
```

Copy the per-difficulty numbers into the README's Evaluation table. A full run makes roughly 60 to 100 API calls. To spend less, set `CLAUDE_MODEL=claude-sonnet-5-5` in `.env` (it's cheaper), and say in the README which model the numbers are for. Running it on both Claude and Gemini and comparing them makes a nice extra table for the README. On Gemini's free tier, if you hit a rate limit, use `--limit 10` and run in batches, or set `GEMINI_MODEL=gemini-3.5-flash-lite`.

## 4. Get the code from GitHub

The project is already on GitHub at [github.com/madhumitha86/talk-to-your-data-agent](https://github.com/madhumitha86/talk-to-your-data-agent). To work on it on your computer:

```bash
git clone https://github.com/madhumitha86/talk-to-your-data-agent.git
cd talk-to-your-data-agent
```

(Do this before step 2 if you don't have the folder yet.) If `git push` asks for a password, use a **personal access token** (GitHub → Settings → Developer settings → Personal access tokens), or use [GitHub Desktop](https://desktop.github.com/).

> ⚠️ **Never commit your API key.** `.gitignore` already excludes `.env` and `.streamlit/secrets.toml`. Run `git status` before each commit to check. If you ever push a key by mistake, delete it (in the Anthropic Console or Google AI Studio) straight away and create a new one.

## 5. Deploy on Streamlit Community Cloud (free)

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Choose your repository, branch `main`, main file `app.py`. Optionally pick a custom URL like `talk-to-data-<yourname>`.
4. Open **Advanced settings → Secrets** and paste:

   For Gemini (free):

   ```toml
   LLM_PROVIDER = "gemini"
   GEMINI_API_KEY = "AIza-your-key"
   GEMINI_MODEL = "gemini-3.8-flash"
   ```

   Or for Claude:

   ```toml
   LLM_PROVIDER = "anthropic"
   ANTHROPIC_API_KEY = "sk-ant-your-key"
   CLAUDE_MODEL = "claude-sonnet-5-5"
   ```

   (Sonnet keeps the cost of public visitors low. Use `claude-opus-5-5` if you prefer.)
5. Click **Deploy**. After a few minutes you get a public link. Put it at the top of your README.

**Protect your budget:** anyone with the link uses your key. With Claude, set a monthly spend limit in the Anthropic Console (Settings → Limits), for example $10. With Gemini's free tier there's no bill, but busy visitors can hit the free rate limit.

## 6. Make it look great to recruiters

- **Demo GIF.** Record 20 seconds of asking two questions (free tools: [ScreenToGif](https://www.screentogif.com/) on Windows, Kap on Mac). Save it as `docs/demo.gif`, then commit and push.
- **Fill in the README placeholders:** live link, accuracy numbers, and a sentence on what you learned from the failures.
- **Repository details:** on the repo page, click the ⚙️ next to "About", add a one-line description, the demo link, and topics such as `ai-agents`, `llm`, `text-to-sql`, `claude`, `gemini`, `streamlit`, `data-analytics`.
- **Pin it** on your GitHub profile (Customize your pins).
- **LinkedIn post:** the problem, a GIF, the accuracy number, one thing that surprised you, and the link.

## Updating later

```bash
git add .
git commit -m "Describe what you changed"
git push
```

Streamlit Cloud redeploys automatically after each push.
