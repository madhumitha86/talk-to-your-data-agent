# Step-by-step: run it, put it on GitHub, deploy it

This guide assumes no prior experience with Git or deployment. Allow about an hour the first time.

## 1. Install the tools (once)

- **Python 3.10+**: [python.org/downloads](https://www.python.org/downloads/). On Windows, tick "Add Python to PATH".
- **Git**: [git-scm.com/downloads](https://git-scm.com/downloads).
- **A code editor**: [VS Code](https://code.visualstudio.com/) is a good choice.
- **A GitHub account**: [github.com/signup](https://github.com/signup).
- **An Anthropic API key**: sign in at [console.anthropic.com](https://console.anthropic.com), add a small amount of credit under Billing, then create a key under API Keys. Treat it like a password.

> Use a personal account and your own computer for this project, not your work laptop or work accounts.

## 2. Run it on your computer

Open a terminal in the project folder (in VS Code: Terminal → New Terminal).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pytest                           # should say "16 passed"
cp .env.example .env             # Windows: copy .env.example .env
```

Open `.env` and replace `sk-ant-...` with your key. Then:

```bash
python ask.py "How many customers are there?"
streamlit run app.py             # opens http://localhost:8501
```

## 3. Measure accuracy

```bash
python -m evals.run_eval --limit 5   # quick check
python -m evals.run_eval             # all 30 questions
```

Copy the per-difficulty numbers into the README's Evaluation table. A full run makes roughly 60 to 100 API calls. To spend less, set `CLAUDE_MODEL=claude-sonnet-5-5` in `.env` (it's cheaper), and say in the README which model the numbers are for.

## 4. Put it on GitHub

1. On GitHub, click **New repository**. Name it `talk-to-your-data-agent`, make it **Public**, and leave "Add a README" **unticked** (you already have one).
2. In your terminal, in the project folder:

```bash
git init
git add .
git status                       # check that .env is NOT in the list
git commit -m "Talk-to-your-data AI agent: Claude + SQL + Streamlit"
git branch -M main
git remote add origin https://github.com/madhumitha86/talk-to-your-data-agent.git
git push -u origin main
```

If `git push` asks for a password, use a **personal access token** (GitHub → Settings → Developer settings → Personal access tokens), or install [GitHub Desktop](https://desktop.github.com/) and publish from there.

> ⚠️ **Never commit your API key.** `.gitignore` already excludes `.env`. If you ever push a key by mistake, delete it in the Anthropic Console straight away and create a new one.

## 5. Deploy on Streamlit Community Cloud (free)

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Choose your repository, branch `main`, main file `app.py`. Optionally pick a custom URL like `talk-to-data-<yourname>`.
4. Open **Advanced settings → Secrets** and paste:

   ```toml
   ANTHROPIC_API_KEY = "sk-ant-your-key"
   CLAUDE_MODEL = "claude-sonnet-5-5"
   ```

   (Sonnet keeps the cost of public visitors low. Use `claude-opus-5-5` if you prefer.)
5. Click **Deploy**. After a few minutes you get a public link. Put it at the top of your README.

**Protect your budget:** anyone with the link spends your credit. In the Anthropic Console, set a monthly spend limit (Settings → Limits), for example $10.

## 6. Make it look great to recruiters

- **Demo GIF.** Record 20 seconds of asking two questions (free tools: [ScreenToGif](https://www.screentogif.com/) on Windows, Kap on Mac). Save it as `docs/demo.gif`, then commit and push.
- **Fill in the README placeholders:** live link, accuracy numbers, and a sentence on what you learned from the failures.
- **Repository details:** on the repo page, click the ⚙️ next to "About", add a one-line description, the demo link, and topics such as `ai-agents`, `llm`, `text-to-sql`, `claude`, `streamlit`, `data-analytics`.
- **Pin it** on your GitHub profile (Customize your pins).
- **LinkedIn post:** the problem, a GIF, the accuracy number, one thing that surprised you, and the link.

## Updating later

```bash
git add .
git commit -m "Describe what you changed"
git push
```

Streamlit Cloud redeploys automatically after each push.
