# GitHub + Streamlit Community Cloud deployment

## Important before making the app public

This application currently uses SQLite for paper-trading accounts and the EOD scheduler is a separate long-running process. Streamlit Community Cloud is suitable for hosting the UI, but its app runtime should not be treated as a durable database server or a guaranteed always-on scheduler.

For a real multi-user public deployment, move the account/ledger database to a managed PostgreSQL database (for example Supabase/Neon) and run EOD valuation as a separate scheduled job. Do not put passwords, Kite API keys, access tokens, or `secrets.toml` in GitHub.

## GitHub

```bash
git init
git add .
git commit -m "Initial public paper trading analytics terminal"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```

## Streamlit Community Cloud

1. Open https://share.streamlit.io/
2. Sign in with GitHub.
3. Create app.
4. Select the GitHub repository and `main` branch.
5. Set the entrypoint to `app.py`.
6. Select the Python version used for local testing.
7. Put production secrets into Streamlit's **Advanced settings -> Secrets**.
8. Deploy.
9. In Sharing settings, choose **This app is public and searchable** if you want a public URL.

## Secrets

Use `.streamlit/secrets.toml.example` as the template. Never commit `.streamlit/secrets.toml`.

## Production database

Before relying on user accounts, balances, positions, or daily P&L, replace the SQLite persistence layer with PostgreSQL. A public Streamlit app can otherwise lose local state when its runtime is rebuilt/restarted.

## EOD scheduler

Do not rely on `server_scheduler.py` running continuously inside Community Cloud. Run it as a separate scheduled worker/server and point it at the same production database.

## Security

- Keep the repository private until secrets and persistence have been reviewed.
- Never commit API keys or broker access tokens.
- Use HTTPS only.
- Do not use real-money broker credentials for paper trading.
- Add rate limiting / account lockout before exposing registration publicly.
