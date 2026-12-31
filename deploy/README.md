# Hosting

The site is static files, so any web server works. This folder runs it in its own small Caddy container, behind a main Caddy that handles HTTPS.

1. Build on your computer: `python -m medimg.triage web`, then `npm run build` in `web/`.
2. Copy `web/build` to the server as `~/medimg/site`, next to `compose.yml` and `Caddyfile`.
3. Start it: `PROXY_NETWORK=<main Caddy network> docker compose up -d`
4. Add this to the main Caddyfile and reload it:

```
medimg-arnav.duckdns.org {
	reverse_proxy medimg-web:80
}
```

The two `Cross-Origin` headers in `Caddyfile` let the model use several processor cores. Without them the app still works, more slowly.
