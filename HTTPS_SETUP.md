# Public HTTPS access for `/demo`

## Working options

### 1. Pinggy free HTTPS tunnel (active now, temporary)
- Started under PM2 as `libai-pinggy` (`scripts/pinggy_tunnel.sh`).
- Get the current URL:

  ```bash
  bash scripts/pinggy_url.sh
  ```

- Open:

  ```text
  <URL>/demo?token=228628bde33ac808d89458e62db9210fcf19ac9f41cb7d54c84c18c0b5bc9972
  ```

- HTTPS means the browser microphone works without the Chrome insecure-origin flag.
- Limitation: free Pinggy URLs are random and expire after 60 minutes; PM2 restarts the
  tunnel automatically, but the URL changes. Custom/persistent domains require Pinggy Pro.

### 2. Cloudflare Tunnel (stable custom domain — recommended for `spbooks.myepg.info`)
- `libai-tunnel` is already running under PM2 with the provided Cloudflare token.
- In Cloudflare Zero Trust → Networks → Tunnels, add a Public Hostname:

  ```text
  spbooks.myepg.info -> HTTP://localhost:10100
  ```

- In Cloudflare DNS, replace the old `A` record (`122.228.216.178`) with:

  ```text
  CNAME  spbooks  <tunnel-id>.cfargotunnel.com   Proxy: ON
  ```

- Then use:

  ```text
  https://spbooks.myepg.info/demo?token=228628bde33ac808d89458e62db9210fcf19ac9f41cb7d54c84c18c0b5bc9972
  ```

### 3. Mapped port (HTTP only)
```text
http://122.228.216.178:20495/demo?token=228628bde33ac808d89458e62db9210fcf19ac9f41cb7d54c84c18c0b5bc9972
```
For the mic on HTTP, allow the origin in Chrome:
`chrome://flags/#unsafely-treat-insecure-origin-as-secure` →
add `http://122.228.216.178:20495` → Enable → Relaunch.

## Why HTTPS on port 20495 does not work
`122.228.216.178:20495` is the Vast portal's HTTP-mapped route, not raw TLS passthrough:

```text
openssl s_client -connect 122.228.216.178:20495 -servername spbooks.myepg.io
-> wrong version number / no peer certificate
```

So a Let's Encrypt certificate on that port cannot make the browser see HTTPS. Use a
tunnel (Pinggy/Cloudflare) or ask the provider to expose 80/443 directly for Caddy ACME.
