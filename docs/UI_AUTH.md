# UI authentication responsibilities

This document covers what a browser UI must do to authenticate against giskard-wb-api. The server
is a stateless OAuth2 resource server. It never sees a password, runs no sign-in flow, keeps no
session and sets no cookies. It checks the bearer access token on each request and nothing else.
Everything else is the UI's job: signing users in, getting and refreshing tokens, attaching them,
recovering from failures, and signing users out.

The server side is in `src/giskard_wb_api/auth.py` and `src/giskard_wb_api/app.py`. Operator setup
for Keycloak is in [QUICKSTART.md §1](QUICKSTART.md#1-keycloak-oidc).

## What the server checks

Every `/api/...` endpoint authenticates the request before doing anything else. Only `GET /healthz`
is open. The server checks the following, in order:

1. **Header.** The request must carry `Authorization: Bearer <token>`. The word `Bearer` is
   case-insensitive and the header carries exactly one token.
2. **Signature.** The token must be a JWT signed by a key in the issuer's JWKS. The algorithm must be
   one of `oidc.algorithms`, which defaults to RS256, PS256 and ES256. The server fetches keys
   through OIDC discovery and caches them for 10 minutes. It refetches early when it sees an
   unknown `kid`.
3. **Issuer.** `iss` must equal `oidc.issuer` exactly: the same scheme and host, and no trailing slash.
4. **Audience.** `aud` must include one of `oidc.audience`.
5. **Expiry.** `exp` and `sub` must be present. The token must be unexpired, allowing
   `oidc.clock_tolerance_seconds` of clock skew (30 by default).
6. **It must be an access token, not an ID token.** The server rejects the token if it has a
   `nonce` or `at_hash` claim, a `typ` claim of `ID`, or a header `typ` of `id_token+jwt`. If
   `oidc.require_at_jwt_type` is on, the header must also say `typ: at+jwt`. This is off for
   Keycloak.
7. **Scope.** This check applies only if `oidc.required_scope` is set. The token's `scope` (or `scp`)
   must then contain that scope.

There are **no roles**. Every authenticated caller can see and change every run and every saved
config. The server records who created a run or config from the token's `iss` and `sub`. For
display it also stores a name, the first of `preferred_username`, `email` and `name` that is present.

## Responsibilities

### 1. Sign users in with authorization code + PKCE

- Register the UI with the identity provider as a **public client**. Never ship a client secret
  to the browser.
- Use the authorization code flow with **PKCE (S256)**. Don't use the implicit flow or the
  password grant. Use a maintained library, such as `oidc-client-ts`, rather than hand-rolling the
  flow.
- The `authority` you configure must be the same URL as the server's `oidc.issuer`. The server
  compares `iss` character for character. Keycloak derives `iss` from the hostname it was
  reached on, so a token obtained through a different hostname (an internal one, say) fails with
  `401 Invalid access token`.
- Request `openid profile`. If the server sets `oidc.required_scope`, request that scope too.
- After the callback, remove `code` and `state` from the address bar with `history.replaceState`.
  Then return the user to the page they started from. Carry that path in the library's `state`
  rather than in a query parameter of your own.
- The app has no username or password form.

### 2. Send the access token, and only the access token

- Send `Authorization: Bearer <access_token>` on **every** `/api` request, including `GET`s,
  `/api/options`, `/api/browse` and `/api/runs/:id/logs`.
- **Never send the ID token.** Libraries expose both, and the ID token is the easy one to grab by
  mistake. The server rejects it with
  `401 ID tokens are not accepted; send an access token`.
- Never put a token in a URL, query string or path. Browser history, proxies and server logs keep
  URLs.
- API resources must be fetched with `fetch`/XHR. `EventSource`, `WebSocket`, `<img src>`,
  `<a href>` and `window.open` can't attach the header. The API has no streaming endpoints, so
  poll `/logs` with `fetch`. Presigned result URLs are the exception; see section 6.

### 3. Store and refresh tokens carefully

- Keep tokens in memory. `sessionStorage` is acceptable if you need them to survive a reload.
  Never use `localStorage`, and never use cookies you set yourself.
- Never log tokens or include them in error reports. Telemetry tools such as Sentry often capture
  request headers, so scrub `Authorization` there.
- Refresh silently **before** expiry, about 60 s ahead. Keycloak's access tokens last 5 minutes
  by default, so refreshing is routine, not an edge case.
- Make refresh **single-flight**. If several requests are in flight when the token expires, they
  should all wait for one refresh, not each start their own.
- When the refresh token itself expires, after Keycloak's SSO session idle or max timeout, send
  the user through sign-in. Keep their place in the app if you can, and don't throw away unsaved
  form input. A half-filled run form is worth preserving.

### 4. Handle auth failures predictably

Auth errors share one body shape and carry a `WWW-Authenticate` header:

```json
{ "error": "unauthorized", "message": "Token expired" }
```

| Status | `message` | What the UI does |
|---|---|---|
| `401` | `Missing or malformed bearer token` | A UI bug: the header was missing or mangled. Fix the code. At runtime, treat it like an expired token |
| `401` | `Token expired` | Refresh once and retry the request once |
| `401` | `Invalid access token` | Refresh once and retry once. If it fails again, sign in again. If it keeps failing after a fresh sign-in, it's a configuration problem (issuer, audience or keys); show an error rather than looping |
| `401` | `ID tokens are not accepted; send an access token` | A UI bug; see section 2 |
| `403` (`error: "forbidden"`) | `Missing required scope <scope>` | Signing in again won't help unless you request the scope. Show a "not authorized for this application" message |

Rules for handling these errors:
- **Retry at most once per request**, and never loop between sign-in and the API. A `401` that
  survives a fresh token means the server won't accept tokens from this IdP setup at all.
- **Don't show the server's 401 messages to users as a diagnosis.** The server deliberately keeps
  the reason vague. The detail, such as `InvalidAudienceError`, is only in the server log
  (`rejected access token: ...`). Tell users "your session expired" or "sign-in failed", and give
  operators the time of the failure.
- **Don't confuse 401/403 with other 4xx responses.** A `404` (`not_found`) or `409` (`conflict`,
  `config_locked`) is an application error. It isn't a reason to refresh tokens or sign in again.

### 5. Respect CORS constraints

The API allows cross-origin calls only from origins listed in `server.cors_allowed_origins`. It
has no wildcard. Its CORS policy is:

| Allowed | Value |
|---|---|
| Methods | `GET`, `POST`, `PATCH`, `DELETE` |
| Request headers | `Authorization` and `Content-Type` only |
| Credentials (cookies) | Not allowed |
| Preflight cache | 10 minutes |

What this means for the UI:
- **Don't add custom request headers** such as `X-Request-Id` or `X-Client-Version`. The
  preflight rejects them and the request fails before it reaches the server.
- **Don't use `credentials: 'include'`.** The API doesn't allow credentialed CORS, and auth
  doesn't need cookies. The `fetch` default is fine.
- **A CORS failure looks like a network error** (`TypeError: Failed to fetch`, status 0), not
  a `401`. If every call fails that way from a new deployment, the UI's origin is probably
  missing from `cors_allowed_origins`. The origin is the scheme, host and port, with no path.

### 6. Treat presigned download links as short-lived secrets

`GET /api/runs/:id/results` returns each output file with a presigned storage `url` and an
`expiresAt`. The validity defaults to 15 minutes (`storage.presign_ttl_seconds`).
- **Don't attach the bearer token to these URLs.** They point at the object store, not the API,
  and the signature in the query string is the credential. Use them directly: a plain link, or
  `window.open`. The `download` attribute is ignored cross-origin, so expect the browser to decide
  whether to show or save the file.
- **Anyone holding the URL can download the file until it expires.** Don't persist these URLs,
  put them in shareable app links, or log them.
- **Fetch the results again when a link has expired.** Check `expiresAt` before using a link
  rather than letting the user hit a storage error page. Clock skew can make a link expire a
  little early, so leave some margin.

### 7. Sign users out properly

- The API has no sign-out endpoint and no session to end. Sign-out happens entirely between the UI
  and the IdP.
- Clear in-memory and `sessionStorage` tokens. Then do an RP-initiated logout: redirect to the
  IdP's `end_session_endpoint` with `id_token_hint` (the one legitimate use of the ID token) and a
  registered `post_logout_redirect_uri`. Clearing tokens alone leaves the Keycloak SSO session
  alive, and the next sign-in completes silently.
- Access tokens can't be revoked at the API. A token that was copied before sign-out stays valid
  until its `exp`. Keeping token lifetimes short is what limits this.

### 8. Show identity, but don't invent permissions

- Show the signed-in user's name from the ID token or userinfo, for example
  `preferred_username`. Provide a sign-out action.
- For "created by", show `owner.name` and fall back to `owner.subject`. For "My runs", use
  `mine=true` rather than comparing identities in the browser.
- **Every authenticated user may act on every run and config.** Don't hide or disable Stop,
  Abort, Delete or Edit based on ownership, because the server allows them anyway. A UI-only
  restriction gives no protection and confuses users. A confirmation such as "This run was
  started by alice" is fine.
- Any real restriction has to be enforced by the server first. Today that is only the
  all-or-nothing `required_scope`.

## Deployment checklist

| Where | Setting |
|---|---|
| UI `config.json` | `oidc.authority` is exactly the server's `oidc.issuer`. `oidc.clientId` is the public UI client. `oidc.scope` is `openid profile`, plus `required_scope` if set. `apiBaseUrl` is the API's public URL |
| Keycloak, UI client | Client authentication **off** (public). Standard flow **on** with PKCE method `S256`; other flows off. Valid redirect URIs and post-logout redirect URIs set to the UI's URLs. Web origins set to the UI origin, so the browser can call Keycloak's token endpoint |
| Keycloak, UI client | An **Audience** mapper whose *Included Client Audience* is a value in the server's `oidc.audience`, with *Add to access token* on. Without it, every call fails with `401 Invalid access token` (`InvalidAudienceError` in the server log) |
| API values | `config.server.cors_allowed_origins` includes the UI origin. `config.oidc.audience` includes the mapper's audience |
| API values | Each store's `public_endpoint` (`minio.public_endpoint`, `stores.<name>.public_endpoint`; defaults to `endpoint`) is reachable from users' browsers, so presigned links work |

## Quick verification

Run these from the browser's devtools on the UI origin:

```js
// Should be 401 with WWW-Authenticate: Bearer error="invalid_token".
await fetch(`${apiBaseUrl}/api/options`).then(r => r.status)

// Should be 200 with a real access token.
await fetch(`${apiBaseUrl}/api/options`, { headers: { authorization: `Bearer ${accessToken}` } }).then(r => r.status)
```

- If the second call returns `401`, decode the token and compare `iss` and `aud` with the server
  config.
- If either call throws instead of returning a status, it's CORS (section 5).
