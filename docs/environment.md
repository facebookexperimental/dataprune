# Environment variables

Every environment variable the product reads, and how each one
resolves. A blank env value means unset everywhere below.

Adapter options resolve flag → environment → config block →
connection profile. So an env var loses to `--adapter-option`, and
wins over the config block and the profile.

## Store

| Variable | Sets | Precedence |
|---|---|---|
| `DATAPRUNE_STORE` | The store file (like `store.path`) | `--store` → `DATAPRUNE_STORE` → `store.path` → per-command default |
| `DATAPRUNE_STORE_BUSY_TIMEOUT` | The lock wait, in seconds (like `store.busy_timeout_seconds`) | Env → config → 30 s |

## Adapter options

### Snowflake

| Variable | Adapter option |
|---|---|
| `SNOWFLAKE_ACCOUNT` | `account` |
| `SNOWFLAKE_USER` | `user` |
| `SNOWFLAKE_PASSWORD` | `password` (secret; never printed) |
| `SNOWFLAKE_AUTHENTICATOR` | `authenticator` |
| `SNOWFLAKE_OAUTH_REDIRECT_URI` | `oauth_redirect_uri` |
| `SNOWFLAKE_EXTERNAL_BROWSER_TIMEOUT` | `external_browser_timeout` |
| `SNOWFLAKE_WAREHOUSE` | `warehouse` |
| `SNOWFLAKE_ROLE` | `role` |
| `SNOWFLAKE_DATABASE` | `database` |
| `SNOWFLAKE_SCHEMA` | `schema` |
| `SNOWFLAKE_LOGIN_TIMEOUT` | `login_timeout` |
| `SNOWFLAKE_NETWORK_TIMEOUT` | `network_timeout` |
| `SNOWFLAKE_STATEMENT_TIMEOUT` | `statement_timeout` |
| `SNOWFLAKE_MAX_CONCURRENCY` | `max_concurrency` |
| `SNOWFLAKE_DEFAULT_CONNECTION_NAME` | `connection` (names the profile) |
| `SNOWFLAKE_CONNECTIONS` | The whole `connections.toml` content, as a TOML string |

### Databricks

The Databricks SDK never reads these variables or the profile
file: DataPrune parses the file with the SDK's file rules and reads
the variables itself, then hands the SDK the resolved values (with
`profile` and `config_file` blanked).

| Variable | Adapter option |
|---|---|
| `DATABRICKS_SERVER_HOSTNAME` | `server_hostname` |
| `DATABRICKS_HTTP_PATH` | `http_path` |
| `DATABRICKS_AUTH_TYPE` | `auth` |
| `DATABRICKS_TOKEN` | `token` (secret; never printed) |
| `DATABRICKS_CLIENT_ID` | `client_id` (secret; never printed) |
| `DATABRICKS_CLIENT_SECRET` | `client_secret` (secret; never printed) |
| `DATABRICKS_OAUTH_SCOPES` | `oauth_scopes` |
| `DATABRICKS_CATALOG` | `catalog` |
| `DATABRICKS_SCHEMA` | `schema` |
| `DATABRICKS_CONFIG_FILE` | The `.databrickscfg` path (default `~/.databrickscfg`) |
| `DATABRICKS_CONFIG_PROFILE` | `connection` (names the profile) |
| `DATABRICKS_STATEMENT_TIMEOUT` | `statement_timeout` |
| `DATABRICKS_CONNECT_TIMEOUT` | `connect_timeout` |

## Other variables

| Variable | Sets | Notes |
|---|---|---|
| `DATAPRUNE_ACTOR` | The decision actor | `--actor` → `DATAPRUNE_ACTOR` → OS login → `unknown` |
| `DATAPRUNE_DEBUG` | Traceback output for unexpected errors | `1`, `true`, `yes`, or `on` (case-insensitive) prints the traceback after the one-line error; the exit code stays 1 |
| (named by `notification.webhook_url_env`) | The webhook URL (Slack/GChat) | The notifier reads the named variable; a failed send never prints any part of the URL |
| `SSH_CONNECTION`, `SSH_TTY` | Browser-login detection (Databricks) | When set, the session has no local browser, so the browser login refuses |
| `DISPLAY`, `WAYLAND_DISPLAY` | Browser-login detection (Databricks) | On Linux, when neither is set, the session is headless, so the browser login refuses |
| `SSL_CERT_FILE`, `SSL_CERT_DIR` | TLS validation (Databricks) | The CA bundle file must exist and be loadable; `SSL_CERT_DIR` is a path-separator-separated list of CA directories, at least one of which must be a directory |
| `HTTP_PROXY`, `HTTPS_PROXY`, `NO_PROXY`, `http_proxy`, `https_proxy`, `no_proxy` | Proxy routing (Databricks TLS preflight) | Read through urllib: when an HTTPS proxy applies to the host, the TLS preflight is skipped (the connector talks to the proxy, not the host) |
| `REQUESTS_CA_BUNDLE`, `CURL_CA_BUNDLE` | The CA bundle the SDK's fetches use | In that order |
| `CI`, `CONTINUOUS_INTEGRATION`, `GITHUB_ACTIONS`, `GITLAB_CI`, `CIRCLECI`, `BUILDKITE`, `TEAMCITY_VERSION`, `JENKINS_URL` | CI detection (Databricks) | When any is set (to anything but `""`, `"0"`, or `"false"`), the session is not interactive, so the browser login refuses |

## Inspecting the effective configuration

`dataprune config show` prints every effective setting with its
source: flag, environment variable, config file, connection
profile, or default. For adapter options it prints the origin
alone, with the value as `****`, except for the options whose spec
marks the value showable: the profile name, the auth method,
closed-vocabulary scopes, behavior toggles, and plain timeout and
concurrency numbers. Every account, person, host, workspace, path,
and credential-holder name masks, and the notification action URL
base masks too. Notifier settings follow the same
rule: a value prints only when that type's options model marks it
showable, and a secret never prints. Still printed: the store path,
with the home directory as `~`;
profile file locations; the webhook env var name; and the shown
adapter values. The `~` form is for human
text only: JSON output keeps raw paths, and a leading `~/` on
input expands to the home directory. A path naming another
user's home is refused. Error lines print paths home-relative
too.

```
dataprune config show [--config PATH] [--adapter NAME] [--adapter-option K=V ...] [--format text|json]
```

Use `--format json` for machine-readable output: `adapter`,
`config_source` (the config file, or `null` for the built-in
defaults), and `sections`, each with a `name` and its `settings`.
A setting carries `key`, `value` (masked as `****` where the text
output masks it, and `null` for no value), `source` (`flag`, `env`,
`config`, `profile`, `default`, or `unset`), `source_detail`, and
`secret`. The command is read-only: it opens no store and connects
to no adapter.
