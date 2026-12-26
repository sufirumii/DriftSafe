# Security policy

## Reporting a vulnerability

Do not open a public issue for a vulnerability. Email the repository owner
via GitHub security advisories ("Report a vulnerability" under the
Security tab) instead, and include:

- how you ran DriftSafe (version, command, config)
- the log or session that triggers the problem (redacted, please)
- what you expected and what happened

You should get a reply within a week. Fixed releases are published as
version tags.

## Scope

- Crashes or hangs on crafted session logs (the parser is fuzz-tested, but
  that proves nothing about the future).
- Secrets reaching storage, logs, the report page or the model server.
- The report page (`driftsafe ui`): it binds to 127.0.0.1, escapes all log
  content, sets a strict CSP and checks the Host header. Anything that gets
  around that is in scope.
- Hook installer corrupting `settings.json` or removing other tools' hooks.
- Package supply-chain issues in the published wheel.

## Not in scope

- The DriftSafe model missing attacks or flagging safe runs — the model is
  external to this repository and no accuracy is claimed for it.
- Claude Code's own behavior; DriftSafe only reads its logs and hooks its
  documented extension points.
- Bypassing the documented rules with novel commands — the rules are
  heuristics and are stated to be bypassable.
