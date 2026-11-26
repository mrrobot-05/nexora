# Security policy

## Supported versions

| Version | Supported |
| --- | --- |
| `0.1.x` (current default branch) | Yes |
| Earlier pre-release commits | No |

Security fixes land on the default branch. Backports to other supported branches
are handled case by case where applicable.

## Reporting a vulnerability privately

Please **do not** open a public issue for a vulnerability. Use GitHub's
**Security → Report a vulnerability** (GitHub's private advisory form)
on this repository, which creates a private security advisory visible only to
maintainers. If that is unavailable, ask a maintainer for a private channel
before disclosing details. Include the affected version/commit, reproduction
steps, impact and any suggested mitigation. You should receive an acknowledgement
within a few days; we will coordinate a fix and disclosure with you.

## Threat model

Nexora accepts **untrusted documents**: uploaded text is treated strictly as
data, never as instructions, and the validation layer screens prompt-injection
patterns before answers are returned. Nonetheless, retrieval-augmented systems
cannot guarantee that every adversarial instruction embedded in a document is
neutralised, and the v1 design has **no authentication, authorization or
multi-tenancy**. The API and UI are intended for a single user on a local
machine or a trusted private network only: **do not expose Nexora v1 to the
public internet** or to users who must be kept separate from one another. Do
not upload documents you are not authorised to process; retrieved passages may
be echoed back in answers and stored in traces.

## Secrets policy

- Never commit API keys, `.env` files, tokens or credentials. Only `.env.example`
  (blank values) belongs in version control.
- Keep provider keys in your local `.env` or inject them as environment variables
  (see `docker-compose.yml`). Keys are redacted in `Settings.redacted()`, logs and
  evaluation reports.
- Use free-tier or user-supplied keys only; see the "no paid API" constraint in
  `CONTRIBUTING.md`.
- If a key is accidentally exposed, revoke/rotate it with the provider immediately
  and report the incident privately using the process above.
