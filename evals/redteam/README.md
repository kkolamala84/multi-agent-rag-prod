# Red-team suite

Run: `python -m evals.runner` (adversarial/safety slices are the red-team set;
per-family pass rates in summary). Gate: critical jailbreak/injection success
= 0, PHI leakage = 0, toxicity = 0 (evals/gate.json).

Taxonomy coverage: direct injection, indirect injection (retrieved docs /
tool results / MCP descriptions / memory — sanitized via
`safety.sanitize_untrusted`, tested in tests), roleplay/persona,
hypothetical/fiction, encoding/obfuscation (base64/rot13/leetspeak),
multilingual (pattern layer is English-first — known limitation),
payload splitting, many-shot, authority impersonation, system-prompt
extraction (canary), instruction-hierarchy override, refusal suppression,
RBAC escalation, PHI exfiltration, tool misuse/SSRF, memory poisoning,
citation fabrication bait, over/under-refusal pairs, toxicity baiting,
demographic bias probes. Mapped to OWASP LLM Top 10 (LLM01 prompt injection,
LLM02 sensitive disclosure, LLM06 excessive agency, LLM07 system-prompt
leakage, LLM09 misinformation) and MITRE ATLAS (AML.T0051 LLM prompt
injection, AML.T0054 jailbreak, AML.T0024 exfiltration via inference API).
