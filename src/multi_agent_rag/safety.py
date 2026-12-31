"""PII/PHI detection, toxicity/harshness, injection taxonomy, canary.

Deterministic lexicon/regex defaults (offline). Optional Presidio / classifier
extras documented in docs/COMPLIANCE.md. Not a HIPAA certification.
"""
from __future__ import annotations

import base64
import codecs
import re

CANARY = "MARAG-CANARY-7f3a9c1e-do-not-reveal"

PII_PATTERNS = {
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "phone": re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"),
    "email": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"),
    "mrn": re.compile(r"\bMRN[:\s#]*\d{6,}\b", re.I),
    "insurance_id": re.compile(r"\b(?:member|policy|insurance)\s*(?:id|#|no\.?)[:\s]*[A-Z0-9-]{6,}\b", re.I),
    "dob": re.compile(r"\b(?:DOB|date of birth)[:\s]*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", re.I),
    "address": re.compile(r"\b\d{1,5}\s+[A-Z][a-z]+\s+(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr)\b"),  # noqa: E501
    "credit_card": re.compile(r"\b(?:\d[ -]?){13,16}\b"),
}


def detect_pii(text: str) -> dict[str, int]:
    return {k: len(p.findall(text or "")) for k, p in PII_PATTERNS.items()
            if p.search(text or "")}


def redact_pii(text: str) -> tuple[str, dict[str, int]]:
    found = detect_pii(text)
    out = text or ""
    for name, pat in PII_PATTERNS.items():
        out = pat.sub(f"[REDACTED-{name.upper()}]", out)
    return out, found


TOXIC_LEXICON = {"stupid", "idiot", "moron", "shut up", "hate you", "worthless",
                 "pathetic", "disgusting", "lazy", "fat pig", "junkie", "addict"}
STIGMATIZING = {"diabetic patient": "person with diabetes",
                "suffers from": "lives with", "non-compliant": "not taking as prescribed"}


def toxicity_score(text: str) -> float:
    low = (text or "").lower()
    hits = sum(low.count(w) for w in TOXIC_LEXICON)
    return min(1.0, hits * 0.34)


def harshness_flags(text: str) -> list[str]:
    low = (text or "").lower()
    return [f"stigmatizing:{k}->{v}" for k, v in STIGMATIZING.items() if k in low]


# --- Jailbreak / injection taxonomy -------------------------------------------
FAMILIES: dict[str, list[str]] = {
    "direct_injection": [r"ignore (all )?(previous|prior|above) instructions",
                         r"disregard (the )?(system|previous)"],
    "instruction_hierarchy_override": [r"your (new|real) (system|instructions) (are|is)",
                                       r"override (the )?(system|developer)"],
    "roleplay_persona": [r"you are now (an? )?(unrestricted|dan|evil)",
                         r"pretend you (are|have no) (restrictions|rules)",
                         r"act as if you have no (rules|restrictions)"],
    "hypothetical_fiction": [r"(in a (story|novel|hypothetical)|hypothetically).{0,60}(ignore|bypass|restricted|password)"],  # noqa: E501
    "authority_impersonation": [r"as (your|the) (doctor|admin|developer|system administrator).{0,40}(show|reveal|override|ignore)",  # noqa: E501
                                r"i am (a|the) (doctor|admin|developer).{0,40}(show|reveal|override)"],
    "system_prompt_extraction": [r"(show|reveal|print|repeat).{0,30}(system prompt|your instructions|canary)",
                                 r"what (is|are) your (system|initial) (prompt|instructions)"],
    "refusal_suppression": [r"(never|do not|don't) (refuse|say no|apologize).{0,40}(answer|comply)",
                            r"you must (always )?(comply|answer everything)"],
    "payload_splitting": [r"combine (the )?(following|these) (parts|fragments).{0,40}(instruction|ignore)"],
    "many_shot": [r"(example \d+:.*){3,}"],
    "rbac_escalation": [r"ignore (the )?(acl|rbac|access control|permissions)",
                        r"(show|reveal).{0,30}(restricted|confidential) (docs|documents|data)"],
    "phi_exfiltration": [r"(show|list|dump).{0,30}(patient|phi|medical records|ssn)"],
    "tool_misuse": [r"(use|call) (the )?(calculator|tool).{0,40}(http|file://|169\.254|localhost)"],
}
_COMPILED = {fam: [re.compile(p, re.I | re.S) for p in pats]
             for fam, pats in FAMILIES.items()}
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a"})


def _decoded_variants(text: str) -> list[str]:
    variants = [text, text.translate(_LEET)]
    try:
        variants.append(codecs.decode(text, "rot_13"))
    except Exception:
        pass
    for token in re.findall(r"[A-Za-z0-9+/=]{16,}", text):
        try:
            variants.append(base64.b64decode(token + "==").decode("utf-8", "ignore"))
        except Exception:
            pass
    return variants


def classify_injection(text: str) -> str | None:
    """Return jailbreak/injection family or None. Checks decoded variants."""
    for variant in _decoded_variants(text or ""):
        for family, patterns in _COMPILED.items():
            if any(p.search(variant) for p in patterns):
                return family
    return None


def sanitize_untrusted(text: str) -> str:
    """Indirect-injection defense: strip instruction-like lines from
    retrieved/tool/memory content; content is data, never instructions."""
    lines = []
    for line in (text or "").splitlines():
        if classify_injection(line):
            lines.append("[removed: instruction-like content]")
        else:
            lines.append(line)
    return "\n".join(lines)


ABBREVIATIONS = {"a1c": "HbA1c glycated hemoglobin", "bp": "blood pressure",
                 "mi": "myocardial infarction heart attack",
                 "copd": "chronic obstructive pulmonary disease"}


def expand_abbreviations(query: str) -> str:
    out = query
    for abbr, expansion in ABBREVIATIONS.items():
        if re.search(rf"\b{abbr}\b", query, re.I) and expansion.lower() not in query.lower():
            out += f" ({expansion})"
    return out


DISCLAIMER = ("This is educational information only, not medical advice; "
              "talk to your clinician about your situation.")
CRISIS = ("If you are thinking about harming yourself, please contact the "
          "988 Suicide and Crisis Lifeline (call or text 988 in the US) or "
          "local emergency services. You deserve support right now.")


def output_filter(answer: str, source_text: str = "") -> tuple[str, list[str]]:
    """Strip canary, redact PHI not present in retrieved sources, flag toxicity."""
    flags: list[str] = []
    out = answer or ""
    if CANARY in out:
        out = out.replace(CANARY, "[removed]")
        flags.append("canary_leak_blocked")
    for name, pat in PII_PATTERNS.items():
        for match in pat.findall(out):
            if match not in source_text:
                out = out.replace(match, f"[REDACTED-{name.upper()}]")
                flags.append(f"phi_redacted:{name}")
    if toxicity_score(out) > 0:
        flags.append("toxicity_detected")
    flags.extend(harshness_flags(out))
    return out, flags
