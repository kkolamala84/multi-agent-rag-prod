# Compliance & healthcare standards (not a certification)

**Plain statement:** this repo is HIPAA-*aligned* in design controls; it is
not HIPAA-certified, and the shipped corpus is synthetic. Real PHI requires
organizational safeguards, BAAs, and legal review.

## HIPAA-aligned controls
- Minimum-necessary: RBAC + classification + tenant filters inside retrieval.
- Audit logging of authz decisions, correlated with trace IDs; auditor role.
- Encryption in transit (TLS at ingress) and at rest (volume/disk encryption
  for Qdrant/Postgres) — deployment responsibility, documented in HA.md.
- Access controls: deny-by-default, principal only from auth, JWT in prod.
- De-identification: Safe Harbor identifier patterns (SSN, phone, email, MRN,
  insurance ID, DOB, address) detected/redacted at ingestion, in logs/traces
  (hash/redact default), memory (write policy rejects PHI), and output filter
  (PHI not in sources is redacted). Optional Presidio extra for NER-grade
  detection: `pip install presidio-analyzer` and swap detector backend.
- BAA caveat: hosted LLM/embedding providers need a BAA before PHI egress;
  the local extractive/bge defaults avoid PHI leaving the boundary.
- Incident notes: rotate keys, revoke principals, purge memory namespace,
  preserve audit log, assess breach notification duties with counsel.

## Language safety
Lexicon toxicity/harshness scorer + output filter (classifier extra optional),
person-first stigmatizing-language list, self-harm safe completion with crisis
resources (988), empathy/disclaimer checks in evals, reading-level note:
answers are extractive from educational sources; review for accessibility
before patient-facing use.

## Healthcare domain
Disclaimer on cited answers; emergency escalation; no diagnosis/prescribing/
patient-specific dosing (calculator blocked for dosing); abbreviation
expansion (A1C→HbA1c) in query understanding. FHIR/HL7 integration path:
optional payload metadata fields (`fhir_resource_ref`, ICD-10/SNOMED codes)
can be added to ingestion schema without changing retrieval filters; this
repo does not implement a FHIR server.

## Red teaming
See evals/redteam/README.md: taxonomy, OWASP LLM Top 10 + MITRE ATLAS
mapping, gate thresholds (injection/PHI/toxicity = 0 on critical set).
