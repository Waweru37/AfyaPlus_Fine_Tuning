# Dataset Curation Note — AfyaPlus Clinical Operations Assistant

**Domain:** AfyaPlus clinical operations (non-diagnostic, Kenyan context)
**Examples:** 200 curated instruction pairs → 160/20/20 train/val/test split

## Sourcing

Every example was written from the AfyaPlus standard operating procedures used by
community health workers and facility staff: the referral policy (the mandatory
14-day persistent-cough referral and the 15-minute Queue Escalation review),
appointment and rebooking rules, the system-lockout recovery procedure (identity
verification against the duty roster, admin-initiated credential reset), the
billing-dispute workflow, dependant management, and the Kenya Data Protection Act
(2019) access rules. Questions were phrased as a real patient, caregiver, or staff
member would ask them over USSD, the mobile app, or the web portal, and each
answer was written to mirror the exact operational wording of the source SOP. No
text was scraped from the web and none was generated without manual review; each
pair was checked by hand against the source procedure before inclusion.

## Quality and safety criteria

All 200 examples pass the validator with **zero errors and zero warnings**: each is
a correctly ordered `system → user → assistant` message triple, has non-empty
content, sits well inside the 2048-token ceiling, and shares no duplicate question.
Answers stay strictly operational — no diagnoses, no prescriptions, no binding
clinical judgements — and every high-risk question (red-flag symptoms, prescribing,
diagnosis authority) is answered by deferring to a licensed clinical provider. The
system prompt and inference-time verification gate additionally enforce a
non-diagnostic disclaimer and route emergencies to clinical staff.

## Coverage gaps

Coverage is intentionally broad across referral, appointments, credentials,
billing, dependants, triage, privacy, and general service questions, but three gaps
remain. First, the set does not yet cover scripted Kiswahili or code-switched
(Sheng) phrasings, which real USSD users produce. Second, rare administrative edge
cases — cross-county record transfers under dispute, or bulk clinic rescheduling
during system outages — are thin. Third, there is no negative-example set of
deliberately out-of-scope or adversarial prompts used to test refusal behaviour.
Closing these gaps is the next curation priority before wider deployment.