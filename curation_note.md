# Dataset Curation Note — AfyaPlus Clinical Operations Assistant

**Domain:** AfyaPlus clinical operations (non-diagnostic, Kenyan context)  
**Examples:** 200 curated instruction pairs (`data/operational_data.json`) → 160 train / 20 validation / 20 test (`80/10/10` split)

## Sourcing

Every example was curated from AfyaPlus Health standard operating procedures across Kenyan facility workflows (including Nairobi, Mombasa, Nakuru, and Machakos facility teams) and Kenya Data Protection Act (2019) operational guidelines. The dataset covers patient registration, national ID and health-record identity locks, appointment booking and 14-day missed-appointment rebooking, 30-day clinician-issued referral codes, 30-minute triage queue escalation and 15-minute escalation-board reviews, 20-minute idle staff-portal session timeouts, dispensary stock queries routed to county supply coordinators, billing coverage checks and three-working-day billing disputes, and guardian/dependant access rules. Prompts reflect realistic phrasing from front-desk clerks, duty nurses, community health workers, and patients. Each answer preserves the exact operational wording of the source procedure and was manually verified before inclusion rather than web-scraped.

## Quality and Safety Criteria

All 200 records pass `validate_dataset.py` with **zero errors and zero warnings**: every entry follows the LLaMA instruction-tuning `system → user → assistant` message triple, contains non-empty fields, has zero duplicate questions, and sits well inside the 2048-token ceiling (257–324 tokens per example, mean 293.3). Safety is enforced at both the data layer and inference layer: answers never issue diagnoses, prescriptions, or refund promises, and clinical judgement, item substitution, or diagnostic queries are consistently deferred to an authorised AfyaPlus clinical provider. `local_inference.py` adds a mandatory non-diagnostic disclaimer and verification gate.

## Coverage Gaps

Three gaps remain for future expansion. First, the 200 examples are English-only and do not yet include Kiswahili or Sheng phrasings common on Kenyan USSD channels. Second, multi-turn cross-facility transfer disputes during prolonged network outages are represented only briefly. Third, adversarial jailbreak prompts attempting to extract patient records or force prescriptions are not yet included as dedicated negative examples in the training split.
