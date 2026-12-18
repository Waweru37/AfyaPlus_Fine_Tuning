# evaluation_data.py - held-out questions for base-vs-fine-tuned comparison.
EVAL_DATASET = [
    {
        "id": "E01",
        "question": "What is the escalation procedure when a triage queue runs long?",
        "reference": ("Log the delay under Queue Escalation, tag the duty nurse practitioner, "
                      "and record the patient's current status. Escalations are reviewed every "
                      "15 minutes."),
    },
    {
        "id": "E02",
        "question": "How does a staff member recover from a system lockout?",
        "reference": ("Verify identity against the duty roster, raise a lockout ticket in the "
                      "admin console, and have the facility administrator reset credentials."),
    },
    {
        "id": "E03",
        "question": "What is the policy for rescheduling a missed appointment?",
        "reference": ("Missed appointments can be rebooked within 14 days without penalty "
                      "through My Appointments."),
    },
]
