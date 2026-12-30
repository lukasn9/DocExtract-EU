"""Canonical regulatory field taxonomy for GDPR, AI Act, and EU/NL compliance."""

from __future__ import annotations

FIELD_TAXONOMY: dict[str, str] = {
    "dpia_required_trigger": (
        "Condition or processing activity triggering a Data Protection Impact Assessment."
    ),
    "lawful_basis": (
        "Legal basis for processing personal data (consent, contract, legal obligation, etc.)."
    ),
    "special_category_condition": (
        "Condition or derogation permitting processing of special category personal data."
    ),
    "consent_requirement": (
        "Validity condition, withdrawal rule, or form requirement for data subject consent."
    ),
    "data_subject_right": (
        "Individual right (access, erasure, rectification, portability, objection, restriction)."
    ),
    "controller_obligation": (
        "Governance, accountability, security, or transparency duty on a data controller."
    ),
    "processor_obligation": (
        "Contractual, instruction-following, or security duty on a data processor."
    ),
    "dpo_requirement": (
        "Trigger, qualification, independence, or task requirement for a Data Protection Officer."
    ),
    "breach_notification_deadline": (
        "Deadline and trigger for notifying authorities or individuals of a data breach."
    ),
    "cross_border_transfer_mechanism": (
        "Adequacy, SCC, BCR, or derogation governing transfers outside the EEA."
    ),
    "retention_period": (
        "Storage limitation rule, statutory retention duration, or deletion trigger."
    ),
    "child_data_rule": "Age threshold, parental consent, or safeguard applying to minors.",
    "automated_decision_rule": (
        "Restriction, safeguard, or explanation right for profiling or automated decisions."
    ),
    "ai_risk_category": "Classification of an AI system under statutory risk tiers.",
    "prohibited_ai_practice": "AI practice explicitly banned by law.",
    "high_risk_obligation": (
        "Compliance obligation on providers, deployers, importers, or distributors of high-risk AI."
    ),
    "high_risk_use_case": "Domain or Annex III use case designated as high-risk AI.",
    "gpai_obligation": (
        "Obligation specific to general-purpose AI models, including systemic-risk models."
    ),
    "transparency_obligation": (
        "Disclosure, labelling, or user-information duty for AI or synthetic content."
    ),
    "human_oversight_requirement": (
        "Requirement enabling natural persons to monitor, intervene in, or override AI outputs."
    ),
    "risk_management_requirement": (
        "Continuous risk identification, evaluation, and mitigation process requirement."
    ),
    "data_governance_requirement": (
        "Quality, bias, representativeness, or lineage requirement for training and test data."
    ),
    "technical_documentation_requirement": (
        "Required technical files, logging, or record-keeping artefacts."
    ),
    "conformity_assessment_route": (
        "Internal or third-party conformity assessment procedure before market placement."
    ),
    "post_market_monitoring": (
        "Ongoing monitoring, logging, or performance review obligation after deployment."
    ),
    "incident_reporting_deadline": (
        "Deadline and trigger for reporting serious AI or security incidents to authorities."
    ),
    "penalty_cap": (
        "Maximum administrative fine or sanction ceiling (amount and/or turnover percentage)."
    ),
    "supervisory_authority": (
        "Competent regulator, national DPA, AI Office, or board tasked with enforcement."
    ),
    "enforcement_deadline": (
        "Entry-into-force, applicability, transposition, or compliance deadline date."
    ),
    "scope_or_exemption": "Material or territorial scope boundary, carve-out, or exemption.",
}


def is_valid_field_name(name: str) -> bool:
    """Return True when name is part of the canonical field taxonomy."""
    return name in FIELD_TAXONOMY


def render_taxonomy_prompt() -> str:
    """Format the canonical field taxonomy as a compact bullet list for prompts."""
    lines = [f"- {name}: {desc}" for name, desc in FIELD_TAXONOMY.items()]
    return "\n".join(lines)
