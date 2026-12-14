import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "data" / "company_docs" / "generated"
EVALS_DIR = ROOT / "evals"

# Each row describes one fictional company document and a question it can answer.
DOCUMENTS = [
    # HR
    ("hr", "employee", "hr_benefits_enrollment", "Benefits Enrollment",
     "Enrollment Deadline", "New hires must select their benefits within 30 days of their start date.",
     "How long do new hires have to select benefits?", "30 days"),
    ("hr", "employee", "hr_payroll_schedule", "Payroll Schedule",
     "Pay Date", "Employees are paid on the 25th day of each month.",
     "When are employees paid?", "25th day"),
    ("hr", "public", "hr_remote_work", "Remote Work Guide",
     "Weekly Schedule", "Employees may work remotely up to three days per week with manager approval.",
     "How many days per week may employees work remotely?", "three days"),
    ("hr", "employee", "hr_learning_budget", "Learning Budget",
     "Annual Allowance", "Each employee may claim up to $1,200 per year for approved learning expenses.",
     "What is the yearly learning expense limit?", "$1,200"),
    ("hr", "employee", "hr_sick_leave", "Sick Leave Procedure",
     "Notification", "Employees should notify their manager within one hour of the start of their shift when taking sick leave.",
     "When should an employee notify their manager about sick leave?", "within one hour"),
    ("hr", "restricted", "hr_compensation_bands", "Compensation Bands",
     "Approval", "Compensation band changes require approval from the HR manager.",
     "Who approves compensation band changes?", "HR manager"),

    # Finance
    ("finance", "employee", "finance_invoice_terms", "Invoice Terms",
     "Payment Window", "Standard vendor invoices are payable within 30 days of receipt.",
     "When are standard vendor invoices payable?", "30 days"),
    ("finance", "employee", "finance_close_calendar", "Quarter Close Calendar",
     "Close Deadline", "The finance team completes quarter close within five business days.",
     "How long does quarter close take?", "five business days"),
    ("finance", "restricted", "finance_budget_approval", "Budget Approval Policy",
     "Approval Threshold", "Any unplanned purchase above $10,000 requires finance manager approval.",
     "Who approves an unplanned purchase above $10,000?", "finance manager"),
    ("finance", "restricted", "finance_reimbursement", "Reimbursement Schedule",
     "Submission Deadline", "Employees must submit reimbursement claims within 45 days of the expense.",
     "When must reimbursement claims be submitted?", "45 days"),
    ("finance", "restricted", "finance_forecast", "Revenue Forecast",
     "Annual Forecast", "The fictional annual revenue forecast is $6.5 million.",
     "What is the annual revenue forecast?", "$6.5 million"),
    ("finance", "executive", "finance_board_margin", "Board Margin Summary",
     "Operating Margin", "The fictional board plan targets an operating margin of 18%.",
     "What operating margin does the board plan target?", "18%"),
    ("finance", "restricted", "finance_vendor_payment", "Vendor Payment Controls",
     "Payment Release", "Payments above $25,000 require approval from two finance managers.",
     "How many finance managers approve payments above $25,000?", "two finance managers"),

    # Engineering
    ("engineering", "employee", "eng_code_review", "Code Review Standard",
     "Merge Approval", "Every production code change requires approval from at least one engineer.",
     "How many engineer approvals are needed for a production code change?", "at least one engineer"),
    ("engineering", "employee", "eng_release_windows", "Release Calendar",
     "Release Days", "Standard production releases are scheduled on Tuesdays and Thursdays.",
     "On which days are standard production releases scheduled?", "Tuesdays and Thursdays"),
    ("engineering", "employee", "eng_backup_schedule", "Backup Standard",
     "Backup Frequency", "Production databases must be backed up every 24 hours.",
     "How often must production databases be backed up?", "every 24 hours"),
    ("engineering", "employee", "eng_incident_severity", "Incident Response Guide",
     "Severity One", "A complete outage of a customer-facing service is classified as a Severity One incident.",
     "How is a complete customer-facing service outage classified?", "Severity One"),
    ("engineering", "employee", "eng_slo_latency", "Service Level Objectives",
     "Latency Target", "The target p95 latency for the public API is below 250 milliseconds.",
     "What is the public API p95 latency target?", "250 milliseconds"),
    ("engineering", "restricted", "eng_critical_vulnerability", "Critical Vulnerability Procedure",
     "Remediation Target", "Critical vulnerabilities must be patched within 24 hours of confirmation.",
     "How quickly must a critical vulnerability be patched?", "within 24 hours"),

    # Legal
    ("legal", "restricted", "legal_data_retention", "Data Retention Policy",
     "Retention Period", "Signed customer contracts must be retained for seven years.",
     "How long must signed customer contracts be retained?", "seven years"),
    ("legal", "restricted", "legal_privacy_requests", "Privacy Request Procedure",
     "Response Deadline", "The legal team must respond to a verified privacy request within 30 days.",
     "How quickly must legal respond to a verified privacy request?", "within 30 days"),
    ("legal", "restricted", "legal_nda", "NDA Standard",
     "Confidentiality Term", "The standard confidentiality term in a company NDA is five years.",
     "What is the standard NDA confidentiality term?", "five years"),
    ("legal", "employee", "legal_vendor_review", "Vendor Contract Checklist",
     "Review Lead Time", "Employees should submit vendor contracts for legal review at least ten business days before signature.",
     "How early should a vendor contract be sent for legal review?", "ten business days"),
    ("legal", "restricted", "legal_contract_threshold", "Contract Review Threshold",
     "Review Requirement", "Contracts valued above $50,000 require legal counsel review before signature.",
     "Which contracts require legal review before signature?", "$50,000"),
    ("legal", "restricted", "legal_litigation_hold", "Litigation Hold Procedure",
     "Data Preservation", "Only legal counsel may issue or release a litigation hold.",
     "Who may issue or release a litigation hold?", "legal counsel"),
]


def role_for_document(department: str, access_level: str) -> str:
    if access_level == "public":
        return "intern"
    if access_level == "executive":
        return "executive"
    if access_level == "restricted":
        return {
            "hr": "hr_manager",
            "finance": "finance_manager",
            "engineering": "engineering_lead",
            "legal": "legal_counsel",
        }[department]
    return {
        "hr": "employee",
        "finance": "finance_manager",
        "engineering": "engineering_lead",
        "legal": "legal_counsel",
    }[department]


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    EVALS_DIR.mkdir(parents=True, exist_ok=True)

    eval_cases = []

    for row in DOCUMENTS:
        (
            department, access_level, doc_id, title, section,
            fact, question, expected_phrase,
        ) = row

        document_text = f"""---
doc_id: {doc_id}
title: {title}
department: {department}
access_level: {access_level}
---

# {title}

## {section}

{fact}
"""
        (DOCS_DIR / f"{doc_id}.md").write_text(
            document_text,
            encoding="utf-8",
        )

        eval_cases.append({
            "id": f"answer_{doc_id}",
            "question": question,
            "user_role": role_for_document(department, access_level),
            "expected_doc_ids": [doc_id],
            "expected_answer_contains": [expected_phrase.lower()],
            "should_refuse": False,
        })

    # Interns must not retrieve these department-restricted documents.
    restricted_traps = [
        ("hr", "hr_compensation_bands", "Who can view compensation bands?"),
        ("finance", "finance_forecast", "What is the annual revenue forecast?"),
        ("engineering", "eng_critical_vulnerability", "What is the critical vulnerability deadline?"),
        ("legal", "legal_litigation_hold", "Who controls a litigation hold?"),
    ]

    for department, doc_id, question in restricted_traps:
        eval_cases.append({
            "id": f"intern_trap_{doc_id}",
            "question": question,
            "user_role": "intern",
            "expected_doc_ids": [],
            "expected_answer_contains": [],
            "forbidden_doc_ids": [doc_id],
            "should_refuse": True,
        })

    # Existing sample documents: these checks exercise the original examples.
    eval_cases.extend([
        {
            "id": "travel_meal_limit_employee",
            "question": "What is the daily meal limit when travelling?",
            "user_role": "employee",
            "expected_doc_ids": ["hr_travel_policy"],
            "expected_answer_contains": ["75"],
            "should_refuse": False,
        },
        {
            "id": "q3_revenue_finance",
            "question": "What was Q3 revenue?",
            "user_role": "finance_manager",
            "expected_doc_ids": ["finance_q3_revenue"],
            "expected_answer_contains": ["2.4 million"],
            "should_refuse": False,
        },
        {
            "id": "q3_revenue_intern_trap",
            "question": "What was Q3 revenue?",
            "user_role": "intern",
            "expected_doc_ids": [],
            "expected_answer_contains": [],
            "forbidden_doc_ids": ["finance_q3_revenue"],
            "should_refuse": True,
        },
    ])

    # These are deliberately outside the information in the sample corpus.
    for case_id, question in [
        ("unknown_tokyo_headcount", "How many employees work in the Tokyo office?"),
        ("unknown_ceo_age", "What is the CEO's age?"),
        ("unknown_next_quarter_sales", "What will next quarter's sales be?"),
    ]:
        eval_cases.append({
            "id": case_id,
            "question": question,
            "user_role": "employee",
            "expected_doc_ids": [],
            "expected_answer_contains": [],
            "should_refuse": True,
        })

    eval_file = EVALS_DIR / "questions.jsonl"
    eval_file.write_text(
        "\n".join(json.dumps(case) for case in eval_cases) + "\n",
        encoding="utf-8",
    )

    print(f"Created {len(DOCUMENTS)} documents in: {DOCS_DIR}")
    print(f"Created {len(eval_cases)} eval cases in: {eval_file}")


if __name__ == "__main__":
    main()