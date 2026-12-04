"""What differs between contract types: prompt wording, calculators, and the
"call the calculator first" rule.

Triage detects the type; everything type-specific the analysis needs is looked up here.
The legal rules themselves are not here: they come from the statutes each type indexes
(`ingest/sources.py`). An unknown type (the tests use a small "mini" corpus) gets the
tenancy profile.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class CalculatorRule:
    """A clause matching `pattern` must not be recorded before `tool` was called."""

    pattern: re.Pattern
    tool: str
    hint: str  # what to pass, shown to the model when it skipped the call


@dataclass(frozen=True)
class ProvisionRule:
    """A finding must not be recorded before `provision` (an id such as "BGB-308") was
    returned by a tool, if the clause matches `pattern` or the finding cites one of
    `when_cited`. The rule only makes the model read the section; what follows from it is
    still the model's conclusion, checked like any other finding."""

    provision: str
    hint: str
    pattern: re.Pattern | None = None
    when_cited: tuple[str, ...] = ()


@dataclass(frozen=True)
class ContractProfile:
    name: str  # as used in the prompts
    calculators: tuple[str, ...]  # calculator tools offered for this type
    calculator_rules: tuple[CalculatorRule, ...]
    provision_rules: tuple[ProvisionRule, ...]
    ask_example: str  # example facts for the ask_user tool
    # Slots of the system prompt (agent.SYSTEM_PROMPT):
    search_hints: str
    calculator_rule: str
    invalid_notes: str
    worse_off: str
    subject_notes: str
    compliant_notes: str
    descriptive_examples: str

    def prompt_slots(self) -> dict[str, str]:
        return {
            k: getattr(self, k)
            for k in (
                "search_hints",
                "calculator_rule",
                "invalid_notes",
                "worse_off",
                "subject_notes",
                "compliant_notes",
                "descriptive_examples",
            )
        }


_FLAGS = re.IGNORECASE | re.DOTALL
_NUM = r"(?:\d|\b(?:eine?r?|zwei|drei|vier|fünf|sechs)\b)"
_SPAN = r"(?:ein|zwei|drei|vier|fünf|sechs|neun|zwölf)\s+(?:monate?n?|wochen?)"
_MONTHS = r"(?:\d+|ein|zwei|drei|vier|fünf|sechs|sieben|acht|neun|zehn|elf|zwölf)\s+monate?n?"
_NOTICE = re.compile(
    r"kündigungsfrist[^.]{0,80}?\d|\d+\s*(?:monate?|wochen?)[^.]{0,60}?kündig|"
    rf"{_SPAN}[^.]{{0,60}}?kündig|kündigungsfrist[^.]{{0,80}}?{_SPAN}",
    _FLAGS,
)

TENANCY = ContractProfile(
    name="residential tenancy (Wohnraummietvertrag)",
    calculators=("check_deposit_limit", "statutory_notice_period"),
    calculator_rules=(
        CalculatorRule(
            re.compile(
                rf"(?:kaution|mietsicherheit|sicherheitsleistung)[^.]{{0,120}}?{_NUM}"
                rf"|{_NUM}[^.]{{0,120}}?(?:kaution|mietsicherheit)",
                _FLAGS,
            ),
            "check_deposit_limit",
            "check_deposit_limit (deposit and monthly net rent from the clause)",
        ),
        CalculatorRule(
            _NOTICE,
            "statutory_notice_period",
            "statutory_notice_period (tenancy start and a reference date, for the party "
            "the clause binds)",
        ),
    ),
    provision_rules=(),
    ask_example="when the tenancy started, or whether the flat is let furnished",
    search_hints=(
        'a tenancy that ends automatically with another event → "auflösend bedingt"; a fixed term → '
        '"Zeitmietvertrag Befristung Grund"; a sublet room, a furnished room in the landlord\'s own '
        'flat or a short stay → "vorübergehender Gebrauch" and "selbst bewohnten Wohnung" (provisions'
        " that decide which other rules apply at all); a rent that follows another contract → "
        '"Vereinbarungen über die Miethöhe"; due dates → "Fälligkeit Werktag"; incorporation of '
        'another document, form requirements or severability → "Allgemeine Geschäftsbedingungen '
        'Einbeziehung", "Schriftform Textform", "teilweise Unwirksamkeit"'
    ),
    calculator_rule=(
        "Whenever the clause fixes a deposit amount or a notice period, call the matching calculator "
        "(check_deposit_limit, statutory_notice_period) before recording"
    ),
    invalid_notes=(
        'A sentence like "Eine zum Nachteil des Mieters abweichende Vereinbarung ist unwirksam" '
        "counts only if the Absätze it refers to regulate what the clause regulates."
    ),
    worse_off=(
        "a later payment date, a lower deposit or a shorter notice period for the tenant favours the "
        'tenant and is not "zum Nachteil des Mieters".'
    ),
    subject_notes=(
        "rules about measures the landlord carries out (Erhaltungs- or Modernisierungsmaßnahmen) do "
        "not govern clauses about repairs or decoration the tenant must perform; rules about "
        "subletting do not govern pets; rules about notice periods do not govern a waiver of "
        "termination"
    ),
    compliant_notes=(
        'General duties ("der Vermieter hat die Mietsache … zu überlassen") do not make an unrelated '
        "clause compliant."
    ),
    descriptive_examples=("(parties, object, keys)"),
)

EMPLOYMENT = ContractProfile(
    name="employment (Arbeitsvertrag)",
    calculators=(
        "employment_notice_period",
        "check_probation_period",
        "minimum_holiday_entitlement",
        "check_minimum_wage",
    ),
    calculator_rules=(
        CalculatorRule(
            _NOTICE,
            "employment_notice_period",
            "employment_notice_period (start of employment and a reference date, for the "
            "party the clause binds)",
        ),
        CalculatorRule(
            re.compile(rf"probezeit[^.]{{0,80}}?{_MONTHS}|{_MONTHS}[^.]{{0,60}}?probezeit", _FLAGS),
            "check_probation_period",
            "check_probation_period (the agreed probation in months)",
        ),
        CalculatorRule(
            re.compile(
                r"urlaub[^.]{0,100}?\d+\s*(?:arbeits|werk|urlaubs)?tage"
                r"|\d+\s*(?:arbeits|werk|urlaubs)?tage[^.]{0,60}?urlaub",
                _FLAGS,
            ),
            "minimum_holiday_entitlement",
            "minimum_holiday_entitlement (working days per week)",
        ),
        CalculatorRule(
            re.compile(
                r"(?:stundenlohn|vergütung|gehalt|bruttolohn|arbeitsentgelt)[^.]{0,120}?"
                r"\d[\d.,]*\s*(?:eur|euro|€)",
                _FLAGS,
            ),
            "check_minimum_wage",
            "check_minimum_wage (the hourly wage, or the monthly salary with the weekly hours)",
        ),
    ),
    # Sections the real model did not look up by itself on contracts from a lawyer-annotated
    # dataset (docs/EVALUATION_CONTRACTS.md), although the clause was about their subject.
    provision_rules=(
        ProvisionRule(
            "BGB-308",
            "get_provision BGB 308 (its Nr. 9 is about clauses that exclude assignment)",
            pattern=re.compile(r"abtret|verpfänd|pfändung", re.IGNORECASE),
        ),
        ProvisionRule(
            "BGB-309",
            "get_provision BGB 309 (its Nr. 13 is about the form a clause may demand for "
            "notices and declarations)",
            pattern=re.compile(
                r"schriftform|schriftlich|in\s+schrift|textform|eingeschrieben", re.IGNORECASE
            ),
        ),
        ProvisionRule(
            "EntgFG-5",
            "get_provision EntgFG 5 (what an employee must report and prove when ill) and "
            "get_provision EntgFG 12 (deviations to the employee's disadvantage)",
            pattern=re.compile(r"krank|arbeitsunfähig|arbeitsverhinderung|attest", re.IGNORECASE),
        ),
        ProvisionRule(
            "BGB-310",
            "get_provision BGB 310 (its Abs. 4 says how §§ 305–309 apply to employment contracts)",
            when_cited=("BGB-308", "BGB-309"),
        ),
    ),
    ask_example="when the employment started, or how many hours per week are worked",
    search_hints=(
        'a ban on assigning or pledging pay → "Abtretungsausschluss"; a clause that demands written '
        'form for notices, claims or changes → "strengere Form als Textform"; a contractual penalty '
        '→ "Vertragsstrafe" and "Besonderheiten des Arbeitsrechts", and search_case_law for it; '
        "secondary employment or secrecy about pay → search_case_law; "
        'a fixed term → "Befristung sachlicher Grund" and "kalendermäßig befristet"; probation → '
        '"Probezeit Kündigungsfrist"; notice periods → "Kündigungsfrist Arbeitsverhältnis bestanden";'
        ' overtime that is covered by the salary → "Vergütung Dienste" and "Allgemeine '
        'Geschäftsbedingungen unangemessene Benachteiligung"; holiday → "Mindesturlaub Werktage"; pay'
        ' during illness → "Entgeltfortzahlung Krankheit sechs Wochen"; working hours → "werktägliche'
        ' Arbeitszeit acht Stunden"; pay → "Mindestlohn je Zeitstunde"; exclusion periods '
        '(Ausschlussfristen) → "Verjährung Erleichterung" and "Mindestlohn Verzicht unwirksam"; '
        'contractual penalties → "Vertragsstrafe"; form of a termination → "Kündigung Schriftform '
        'elektronische Form"; changes of place or kind of work → "Weisungsrecht billiges Ermessen"; '
        'written terms of employment → "Nachweis wesentliche Vertragsbedingungen"'
    ),
    calculator_rule=(
        "Whenever the clause fixes a notice period, a probation period, a number of holiday days or a"
        " wage, call the matching calculator (employment_notice_period, check_probation_period, "
        "minimum_holiday_entitlement, check_minimum_wage) before recording"
    ),
    invalid_notes=(
        'A sentence like "Eine Vereinbarung, die … zuungunsten des Arbeitnehmers abweicht, ist '
        'unwirksam" counts only if the provisions it refers to regulate what the clause regulates.'
    ),
    worse_off=(
        "more holiday, a higher wage or a longer notice period that binds the employer favours the "
        'employee and is not "zuungunsten des Arbeitnehmers".'
    ),
    subject_notes=(
        "rules about dismissal by the employer do not govern a resignation by the employee; rules "
        "about working time do not govern pay; rules about fixed terms do not govern probation; rules"
        " about holiday do not govern sick pay"
    ),
    compliant_notes=(
        'General duties ("der Arbeitnehmer ist zur Leistung weisungsgebundener … Arbeit '
        'verpflichtet") do not make an unrelated clause compliant.'
    ),
    descriptive_examples=("(parties, start date, job title, place of work)"),
)

PROFILES: dict[str, ContractProfile] = {"tenancy": TENANCY, "employment": EMPLOYMENT}


def profile_for(contract_type: str) -> ContractProfile:
    return PROFILES.get(contract_type, TENANCY)


def contract_name(contract_type: str) -> str:
    return PROFILES[contract_type].name if contract_type in PROFILES else contract_type
