"""Calculators: deterministic checks of figures, each with its statutory basis.

The model must not compute periods, multiples or wages itself. A calculator fetches the
provision it relies on from the index, so its result is citable like a search result.
The figures are read from that provision's text where the statute states them (wage,
holiday days, probation limit, notice steps). If the text no longer has the expected
shape, the calculator returns an error instead of a number from memory.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .tools import ToolContext

_WORDS = {
    w: n
    for n, w in enumerate(
        [
            "ein",
            "zwei",
            "drei",
            "vier",
            "fünf",
            "sechs",
            "sieben",
            "acht",
            "neun",
            "zehn",
            "elf",
            "zwölf",
        ],
        start=1,
    )
}
_WORDS.update({"einen": 1, "eine": 1})
_MONTHS = {
    m: n
    for n, m in enumerate(
        [
            "Januar",
            "Februar",
            "März",
            "April",
            "Mai",
            "Juni",
            "Juli",
            "August",
            "September",
            "Oktober",
            "November",
            "Dezember",
        ],
        start=1,
    )
}


def _number(word: str) -> int | None:
    return int(word) if word.isdigit() else _WORDS.get(word.lower())


def _basis(ctx: ToolContext, law: str, section: str) -> dict:
    """Fetch the provision a calculator relies on, so the result stays citable."""
    p = ctx.retriever.get(law, section)
    if p is None:
        return {"error": f"{law} § {section} is not indexed; result cannot be grounded."}
    ctx.remember(p)
    return {"basis_id": p.id, "basis_citation": p.citation, "basis_text": p.text}


def _changed(basis: dict) -> dict:
    return {
        "error": f"the text of {basis['basis_citation']} does not have the expected wording; "
        "read it with get_provision and reason from the text",
        **basis,
    }


def _parse_date(s: str) -> date:
    s = s.strip()
    for fmt in ("%Y-%m-%d", "%d.%m.%Y", "%d.%m.%y"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"unrecognised date: {s!r} (use YYYY-MM-DD or DD.MM.YYYY)")


# --------------------------------------------------------------------------- tenancy
def check_deposit_limit(ctx: ToolContext, deposit_eur: float, monthly_net_rent_eur: float) -> dict:
    """Compare a deposit with the statutory cap (three net cold rents, § 551 Abs. 1 BGB)."""
    basis = _basis(ctx, "BGB", "551")
    if "error" in basis:
        return basis
    ctx.calculators_called.add("check_deposit_limit")
    deposit, rent = float(deposit_eur), float(monthly_net_rent_eur)
    if rent <= 0:
        return {"error": "monthly_net_rent_eur must be positive"}
    multiple = deposit / rent
    return {
        "deposit_eur": deposit,
        "monthly_net_rent_eur": rent,
        "deposit_in_monthly_rents": round(multiple, 2),
        "statutory_max_eur": round(3 * rent, 2),
        "within_limit": multiple <= 3.0 + 1e-9,
        "excess_eur": round(max(0.0, deposit - 3 * rent), 2),
        **basis,
    }


def statutory_notice_period(
    ctx: ToolContext, tenancy_start: str, reference_date: str, party: str
) -> dict:
    """Statutory ordinary notice period for residential tenancies (§ 573c Abs. 1 BGB).

    Tenant: always three months. Landlord: three months, plus three after five
    years and again after eight years of the tenancy — nine months at most.
    """
    basis = _basis(ctx, "BGB", "573c")
    if "error" in basis:
        return basis
    ctx.calculators_called.add("statutory_notice_period")
    try:
        start, ref = _parse_date(tenancy_start), _parse_date(reference_date)
    except ValueError as exc:
        return {"error": str(exc)}
    years = (ref - start).days / 365.25
    party_n = party.strip().lower()
    if party_n in ("tenant", "mieter", "mieterin"):
        months = 3
    elif party_n in ("landlord", "vermieter", "vermieterin"):
        months = 3 + (3 if years >= 5 else 0) + (3 if years >= 8 else 0)
    else:
        return {"error": "party must be 'tenant' or 'landlord'"}
    return {
        "party": party_n,
        "tenancy_duration_years": round(years, 2),
        "statutory_notice_months": months,
        "rule": "notice by the third working day of a month to the end of the month after next "
        "(= 3 months); landlord +3 months after 5 and after 8 years",
        **basis,
    }


# --------------------------------------------------------------------------- employment
_NOTICE_STEP = re.compile(r"(\w+) Jahre bestanden hat, (\w+) Monate?")
_PROBATION_MAX = re.compile(r"Probezeit, längstens für die Dauer von (\w+) Monaten")


def employment_notice_period(
    ctx: ToolContext,
    employment_start: str,
    reference_date: str,
    party: str,
    in_probation: bool = False,
) -> dict:
    """Statutory notice period of an employment relationship (§ 622 BGB).

    The steps by length of service (Abs. 2) are read from the provision's text."""
    basis = _basis(ctx, "BGB", "622")
    if "error" in basis:
        return basis
    ctx.calculators_called.add("employment_notice_period")
    try:
        start, ref = _parse_date(employment_start), _parse_date(reference_date)
    except ValueError as exc:
        return {"error": str(exc)}
    text = basis["basis_text"]
    steps = [(_number(y), _number(m)) for y, m in _NOTICE_STEP.findall(text)]
    if not steps or None in sum(steps, ()) or "vier Wochen zum Fünfzehnten" not in text:
        return _changed(basis)
    years = (ref - start).days / 365.25
    party_n = party.strip().lower()
    if party_n not in ("employee", "employer"):
        return {"error": "party must be 'employee' or 'employer'"}
    months = max((m for y, m in steps if years >= y), default=0) if party_n == "employer" else 0
    if in_probation:
        period = "two weeks (Abs. 3: only during an agreed probation of at most six months)"
    elif months:
        period = f"{months} month(s) to the end of a calendar month (Abs. 2)"
    else:
        period = "four weeks to the 15th or to the end of a calendar month (Abs. 1)"
    return {
        "party": party_n,
        "employment_duration_years": round(years, 2),
        "statutory_notice_period": period,
        "statutory_notice_months": months,
        "rule": "Abs. 2 lengthens the period only for a termination by the employer; a "
        "collective agreement may deviate (Abs. 4)",
        **basis,
    }


def check_probation_period(ctx: ToolContext, probation_months: float) -> dict:
    """Compare an agreed probation with the longest one § 622 Abs. 3 BGB allows."""
    basis = _basis(ctx, "BGB", "622")
    if "error" in basis:
        return basis
    ctx.calculators_called.add("check_probation_period")
    found = _PROBATION_MAX.search(basis["basis_text"])
    limit = _number(found.group(1)) if found else None
    if limit is None:
        return _changed(basis)
    return {
        "probation_months": float(probation_months),
        "statutory_max_months": limit,
        "within_limit": float(probation_months) <= limit,
        "rule": "the shortened two-week notice period applies only during an agreed probation "
        f"of at most {limit} months",
        **basis,
    }


def minimum_holiday_entitlement(
    ctx: ToolContext, working_days_per_week: float, agreed_days: float | None = None
) -> dict:
    """Statutory minimum holiday (§ 3 BUrlG), converted to the employee's working week."""
    basis = _basis(ctx, "BUrlG", "3")
    if "error" in basis:
        return basis
    ctx.calculators_called.add("minimum_holiday_entitlement")
    found = re.search(r"mindestens (\d+) Werktage", basis["basis_text"])
    week = float(working_days_per_week)
    if not found:
        return _changed(basis)
    if not 0 < week <= 6:
        return {"error": "working_days_per_week must be between 1 and 6"}
    minimum = int(found.group(1)) * week / 6  # Werktage: a six-day week (§ 3 Abs. 2)
    out = {
        "working_days_per_week": week,
        "statutory_minimum_days": round(minimum, 1),
        "rule": f"{found.group(1)} Werktage on a six-day week, converted to the days worked",
        **basis,
    }
    if agreed_days is not None:
        out["agreed_days"] = float(agreed_days)
        out["meets_minimum"] = float(agreed_days) >= minimum - 1e-9
    return out


# "ab dem 1. Oktober 2022 brutto 12 Euro" (MiLoG), "ab 1. Januar 2026 | 13,90 Euro" (MiLoV)
_WAGE = re.compile(r"ab (?:dem )?(\d{1,2})\. (\w+) (\d{4})\W+(?:brutto )?(\d+(?:,\d+)?) Euro")


def check_minimum_wage(
    ctx: ToolContext,
    reference_date: str,
    hourly_gross_eur: float | None = None,
    monthly_gross_eur: float | None = None,
    weekly_hours: float | None = None,
) -> dict:
    """Compare a wage with the statutory minimum wage on a given date.

    The amounts and their start dates are read from § 1 MiLoG and from the adjustment
    regulations (MiLoV4 § 1, MiLoV5 § 1); the latest one that applies on the date counts."""
    try:
        ref = _parse_date(reference_date)
    except ValueError as exc:
        return {"error": str(exc)}
    rates = []  # (valid from, amount, basis)
    for law in ("MiLoG", "MiLoV4", "MiLoV5"):
        basis = _basis(ctx, law, "1")
        if "error" in basis:
            continue
        for day, month, year, amount in _WAGE.findall(basis["basis_text"]):
            if month in _MONTHS:
                since = date(int(year), _MONTHS[month], int(day))
                rates.append((since, float(amount.replace(",", ".")), basis))
    valid = [r for r in rates if r[0] <= ref]
    if not valid:
        return {"error": "no minimum wage rate for that date found in the indexed texts"}
    ctx.calculators_called.add("check_minimum_wage")
    since, minimum, basis = max(valid, key=lambda r: r[0])
    if hourly_gross_eur is not None:
        hourly = float(hourly_gross_eur)
    elif monthly_gross_eur is not None and weekly_hours:
        hourly = float(monthly_gross_eur) * 3 / 13 / float(weekly_hours)  # 13 weeks per quarter
    else:
        return {"error": "give hourly_gross_eur, or monthly_gross_eur together with weekly_hours"}
    return {
        "reference_date": ref.isoformat(),
        "hourly_gross_eur": round(hourly, 2),
        "minimum_wage_eur": minimum,
        "minimum_wage_since": since.isoformat(),
        "meets_minimum": hourly >= minimum - 1e-9,
        "note": "later rates stated in the texts: "
        + (", ".join(f"{a} from {d.isoformat()}" for d, a, _ in rates if d > ref) or "none"),
        **basis,
    }
