"""
Date calculator tool.
Handles date arithmetic, day-of-week queries, and time-until calculations.
Always uses the actual current date — solves the LLM date knowledge problem.
"""
from datetime import datetime, date, timedelta
from typing import Optional
import calendar


def calculate_date(operation: str, date_input: Optional[str] = None,
                   date_input_2: Optional[str] = None,
                   days_offset: Optional[int] = None) -> dict:
    """
    Perform date calculations.

    Operations:
        today           → returns today's date and day of week
        day_of_week     → returns what day of the week a date falls on
        days_between    → calculates days between two dates
        add_days        → adds N days to a date
        days_until      → days until a future date
        days_since      → days since a past date
    """
    print(f"\n  [Tool executing] calculate_date("
          f"operation='{operation}', "
          f"date_input='{date_input}', "
          f"date_input_2='{date_input_2}', "
          f"days_offset={days_offset})")

    today = date.today()
    today_str = today.strftime("%A, %B %d, %Y")

    try:
        # ── today ────────────────────────────────────────
        if operation == "today":
            week_number = today.isocalendar()[1]
            days_in_month = calendar.monthrange(today.year, today.month)[1]
            day_of_year = today.timetuple().tm_yday

            result = {
                "success": True,
                "operation": "today",
                "date": today_str,
                "iso_date": today.isoformat(),
                "day_of_week": today.strftime("%A"),
                "week_number": week_number,
                "day_of_year": day_of_year,
                "days_remaining_in_month": days_in_month - today.day,
                "days_remaining_in_year": 365 - day_of_year
            }

        # ── day_of_week ──────────────────────────────────
        elif operation == "day_of_week":
            if not date_input:
                return {
                    "success": False,
                    "error": "date_input required for day_of_week operation"
                }

            parsed = _parse_date(date_input)
            result = {
                "success": True,
                "operation": "day_of_week",
                "date": parsed.strftime("%B %d, %Y"),
                "day_of_week": parsed.strftime("%A"),
                "is_weekend": parsed.weekday() >= 5,
                "is_weekday": parsed.weekday() < 5
            }

        # ── days_between ─────────────────────────────────
        elif operation == "days_between":
            if not date_input or not date_input_2:
                return {
                    "success": False,
                    "error": "Both date_input and date_input_2 required"
                }

            date1 = _parse_date(date_input)
            date2 = _parse_date(date_input_2)
            delta = abs((date2 - date1).days)
            weeks, remaining_days = divmod(delta, 7)

            result = {
                "success": True,
                "operation": "days_between",
                "from_date": date1.strftime("%B %d, %Y"),
                "to_date": date2.strftime("%B %d, %Y"),
                "total_days": delta,
                "weeks": weeks,
                "remaining_days": remaining_days,
                "total_weeks_decimal": round(delta / 7, 1)
            }

        # ── add_days ─────────────────────────────────────
        elif operation == "add_days":
            if days_offset is None:
                return {
                    "success": False,
                    "error": "days_offset required for add_days operation"
                }

            base = _parse_date(date_input) if date_input else today
            result_date = base + timedelta(days=days_offset)

            result = {
                "success": True,
                "operation": "add_days",
                "base_date": base.strftime("%B %d, %Y"),
                "days_added": days_offset,
                "result_date": result_date.strftime("%B %d, %Y"),
                "result_day_of_week": result_date.strftime("%A"),
                "result_iso": result_date.isoformat()
            }

        # ── days_until ───────────────────────────────────
        elif operation == "days_until":
            if not date_input:
                return {
                    "success": False,
                    "error": "date_input required for days_until"
                }

            target = _parse_date(date_input)
            delta = (target - today).days

            if delta < 0:
                return {
                    "success": False,
                    "error": f"{target.strftime('%B %d, %Y')} is in the past. "
                             f"Use days_since instead."
                }

            weeks, remaining_days = divmod(delta, 7)

            result = {
                "success": True,
                "operation": "days_until",
                "target_date": target.strftime("%B %d, %Y"),
                "target_day": target.strftime("%A"),
                "days_until": delta,
                "weeks": weeks,
                "remaining_days": remaining_days,
                "today": today_str
            }

        # ── days_since ───────────────────────────────────
        elif operation == "days_since":
            if not date_input:
                return {
                    "success": False,
                    "error": "date_input required for days_since"
                }

            past = _parse_date(date_input)
            delta = (today - past).days

            if delta < 0:
                return {
                    "success": False,
                    "error": f"{past.strftime('%B %d, %Y')} is in the future. "
                             f"Use days_until instead."
                }

            years = delta // 365
            weeks, remaining_days = divmod(delta % 365, 7)

            result = {
                "success": True,
                "operation": "days_since",
                "past_date": past.strftime("%B %d, %Y"),
                "days_since": delta,
                "years": years,
                "weeks_remainder": weeks,
                "days_remainder": remaining_days,
                "today": today_str
            }

        else:
            return {
                "success": False,
                "error": f"Unknown operation: '{operation}'. "
                         f"Valid operations: today, day_of_week, days_between, "
                         f"add_days, days_until, days_since"
            }

        print(f"  [Tool result] {operation} completed successfully")
        return result

    except ValueError as e:
        return {
            "success": False,
            "error": f"Date parsing error: {str(e)}. "
                     f"Use format YYYY-MM-DD (e.g. 2026-06-15)"
        }
    except Exception as e:
        return {
            "success": False,
            "error": f"Unexpected error: {str(e)}",
            "error_type": type(e).__name__
        }


def _parse_date(date_str: str) -> date:
    """
    Parse a date string in multiple formats.
    Tries common formats before raising ValueError.
    """
    formats = [
        "%Y-%m-%d",     # 2026-06-15
        "%d/%m/%Y",     # 15/06/2026
        "%m/%d/%Y",     # 06/15/2026
        "%B %d, %Y",    # June 15, 2026
        "%b %d, %Y",    # Jun 15, 2026
        "%d %B %Y",     # 15 June 2026
    ]

    for fmt in formats:
        try:
            return datetime.strptime(date_str.strip(), fmt).date()
        except ValueError:
            continue

    raise ValueError(
        f"Could not parse '{date_str}'. "
        f"Use format YYYY-MM-DD (e.g. 2026-06-15)"
    )


# ── Tool definition ──────────────────────────────────────

DATE_CALCULATOR_TOOL = {
    "name": "calculate_date",
    "description": (
        "Perform date and time calculations using the actual current date. "
        "Use this for: finding out today's date, calculating days between dates, "
        "finding what day of the week a date falls on, adding or subtracting "
        "days from a date, calculating how many days until a future event, "
        "or how many days since a past event. "
        "Always use this tool for date questions — never guess the current date "
        "from training data, as it will be wrong."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "operation": {
                "type": "string",
                "enum": [
                    "today",
                    "day_of_week",
                    "days_between",
                    "add_days",
                    "days_until",
                    "days_since"
                ],
                "description": (
                    "The date operation to perform. "
                    "today: get current date. "
                    "day_of_week: what day is a specific date. "
                    "days_between: count days between two dates. "
                    "add_days: add N days to a date. "
                    "days_until: days remaining until a future date. "
                    "days_since: days elapsed since a past date."
                )
            },
            "date_input": {
                "type": "string",
                "description": (
                    "Primary date in YYYY-MM-DD format. "
                    "Required for all operations except 'today'. "
                    "Example: '2026-06-15'"
                )
            },
            "date_input_2": {
                "type": "string",
                "description": (
                    "Secondary date in YYYY-MM-DD format. "
                    "Required only for 'days_between' operation."
                )
            },
            "days_offset": {
                "type": "integer",
                "description": (
                    "Number of days to add (positive) or subtract (negative). "
                    "Required only for 'add_days' operation."
                )
            }
        },
        "required": ["operation"]
    }
}


# ── Standalone test ──────────────────────────────────────

if __name__ == "__main__":
    tests = [
        {"operation": "today"},
        {"operation": "day_of_week", "date_input": "2026-07-04"},
        {"operation": "days_between",
         "date_input": "2026-01-01",
         "date_input_2": "2026-12-31"},
        {"operation": "add_days", "days_offset": 30},
        {"operation": "days_until", "date_input": "2026-12-25"},
        {"operation": "days_since", "date_input": "2024-01-01"},
        {"operation": "days_until", "date_input": "2020-01-01"},  # past date error
        {"operation": "invalid_op"},  # unknown operation error
    ]

    for test in tests:
        result = calculate_date(**test)
        print(f"\n{test}")
        print(f"→ success={result['success']}")
        if result['success']:
            print(f"→ {result}")
        else:
            print(f"→ ERROR: {result['error']}")