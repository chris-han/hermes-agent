"""Typed, authority-free platform public data Work envelope."""
import re

WORK_KIND = "platform_public_data_refresh.v1"
_ID = re.compile(r"[A-Za-z0-9_.:-]{1,128}")


def _id(value):
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError("PLATFORM_PUBLIC_DATA_ID_REQUIRED")
    return value


def validate_work(work):
    if (not isinstance(work, dict) or set(work) != {"kind", "pipeline_id", "generation"}
            or work["kind"] != WORK_KIND or type(work["generation"]) is not int or work["generation"] < 1):
        raise ValueError("EXACT_PUBLIC_PIPELINE_WORK_REQUIRED")
    _id(work["pipeline_id"])
    return work


def validate_series_recurrence(recurrence, *, platform=False):
    """Only a previously authorized platform series may have no terminal count."""
    if (not isinstance(recurrence, dict) or set(recurrence) != {"interval_seconds", "times", "timezone"}
            or type(recurrence["interval_seconds"]) is not int or not 60 <= recurrence["interval_seconds"] <= 31536000
            or recurrence["timezone"] != "UTC"):
        raise ValueError("recurrence requires UTC interval_seconds 60..31536000")
    times = recurrence["times"]
    if platform:
        if times is not None:
            raise ValueError("admitted platform series requires ongoing recurrence")
    elif type(times) is not int or not 2 <= times <= 100:
        raise ValueError("ordinary recurrence requires times 2..100")


def retain_occurrence(schedule, child):
    """Root projection is bounded; the original Work rows remain history owners."""
    ordinal = schedule.get("occurrence_count", len(schedule["occurrences"])) + 1
    schedule["occurrences"].append(child)
    if "occurrence_count" in schedule:
        schedule["occurrence_count"] = ordinal
        schedule["occurrences"] = schedule["occurrences"][-100:]
    return ordinal
