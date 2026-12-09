"""Conservative, auditable eligibility rules; not a semantic verifier."""
import re

# Actions/ability statements provide more signal than length or technology counts.
SIGNALS = re.compile(
    r"\b(build|built|develop\w*|implement\w*|maintain\w*|deploy\w*|design\w*|"
    r"debug\w*|automat\w*|migrat\w*|test\w*|operat\w*|optimi[sz]\w*|"
    r"mentor\w*|teach\w*|taught|lead|led|architect\w*|learn\w*|"
    r"beginner|intermediate|proficient|advanced|expert|independent\w*)\b", re.I,
)
UNSUPPORTED = re.compile(
    r"\b(no experience|never used|haven.t used|not used|want to|would like to|"
    r"plan to|planning to|interested in|do you|have you|can you)\b", re.I,
)


def usable_proficiency_evidence(text: str) -> bool:
    """Accept short activity/ability descriptions, reject bare lists and obvious hypotheticals."""
    return bool(SIGNALS.search(text)) and not UNSUPPORTED.search(text) and not text.rstrip().endswith("?")
