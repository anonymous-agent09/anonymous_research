import re
from collections import defaultdict

def parse_context_to_map(context: str) -> dict:
    """
    Parse context string and return a map:
    {identifier: paragraph_text}

    Handles:
    - [DESC0001], [TI001], [AB001], etc.
    - Patent Number: EP3247179B1
    - Patent Number: US10329535B2
    - Standalone identifiers like WP45567A3
    """
    if not context:
        return None
    context_map = defaultdict(list)

    lines = context.split("\n")

    for line in lines:
        line = line.strip()

        if not line:
            continue

        # -----------------------------
        # Case 1: [IDENTIFIER]
        # -----------------------------
        bracket_match = re.match(r"\[([A-Z0-9]+)\]\s*(.*)", line)

        if bracket_match:
            identifier = bracket_match.group(1)
            text = bracket_match.group(2).strip()

            context_map[identifier].append(text)
            continue

        # -----------------------------
        # Case 2: Patent Number:
        # -----------------------------
        patent_match = re.match(
            r"Patent Number:\s*([A-Z0-9]+)\s*::?\s*Content:\s*(.*)",
            line
        )

        if patent_match:
            identifier = patent_match.group(1)
            text = patent_match.group(2).strip()

            context_map[identifier].append(text)
            continue

        # -----------------------------
        # Case 3: Standalone patent id
        # -----------------------------
        standalone_match = re.match(
            r"^([A-Z]{2,}\d+[A-Z0-9]*)\s+(.*)",
            line
        )

        if standalone_match:
            identifier = standalone_match.group(1)
            text = standalone_match.group(2).strip()

            context_map[identifier].append(text)

    # Join multiple paragraphs
    return {
        k: " ".join(v)
        for k, v in context_map.items()
    }

if __name__ == "__main__":
    context = (
        """
        Patent Number: EP3247179B1 :: Content: It is generally proven that low temperature plasma...
[TI001] Atmospheric-pressure plasma jet
[AB001] A plasma jet apparatus for performing plasma processing of an article includes...
[DESC0001] The present invention is related to a plasma processing apparatus...
[DESC0005] A proximal end is defined between the central electrode and the electrode housing...
[CLM0001] Atmospheric pressure cold plasma jet device comprising...
Patent Number: US10329535B2 :: Content: A method for treating cancer stem cells...
[WP45567A3] The present invention is related to a plasma processing apparatus...
        """
    )
    print(parse_context_to_map(context))