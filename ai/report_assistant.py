"""Optional AI-written report sections. Output is always labelled as AI-generated."""
from __future__ import annotations

from .explanation_engine import run_task

AI_LABEL = "[AI-generated draft – produced by Claude from the simulation output; verify before use]"


def draft_discussion(context: dict, model=None):
    r = run_task("Research discussion draft", context, "Write the Discussion section for the technical report.",
                 model=model)
    if r.ok:
        return f"{AI_LABEL}\n\n{r.text}", None
    return None, r.error
