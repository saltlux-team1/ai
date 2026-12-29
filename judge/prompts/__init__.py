"""조 이름 → 프롬프트 묶음."""

from judge.prompts import merged, team1, team2
from judge.runner import PromptSet

PROMPT_SETS: dict[str, PromptSet] = {
    "team1": team1.PROMPTS,
    "team2": team2.PROMPTS,
    "merged": merged.PROMPTS,
}
