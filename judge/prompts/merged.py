"""통합 프롬프트. 통합 실험은 이 파일만 고친다.

프롬프트를 바꿀 때는 해당 칸을 새 Prompt로 바꾸고 버전 이름을 올린다. 예시는 judge/README.md에 있다.
"""

from judge.prompts.starter import starter_prompts

PROMPTS = starter_prompts("merged")
