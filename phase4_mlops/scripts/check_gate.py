import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.llm_inference import summarise, validate_output


def main() -> int:
    cfg_path = Path("config/settings.json")
    prompt_path = Path("prompts/system_prompt.txt")
    if not cfg_path.exists() or not prompt_path.exists():
        print("GATE FAIL: missing config or prompt file")
        return 1

    out = summarise()
    validate_output(out)
    print("GATE PASS:", json.dumps({"evidence_fields": out["evidence_fields"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())