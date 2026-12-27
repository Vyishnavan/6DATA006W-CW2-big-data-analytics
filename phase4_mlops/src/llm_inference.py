import json
import os
from pathlib import Path

from openai import AzureOpenAI, BadRequestError

SAMPLE_ODD_RECORDS = [
    {"product_id": "P-1001", "category": "Smartphones", "brand": "BrandA", "price": 699.0, "satisfaction": 4, "purchase_intent": 1},
    {"product_id": "P-1001", "category": "Smartphones", "brand": "BrandA", "price": 699.0, "satisfaction": 5, "purchase_intent": 1},
    {"product_id": "P-1001", "category": "Smartphones", "brand": "BrandA", "price": 679.0, "satisfaction": 2, "purchase_intent": 0},
    {"product_id": "P-1001", "category": "Smartphones", "brand": "BrandA", "price": 699.0, "satisfaction": 3, "purchase_intent": 0},
    {"product_id": "P-1001", "category": "Smartphones", "brand": "BrandA", "price": 699.0, "satisfaction": 4, "purchase_intent": 1},
    {"product_id": "P-1001", "category": "Smartphones", "brand": "BrandA", "price": 689.0, "satisfaction": 1, "purchase_intent": 0},
    {"product_id": "P-1001", "category": "Smartphones", "brand": "BrandA", "price": 699.0, "satisfaction": 5, "purchase_intent": 1},
    {"product_id": "P-1001", "category": "Smartphones", "brand": "BrandA", "price": 699.0, "satisfaction": 3, "purchase_intent": 1},
    {"product_id": "P-1001", "category": "Smartphones", "brand": "BrandA", "price": 699.0, "satisfaction": 2, "purchase_intent": 0},
    {"product_id": "P-1001", "category": "Smartphones", "brand": "BrandA", "price": 699.0, "satisfaction": 4, "purchase_intent": 1},
]


def build_summary_context(records: list[dict]) -> dict:
    n = len(records)
    return {
        "product_id": records[0]["product_id"],
        "record_count": n,
        "category": records[0]["category"],
        "brand": records[0]["brand"],
        "avg_price": round(sum(r["price"] for r in records) / n, 2),
        "avg_satisfaction": round(sum(r["satisfaction"] for r in records) / n, 2),
        "purchase_intent_rate": round(sum(r["purchase_intent"] for r in records) / n, 2),
    }


def validate_output(payload: dict) -> dict:
    required = {"key_findings", "evidence_fields", "recommended_action"}
    missing = required - set(payload.keys())
    if missing:
        raise ValueError(f"Missing required JSON keys: {sorted(missing)}")
    if not isinstance(payload["key_findings"], list) or not isinstance(payload["evidence_fields"], list):
        raise TypeError("key_findings and evidence_fields must be lists.")
    return payload


def summarise(records: list[dict] = SAMPLE_ODD_RECORDS) -> dict:
    cfg = json.loads(Path("config/settings.json").read_text(encoding="utf-8-sig"))
    system_prompt = Path(cfg["prompt_file"]).read_text(encoding="utf-8-sig").strip()
    summary_context = build_summary_context(records)

    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "").strip()
    api_key = os.getenv("AZURE_OPENAI_API_KEY", "").strip()
    model = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5.4-mini")

    if endpoint and api_key:
        client = AzureOpenAI(
            azure_endpoint=endpoint,
            api_key=api_key,
            api_version="2025-04-01-preview",
        )
        try:
            resp = client.chat.completions.create(
                model=model,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(summary_context, indent=2)},
                ],
                max_completion_tokens=400,
            )
            result = json.loads((resp.choices[0].message.content or "{}").strip())
        except BadRequestError as err:
            if "content_filter" in str(err).lower():
                return {"blocked": True, "reason": "Blocked by Microsoft Foundry content safety filter."}
            raise
    else:
        result = {
            "key_findings": [
                f"{summary_context['brand']} {summary_context['category']} ({summary_context['product_id']}) averages price {summary_context['avg_price']}.",
                f"Mean satisfaction is {summary_context['avg_satisfaction']}/5 with a purchase intent rate of {summary_context['purchase_intent_rate']}.",
            ],
            "evidence_fields": [
                "product_id",
                "category",
                "brand",
                "avg_price",
                "avg_satisfaction",
                "purchase_intent_rate",
            ],
            "recommended_action": "Review pricing and satisfaction drivers for records scoring <= 2 before adjusting promotions.",
        }

    return validate_output(result)


if __name__ == "__main__":
    print(json.dumps(summarise(), indent=2))

