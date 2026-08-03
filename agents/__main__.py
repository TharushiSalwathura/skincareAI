"""CLI smoke test: python -m agents"""

from dotenv import load_dotenv

from agents import run_beauty_pipeline

load_dotenv()
sample = "Can I use retinol with salicylic acid if I have oily, acne-prone skin?"
print("Running smoke test:", sample)
out = run_beauty_pipeline(sample, skin_type="oily")
print("\nCategory:", out.get("category"))
print("\nFinal answer:\n", out.get("final_answer"))
print("\nTrace:")
for step in out.get("agent_trace", []):
    print("-", step.get("agent"), "→", step.get("output"))
