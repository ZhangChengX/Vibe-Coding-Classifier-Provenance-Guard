"""Standalone calibration harness (Milestone 4): run both signals + scoring on
the 4 deliberately-chosen inputs and print the breakdown."""
import os
from dotenv import load_dotenv
from groq import Groq

from signals import signal_llm, signal_stylometry
from scoring import score_confidence, make_label

load_dotenv()
client = Groq(api_key=os.environ["GROQ_API_KEY"])

CASES = {
    "clearly_AI": (
        "Artificial intelligence represents a transformative paradigm shift in modern "
        "society. It is important to note that while the benefits of AI are numerous, it "
        "is equally essential to consider the ethical implications. Furthermore, "
        "stakeholders across various sectors must collaborate to ensure responsible "
        "deployment."
    ),
    "clearly_human": (
        "ok so i finally tried that new ramen place downtown and honestly? underwhelming. "
        "the broth was fine but they put WAY too much sodium in it and i was thirsty for "
        "like three hours after. my friend got the spicy version and said it was better. "
        "probably won't go back unless someone drags me there"
    ),
    "borderline_formal_human": (
        "The relationship between monetary policy and asset price inflation has been "
        "extensively studied in the literature. Central banks face a fundamental tension "
        "between their mandate for price stability and the unintended consequences of "
        "prolonged low interest rates on equity and real estate valuations."
    ),
    "borderline_edited_ai": (
        "I've been thinking a lot about remote work lately. There are genuine tradeoffs — "
        "flexibility and no commute on one side, isolation and blurred work-life "
        "boundaries on the other. Studies show productivity varies widely by individual "
        "and role type."
    ),
    "long_emphatic_AI": (
        "In today's rapidly evolving digital landscape, it is important to note that "
        "leveraging cutting-edge technologies is essential for sustainable growth. "
        "Furthermore, organizations must prioritize a holistic approach to innovation. "
        "Additionally, by fostering a culture of collaboration, stakeholders can unlock "
        "unprecedented value. Moreover, it is crucial to recognize that data-driven "
        "decision-making serves as the cornerstone of operational excellence. "
        "In conclusion, embracing these transformative paradigms will undoubtedly "
        "position enterprises for long-term success in an increasingly competitive market."
    ),
    "long_emphatic_human": (
        "i can't believe it's already almost july. where did the time go?? last weekend "
        "my sister came over and we tried to bake bread from scratch. total disaster. the "
        "dough never rose — i think the yeast was dead, or maybe the kitchen was too cold, "
        "who knows. we ended up ordering pizza and laughing about it for like an hour. "
        "anyway. i've got a dentist appointment tomorrow that i've been dreading. wish me "
        "luck i guess. my dog keeps staring at me while i type this, he wants a walk."
    ),
}

print(f"{'case':<26}{'llm':>6}{'style':>7}{'p_ai':>7}{'conf':>7}  attribution     label")
print("-" * 100)
for name, text in CASES.items():
    llm = signal_llm(text, client=client)
    style = signal_stylometry(text)
    scored = score_confidence(llm["p_ai"], style["style_ai"])
    label = make_label(scored["attribution"], scored["confidence"])
    print(
        f"{name:<26}{llm['p_ai']:>6.2f}{style['style_ai']:>7.2f}"
        f"{scored['p_ai']:>7.2f}{scored['confidence']:>7.2f}  "
        f"{scored['attribution']:<15} {label['variant']}"
    )
    print(f"    llm rationale: {llm['rationale']}")
    print(f"    style metrics: sd={style['metrics'].get('sentence_length_stdev')}, "
          f"ttr={style['metrics'].get('type_token_ratio')}, "
          f"punct={style['metrics'].get('punctuation_density')}")
    print()
