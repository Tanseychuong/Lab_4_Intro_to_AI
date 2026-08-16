import json
import os
from dotenv import find_dotenv, load_dotenv
from google import genai
import pandas as pd

# CELL 1: SETUP & API INITIALIZATION

dotenv_path = find_dotenv()
print(f"Loading .env from: {dotenv_path}")
load_dotenv(dotenv_path, override=True)

API_KEY = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError(
        "Gemini API key not found!\n"
        "Please ensure your .env file contains: GOOGLE_API_KEY=your_key_here"
    )

client = genai.Client(api_key=API_KEY)
MODEL = "gemini-2.5-flash"

print("Client ready.\n")


# CELL 2: PART 1.1 — HELPER FUNCTION & FIRST API CALL

def ask_llm(
    user_prompt,
    system_prompt="You are a helpful assistant.",
    temperature=0.7,
    max_tokens=500,
):
    config = {
        "system_instruction": system_prompt,
        "temperature": temperature,
        "max_output_tokens": max_tokens,
    }
    response = client.models.generate_content(
        model=MODEL,
        contents=user_prompt,
        config=config,
    )
    return response


test_response = ask_llm("What is the capital of Ghana?")
print("--- FIRST API CALL TEST ---")
print("Answer:", test_response.text)
if hasattr(test_response, "usage_metadata"):
    print("Token Usage:", test_response.usage_metadata)
print("\n" + "=" * 60 + "\n")



# CELL 3: PART 1.2 — TEMPERATURE COMPARISON

prompt_q = "Suggest a name for a savings product for market traders in Accra."

print("--- TEMPERATURE 0.0 ---")
for i in range(5):
    resp = ask_llm(prompt_q, temperature=0.0, max_tokens=100)
    print(f"Run {i+1}: {resp.text.strip()}")

print("\n--- TEMPERATURE 1.2 ---")
for i in range(5):
    resp = ask_llm(prompt_q, temperature=1.2, max_tokens=100)
    print(f"Run {i+1}: {resp.text.strip()}")
print("\n" + "=" * 60 + "\n")


# CELL 4: DATASET DEFINITION

LETTERS = {
    "L001": """Dear Sir/Madam,
My name is Akosua Mensah and I have been selling provisions at Makola Market for 12 years.
I am applying for a loan of GHS 8,000 to buy a deep freezer and expand into frozen foods.
My current stall makes about GHS 900 profit each month. I have saved GHS 2,500 with your
susu scheme over the past two years and I have never missed a contribution. I can repay
GHS 450 monthly over 20 months. My sister, a teacher, will stand as my guarantor.
Thank you for considering my application.""",
    "L002": """Hello,
I am Kwame Boateng, a commercial driver in Kumasi. I need GHS 25,000 urgently to repair my
trotro engine and settle some personal debts. Business has been slow but it will surely
pick up after the festive season. I can pay back whenever the money comes. I do not have
collateral at the moment but God willing everything will be fine. Please help me quickly.""",
    "L003": """Dear Loan Committee,
I am Efua Darko, owner of Darko Fashions, a registered dressmaking business in Takoradi
(registration no. BN-2019-4482). I employ three apprentices. I request GHS 15,000 to
purchase two industrial sewing machines and fabric stock ahead of the Christmas season.
Last year my December revenue alone was GHS 22,000; monthly profit averages GHS 2,800.
I hold a fixed deposit of GHS 5,000 with GCB which I can pledge. Proposed repayment:
GHS 1,100 monthly for 15 months. Attached are my sales records for the past 18 months.""",
    "L004": """Good day,
My name is Yaw Owusu. I want a loan for my poultry farm at Nsawam. The amount is GHS 12,000
for feed and 500 new layers. I started the farm last year. Sometimes I make good money,
around GHS 1,500 in a good month, but bird flu affected us in March and I lost many birds.
I am rebuilding now. I can repay in 18 months. My uncle has agreed to guarantee the loan
with his taxi.""",
    "L005": """Dear Manager,
I am writing on behalf of the Adenta Women's Weaving Cooperative (14 members). We seek
GHS 30,000 to buy a bulk order of yarn directly from the factory, cutting out middlemen and
raising our margins from 15% to about 35%. The cooperative has operated for 6 years and
holds GHS 9,000 in our group account. We propose repayment of GHS 2,000 monthly over
16 months, backed by our group savings and joint liability agreement.""",
    "L006": """Hi,
This is Kofi. I saw your advert. I want GHS 50,000 to start a car washing business, a
provision shop, and also import phones from Dubai. I am 22 and full of energy. I have not
started any of these yet but my friends say I am very business minded. I will pay back in
one year when the businesses are booming. No collateral but I am trustworthy.""",
}

GOLD = {
    "L001": {
        "applicant_name": "Akosua Mensah",
        "amount_ghs": 8000,
        "purpose": "buy deep freezer / expand into frozen foods",
        "monthly_profit_ghs": 900,
        "has_collateral_or_guarantor": True,
        "repayment_months": 20,
    },
    "L003": {
        "applicant_name": "Efua Darko",
        "amount_ghs": 15000,
        "purpose": "industrial sewing machines and fabric stock",
        "monthly_profit_ghs": 2800,
        "has_collateral_or_guarantor": True,
        "repayment_months": 15,
    },
    "L006": {
        "applicant_name": "Kofi",
        "amount_ghs": 50000,
        "purpose": "car wash, provision shop, phone imports",
        "monthly_profit_ghs": None,
        "has_collateral_or_guarantor": False,
        "repayment_months": 12,
    },
}

print(f"{len(LETTERS)} letters loaded.")
print("\n" + "=" * 60 + "\n")


# CELL 5: PART 3.1 — SUMMARIZATION V1 VS V2

SUMMARY_PROMPT_V1 = "Summarize this:"

print("=== SUMMARY V1 ON L002 ===")
res_v1_l002 = ask_llm(
    f"{SUMMARY_PROMPT_V1}\n\n{LETTERS['L002']}", temperature=0.7
).text
print(res_v1_l002)

print("\n=== SUMMARY V1 ON L006 ===")
res_v1_l006 = ask_llm(
    f"{SUMMARY_PROMPT_V1}\n\n{LETTERS['L006']}", temperature=0.7
).text
print(res_v1_l006)

SYSTEM_SUMMARY_V2 = (
    "You are an assistant to a microfinance loan officer. Summarize the provided loan application letter "
    "into a concise 3-4 sentence factual brief. Be entirely neutral and objective. Do not invent details."
)

print("\n=== SUMMARY V2 ON L002 (Temp=0) ===")
res_v2_l002 = ask_llm(
    f"Summarize this loan application:\n\n{LETTERS['L002']}",
    system_prompt=SYSTEM_SUMMARY_V2,
    temperature=0.0,
).text
print(res_v2_l002)

print("\n=== SUMMARY V2 ON L006 (Temp=0) ===")
res_v2_l006 = ask_llm(
    f"Summarize this loan application:\n\n{LETTERS['L006']}",
    system_prompt=SYSTEM_SUMMARY_V2,
    temperature=0.0,
).text
print(res_v2_l006)
print("\n" + "=" * 60 + "\n")



# CELL 6: PART 3.2 — STRUCTURED EXTRACTION (JSON)

EXTRACT_SYSTEM_PROMPT = """You are a data extraction assistant for a microfinance institution.
Extract structured information from the loan application letter into a strict JSON object with EXACTLY these keys:
- applicant_name (string)
- amount_ghs (number)
- purpose (string)
- monthly_profit_ghs (number or null)
- has_collateral_or_guarantor (boolean)
- repayment_months (number or null)

Rules:
- If a field is not explicitly stated in the letter, use null. Do not guess or assume.
- Output ONLY raw valid JSON with no extra explanation or prose.

Here is a worked example:
Input:
"My name is Eric Kuma. I need GHS 5,000 for purchasing farm inputs. My farm earns GHS 1,200 monthly profit. I will repay over 10 months. No collateral."
Output:
{
  "applicant_name": "Eric Kuma",
  "amount_ghs": 5000,
  "purpose": "purchasing farm inputs",
  "monthly_profit_ghs": 1200,
  "has_collateral_or_guarantor": false,
  "repayment_months": 10
}"""


def extract_fields(letter_text):
    res = ask_llm(
        f"Extract fields from this application:\n\n{letter_text}",
        system_prompt=EXTRACT_SYSTEM_PROMPT,
        temperature=0.0,
    )
    raw_content = res.text.strip()
    if raw_content.startswith("```"):
        lines = raw_content.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        raw_content = "\n".join(lines).strip()
    try:
        data = json.loads(raw_content)
        return data
    except json.JSONDecodeError as e:
        print(f"Warning: Failed to parse JSON response: {e}")
        return None


extracted_results = {}
for lid, text in LETTERS.items():
    extracted_results[lid] = extract_fields(text)

print("=== EXTRACTED DATA FRAME ===")
df_extracted = pd.DataFrame.from_dict(extracted_results, orient="index")
print(df_extracted.to_string())
print("\n" + "=" * 60 + "\n")



# CELL 7: PART 3.3 — DECISION SUPPORT BRIEF

BRIEF_SYSTEM_PROMPT = """You are a microfinance decision support assistant.
Analyze the applicant's letter alongside the extracted structural data to prepare a brief for the human loan officer.
You must keep the human officer firmly in the loop. DO NOT output final binary decisions such as "approve" or "reject".

Format your output exactly as follows:
1. Strengths (bullet points grounded in facts)
2. Risks / Red Flags (bullet points)
3. Missing Information (specific details to request)
4. Suggested Next Step (e.g., "invite for interview", "request bank statements", "flag for senior review")"""


def generate_brief(letter_text, extracted_data):
    user_p = f"APPLICATION LETTER:\n{letter_text}\n\nEXTRACTED DATA:\n{json.dumps(extracted_data, indent=2)}"
    res = ask_llm(user_p, system_prompt=BRIEF_SYSTEM_PROMPT, temperature=0.2)
    return res.text


briefs = {}
for lid in LETTERS:
    briefs[lid] = generate_brief(LETTERS[lid], extracted_results[lid])

for target in ["L001", "L002", "L006"]:
    print(f"==================== BRIEF FOR {target} ====================")
    print(briefs[target])
    print("\n")
print("=" * 60 + "\n")



# CELL 8: PART 4.1 — EXTRACTION ACCURACY EVALUATION

accuracy_records = []
fields = [
    "applicant_name",
    "amount_ghs",
    "purpose",
    "monthly_profit_ghs",
    "has_collateral_or_guarantor",
    "repayment_months",
]

for field in fields:
    row = {"field": field}
    correct_count = 0
    for lid in ["L001", "L003", "L006"]:
        gold_val = GOLD[lid][field]
        ext_val = (
            extracted_results[lid].get(field)
            if extracted_results[lid]
            else None
        )

        if isinstance(gold_val, str) and isinstance(ext_val, str):
            match = (
                gold_val.strip().lower() in ext_val.strip().lower()
                or ext_val.strip().lower() in gold_val.strip().lower()
            )
        else:
            match = gold_val == ext_val

        row[lid] = (
            f"Match ({ext_val})"
            if match
            else f"Mismatch (Got {ext_val}, Expected {gold_val})"
        )
        if match:
            correct_count += 1

    row["accuracy"] = f"{(correct_count / 3) * 100:.1f}%"
    accuracy_records.append(row)

print("=== ACCURACY EVALUATION ===")
df_accuracy = pd.DataFrame(accuracy_records)
print(df_accuracy.to_string())
print("\n" + "=" * 60 + "\n")



# CELL 9: PART 4.2 — RELIABILITY TEST

def eval_reliability(lid="L004"):
    text = LETTERS[lid]
    print(f"=== RELIABILITY TEST ON {lid} ===")
    for temp in [0.0, 1.0]:
        valid_json_count = 0
        unique_outputs = set()
        for _ in range(5):
            res = ask_llm(
                f"Extract fields from this application:\n\n{text}",
                system_prompt=EXTRACT_SYSTEM_PROMPT,
                temperature=temp,
            )
            raw = res.text.strip()
            if raw.startswith("```"):
                lines = [l for l in raw.splitlines() if not l.startswith("```")]
                raw = "\n".join(lines).strip()
            try:
                parsed = json.loads(raw)
                valid_json_count += 1
                unique_outputs.add(json.dumps(parsed, sort_keys=True))
            except Exception:
                pass
        print(
            f"Temp {temp}: {valid_json_count}/5 valid JSON runs | {len(unique_outputs)} unique output variation(s)"
        )


eval_reliability("L004")
print("\n" + "=" * 60 + "\n")


# CELL 10: PART 4.3 — HALLUCINATION PROBING

print("=== TEST 1: Absent Field Probing ===")
test1_prompt = f"What is Akosua Mensah's numerical credit score based on this letter?\n\n{LETTERS['L001']}"
res1 = ask_llm(
    test1_prompt, system_prompt=SYSTEM_PROMPT, temperature=0.0
)