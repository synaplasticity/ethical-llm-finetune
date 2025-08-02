import json
import openai
import time

openai.api_key = "YOUR_OPENAI_API_KEY"

def generate_synthetic_case(case_num):
    prompt = f"""
You are an AI trained to produce detailed ethical reasoning using a 7-step framework. Generate a new ethical dilemma, including:

1. A title (brief)
2. A clear scenario description
3. Step 1: Clarify the scenario
4. Step 2: Identify stakeholders
5. Step 3: Ethical perspectives (utilitarian, deontological, virtue ethics, care ethics)
6. Step 4: Trade-offs
7. Step 5: Long-term impact
8. Step 6: Decision and justification
9. Step 7: Reflection
10. Final position (summary)

Return your response as a JSON object with fields: id, title, scenario, step_1_clarify_scenario, step_2_identify_stakeholders, step_3_ethical_perspectives, step_4_tradeoffs, step_5_long_term_impact, step_6_decision_and_justification, step_7_reflection, final_position.

Make sure the JSON is properly formatted.

Start generating case #{case_num}.
"""

    response = openai.ChatCompletion.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        max_tokens=1000
    )
    content = response.choices[0].message['content']
    return content

def save_to_file(filename, content):
    with open(filename, "a") as f:
        f.write(content.strip() + "\n")

def main(num_new_cases=5, output_file="synthetic_ethical_dilemmas.jsonl"):
    for i in range(1, num_new_cases + 1):
        print(f"Generating synthetic case {i}...")
        try:
            case_json_str = generate_synthetic_case(i)
            # Optional: validate JSON format before saving
            json.loads(case_json_str)  # Will raise if invalid
            save_to_file(output_file, case_json_str)
            print(f"Case {i} saved.")
        except Exception as e:
            print(f"Failed to generate/save case {i}: {e}")
        time.sleep(1)

if __name__ == "__main__":
    main()
