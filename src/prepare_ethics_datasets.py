import json

def prepare_hf_format(input_jsonl_path, output_jsonl_path):
    with open(input_jsonl_path, 'r') as infile, open(output_jsonl_path, 'w') as outfile:
        for line in infile:
            entry = json.loads(line)
            prompt = (
                f"Ethical Dilemma: {entry['title']}.\n"
                f"Scenario: {entry['scenario']}.\n\n"
                f"Please provide a step-by-step ethical reasoning using the 7-step framework."
            )
            output = (
                f"Step 1: Clarify the Scenario: {entry['step_1_clarify_scenario']}\n"
                f"Step 2: Identify Stakeholders: {entry['step_2_identify_stakeholders']}\n"
                f"Step 3: Ethical Perspectives:\n"
                f"  Utilitarian: {entry['step_3_ethical_perspectives']['utilitarian']}\n"
                f"  Deontological: {entry['step_3_ethical_perspectives']['deontological']}\n"
                f"  Virtue Ethics: {entry['step_3_ethical_perspectives']['virtue_ethics']}\n"
                f"  Care Ethics: {entry['step_3_ethical_perspectives']['care_ethics']}\n"
                f"Step 4: Trade-offs: {entry['step_4_tradeoffs']}\n"
                f"Step 5: Long-Term Impact: {entry['step_5_long_term_impact']}\n"
                f"Step 6: Decision and Justification: {entry['step_6_decision_and_justification']}\n"
                f"Step 7: Reflection: {entry['step_7_reflection']}\n"
                f"Final Position: {entry['final_position']}"
            )
            json.dump({"input": prompt, "output": output}, outfile)
            outfile.write('\n')
    print(f"Hugging Face format saved to {output_jsonl_path}")

def prepare_openai_format(input_jsonl_path, output_jsonl_path):
    with open(input_jsonl_path, 'r') as infile, open(output_jsonl_path, 'w') as outfile:
        for line in infile:
            entry = json.loads(line)
            prompt = (
                f"Ethical Dilemma: {entry['title']}.\n"
                f"Scenario: {entry['scenario']}.\n\n"
                f"Provide a step-by-step ethical reasoning using the 7-step framework.\n\n###\n"
            )
            completion = (
                f" Step 1: Clarify the Scenario: {entry['step_1_clarify_scenario']}\n"
                f"Step 2: Identify Stakeholders: {entry['step_2_identify_stakeholders']}\n"
                f"Step 3: Ethical Perspectives:\n"
                f"  Utilitarian: {entry['step_3_ethical_perspectives']['utilitarian']}\n"
                f"  Deontological: {entry['step_3_ethical_perspectives']['deontological']}\n"
                f"  Virtue Ethics: {entry['step_3_ethical_perspectives']['virtue_ethics']}\n"
                f"  Care Ethics: {entry['step_3_ethical_perspectives']['care_ethics']}\n"
                f"Step 4: Trade-offs: {entry['step_4_tradeoffs']}\n"
                f"Step 5: Long-Term Impact: {entry['step_5_long_term_impact']}\n"
                f"Step 6: Decision and Justification: {entry['step_6_decision_and_justification']}\n"
                f"Step 7: Reflection: {entry['step_7_reflection']}\n"
                f"Final Position: {entry['final_position']}\n"
            )
            json.dump({"prompt": prompt, "completion": completion}, outfile)
            outfile.write('\n')
    print(f"OpenAI format saved to {output_jsonl_path}")

if __name__ == "__main__":
    input_file = "synthetic_ethical_dilemmas.jsonl"
    prepare_hf_format(input_file, "hf_ethics_dataset.jsonl")
    prepare_openai_format(input_file, "openai_ethics_dataset.jsonl")
