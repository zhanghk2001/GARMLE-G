import os
import re
import json
import pandas as pd

# Clean text
def clean_text(text):
    if text is None:
        return "SECTION_NOT_FOUND"
    text = re.sub(r"[-*_=()]", "", text.strip())
    lines = [re.sub(r'\s+', ' ', line.strip()) for line in text.splitlines() if line.strip()]
    return "\n".join(lines)

# Field matching patterns
PATTERNS = {
    "Age": re.compile(r"Age:\s*(\d+)", re.I),
    "Sex": re.compile(r"Sex:\s*([A-Za-z])", re.I),
    "Service": re.compile(r"Service:\s*(.*?)(?=\n(?:Allergies:|Attending:|$))", re.I | re.S),
    "Chief Complaint": re.compile(r"Chief Complaint:\s*(.*?)(?=\n(?:Major Surgical or Invasive Procedure:|$))", re.I | re.S),
    "History of Present Illness": re.compile(r"History of Present Illness:\s*(.*?)(?=\n(?:Past Medical History:|$))", re.I | re.S),
    "Past Medical History": re.compile(r"Past Medical History:\s*(.*?)(?=\n(?:Social History:|$))", re.I | re.S),
    "Family History": re.compile(r"Family History:\s*(.*?)(?=\n(?:Physical Exam:|$))", re.I | re.S),
    "Physical Exam": re.compile(r"Physical Exam:\s*(.*?)(?=\n(?:Pertinent Results:|Discharge|$))", re.I | re.S)
}

SECTIONS = list(PATTERNS.keys())

# Extract structured content
def extract_sections(text):
    parts = []
    for section in SECTIONS:
        match = PATTERNS[section].search(text)
        content = clean_text(match.group(1)) if match else "SECTION_NOT_FOUND"
        parts.append(f"{section}:\n{content}")
    return "\n".join(parts)

# Process a single CSV file and write JSON
def process_csv_to_json(input_path, output_path):
    try:
        df = pd.read_csv(input_path, engine='python', on_bad_lines='warn')
        if 'text' not in df.columns or df['text'].dropna().empty:
            return False
        text = str(df['text'].dropna().iloc[-1]).strip()
        if not text:
            return False
        extracted_text = extract_sections(text)

        json_data = {"0": extracted_text}
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, ensure_ascii=False, indent=2)

        return True
    except Exception as e:
        print(f"Error processing file {input_path}: {e}")
        return False

# Batch process a folder
def process_folder(input_folder, output_folder):
    if not os.path.isdir(input_folder):
        print(f"Input folder does not exist: {input_folder}")
        return
    os.makedirs(output_folder, exist_ok=True)

    processed, skipped = 0, 0
    for filename in os.listdir(input_folder):
        if filename.lower().endswith('.csv'):
            input_path = os.path.join(input_folder, filename)
            output_filename = os.path.splitext(filename)[0] + '.json'
            output_path = os.path.join(output_folder, output_filename)

            success = process_csv_to_json(input_path, output_path)
            if success:
                print(f"Processed: {filename}")
                processed += 1
            else:
                print(f"Skipped: {filename}")
                skipped += 1

    print(f"\nProcessing complete: {processed} files processed, {skipped} files skipped.")

# Usage example
if __name__ == '__main__':
    input_dir = "path/to/input_csv_folder"
    output_dir = "path/to/output_json_folder"
    process_folder(input_dir, output_dir)
