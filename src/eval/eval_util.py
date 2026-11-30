# Copyright 2026 FIZ-Karlsruhe (Mustafa Sofean)

import pandas as pd
import json
import csv
import os
import glob
import ast

def extract_values_from_json(obj, key):
    """Pull all values of specified key from nested JSON."""
    arr = []

    def extract(obj, arr, key):
        """Recursively search for values of key in JSON tree."""
        if isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, (dict, list)):
                    extract(v, arr, key)
                elif k == key:
                    arr.append(v)
        elif isinstance(obj, list):
            for item in obj:
                extract(item, arr, key)
        return arr

    results = extract(obj, arr, key)
    return results

def get_json_array_value(data, key):
    """

    :param data:
    :param key:
    :return:
    """
    value_list = list()
    for item in data:
        vale_list = None
        try:
            vale_list = item['fields'][key]
            value_list.append(vale_list)
        except:
            value_list.append('-')

    return value_list

def convert_vespa_output_to_json_str(vespa_patent_output):
    try:
        data = vespa_patent_output.json['root']['children']
        # ids = extract_values_from_json(data, 'ID')
        pns = extract_values_from_json(data, 'PNK')
        tien = extract_values_from_json(data, 'TIEN')
        aben = extract_values_from_json(data, 'ABEN')
        patd = extract_values_from_json(data, 'PD')
        description = get_json_array_value(data, 'DETDEN')
        claims = get_json_array_value(data, 'CLMEN')
        df = pd.DataFrame(list(zip(pns, tien, aben, description, claims, patd)),
                          columns=['Patent No', 'Title', 'Abstract', 'Description', 'Claims', 'Publication Date'])

        df_to_json = df.to_json(orient='records')
        data = '{"data":' + df_to_json + '}'
        return data

    except Exception as error:
        print("An exception occurred:", error)


def escape_newlines(text):
    """Convert real newlines into literal \\n."""
    if not isinstance(text, str):
        return ""
    return text.replace("\r\n", "\\n").replace("\n", "\\n").replace("\r", "\\n")

def jsonl_to_csv(input_path, output_csv):
    files = []
    if os.path.isdir(input_path):
        files = glob.glob(os.path.join(input_path, "*.json*"))
    else:
        files = [input_path]

    id_counter = 1

    with open(output_csv, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["ID", "PNK", "question", "answer", "context"])

        for file in files:
            with open(file, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue

                    try:
                        data = json.loads(line)

                        pn = data.get("PN", "")
                        qa = data.get("QA", {})

                        question = escape_newlines(qa.get("question", ""))
                        answer = escape_newlines(qa.get("answer", ""))

                        context = escape_newlines(data.get("Context", ""))

                        writer.writerow([
                            id_counter,
                            pn,
                            question,
                            answer,
                            context
                        ])

                        id_counter += 1

                    except Exception as e:
                        print(f"Skipping line in {file}: {e}")

    print(f"CSV successfully written to {output_csv}")


import pandas as pd


def extract_and_save_correct_records(input_file, output_file):
    """
    Reads a CSV file, filters rows where correctness_score == 1,
    and writes them to a new CSV file.

    :param input_file: Path to the input CSV file
    :param output_file: Path to save the filtered CSV file
    """
    # Load the CSV
    df = pd.read_csv(input_file)

    # Ensure correctness_score is numeric (handles cases like "1" as string)
    df['correctness_score'] = pd.to_numeric(df['correctness_score'], errors='coerce')

    # Filter rows
    filtered_df = df[df['correctness_score'] == 1]

    # Save to new CSV
    #filtered_df.to_csv(output_file, index=False)
    filtered_df_ = filtered_df[["ID", "PNK"]]
    filtered_df_.to_csv(output_file, index=False)

    print(f"Filtered file saved to: {output_file}")


def check_sources_flag(input_csv_path, output_csv_path):
    """
    Reads input CSV and writes output CSV with columns:
    PNK, source_flag

    source_flag = 1 if PNK is found in sources list, else 0
    """

    with open(input_csv_path, mode='r', encoding='utf-8', newline='') as infile, \
         open(output_csv_path, mode='w', encoding='utf-8', newline='') as outfile:

        reader = csv.DictReader(infile)
        fieldnames = ['PNK', 'source_flag']
        writer = csv.DictWriter(outfile, fieldnames=fieldnames)

        writer.writeheader()

        for row in reader:
            pnk = str(row['PNK']).strip()
            sources_str = row.get('sources', '')

            try:
                # Convert string representation of list to actual list
                sources_list = ast.literal_eval(sources_str)

                # Ensure it's actually a list
                if not isinstance(sources_list, list):
                    sources_list = []

            except (ValueError, SyntaxError):
                sources_list = []

            # Normalize values (strip + string compare)
            sources_list = [str(s).strip() for s in sources_list]

            source_flag = 1 if pnk in sources_list else 0

            writer.writerow({
                'PNK': pnk,
                'source_flag': source_flag
            })

if __name__ == "__main__":
    print("___")
    #jsonl_to_csv("data/pt", "data/csv/pt_qa.csv")
    #extract_and_save_correct_records("data/rag_eval/gpt-4o-mini/am_rag_eval.csv",
                                    # "data/rag_eval/gpt-4o-mini/score_1/pnK_am_score_1.csv")

    check_sources_flag("data/rag_output/bm_rag.csv",
                       "data/rag_output/sources/bm_rag_sources.csv")


