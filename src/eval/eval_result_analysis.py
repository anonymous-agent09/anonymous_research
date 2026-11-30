
import csv
import ast
from typing import Tuple
import pandas as pd

def check_sources_contains_pnks(csv_file_path, output_file_path):
    """
    Reads a CSV file and checks if the sources column contains the PNK for each row.

    Parameters:
    csv_file_path (str): Path to the input CSV file
    output_file_path (str): Path to the output CSV file (optional)

    Returns:
    pandas.DataFrame: DataFrame with PNK and source_flag columns
    """

    # Read the CSV file
    df = pd.read_csv(csv_file_path)

    # Function to safely parse the sources column (if it's stored as string representation of list)
    def parse_sources(sources):
        if pd.isna(sources):
            return []
        if isinstance(sources, str):
            try:
                # Try to evaluate if it's a string representation of a list
                return ast.literal_eval(sources)
            except:
                # If not, treat as single value or split by comma
                if ',' in sources:
                    return [s.strip() for s in sources.split(',')]
                else:
                    return [sources]
        elif isinstance(sources, list):
            return sources
        else:
            return [sources]

    # Parse the sources column
    df['parsed_sources'] = df['sources'].apply(parse_sources)

    # Create the result dataframe with PNK and source_flag
    result_df = pd.DataFrame()
    result_df['PNK'] = df['PNK']

    # Check if PNK is in the sources list for each row
    result_df['source_flag'] = df.apply(
        lambda row: 1 if row['PNK'] in row['parsed_sources'] else 0,
        axis=1
    )

    # Count records that don't match (source_flag = 0)
    non_matching_count = (result_df['source_flag'] == 0).sum()
    matching_count = (result_df['source_flag'] == 1).sum()

    print(f"Total records: {len(result_df)}")
    print(f"Records where sources contain PNK (flag=1): {matching_count}")
    print(f"Records where sources do NOT contain PNK (flag=0): {non_matching_count}")

    # Save to CSV if output path is provided
    if output_file_path:
        result_df.to_csv(output_file_path, index=False)
        print(f"Results saved to: {output_file_path}")

    return result_df

def check_sources_contains_pnk(csv_file_path: str) -> Tuple[int, int]:
    """
    Reads a CSV file and checks if the sources column contains the PNK for each record.

    Args:
        csv_file_path: Path to the CSV file

    Returns:
        A tuple (matches_count, non_matches_count) where:
            - matches_count: number of records where sources contains PNK
            - non_matches_count: number of records where sources does NOT contain PNK
    """
    matches = 0
    non_matches = 0

    with open(csv_file_path, 'r', encoding='utf-8') as file:
        # Detect the delimiter (assuming comma, but could be other)
        sample = file.read(1024)
        file.seek(0)
        dialect = csv.Sniffer().sniff(sample)
        reader = csv.DictReader(file, dialect=dialect)

        for row in reader:
            pnk = row.get('PNK', '').strip()
            sources_str = row.get('sources', '')

            # Parse the sources column (which is stored as a string representation of a list)
            try:
                # Try to evaluate as Python literal (list)
                sources = ast.literal_eval(sources_str) if sources_str else []
            except (ValueError, SyntaxError):
                # If parsing fails, treat as empty list
                sources = []

            # Check if PNK is in sources
            if pnk and pnk in sources:
                matches += 1
            else:
                print(pnk)
                non_matches += 1

    return matches, non_matches

def analyze_correctness_scores(csv_file_path):
    # Read the CSV file
    df = pd.read_csv(csv_file_path)

    # Check if required column exists
    if 'correctness_score' not in df.columns:
        raise ValueError("Column 'correctness_score' not found in the file.")

    total_records = len(df)
    print(total_records)

    # Count occurrences of each score (1–4)
    score_counts = df['correctness_score'].value_counts().sort_index()

    # Ensure all scores 1–4 are present (even if count is 0)
    for score in [1, 2, 3, 4]:
        if score not in score_counts:
            score_counts[score] = 0

    score_counts = score_counts.sort_index()

    # Print results
    print(f"Total records: {total_records}\n")

    for score in [1, 2, 3, 4]:
        count = score_counts[score]
        percentage = (count / total_records) * 100 if total_records > 0 else 0
        print(f"Score {score}: {count} records ({percentage:.2f}%)")

# Example usage:
if __name__ == "__main__":
    # Replace with your actual file path
    file_path = "data/rag_output/pt_rag.csv"
    out_file_path = "data/rag_output/sources/pt_rag_sources.csv"

    #check_sources_contains_pnks(file_path, out_file_path)

    analyze_correctness_scores("data/rag_eval/llama_70b/pt_rag_eval.csv")



