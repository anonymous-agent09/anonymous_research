import pandas as pd
import re
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
    answer_correctness,
    answer_similarity
)
from datasets import Dataset


def parse_contexts_column(contexts_str):
    """
    Parse the contexts column which contains multiple patent entries separated by newlines.
    Returns a list of individual context strings.
    """
    if pd.isna(contexts_str) or contexts_str == "":
        return []

    # Split by newlines and filter out empty strings
    context_entries = [entry.strip() for entry in str(contexts_str).split('\n') if entry.strip()]

    # Further split if there are double newlines
    final_contexts = []
    for entry in context_entries:
        if 'Patent Number:' in entry:
            final_contexts.append(entry)
        else:
            # If entry doesn't have patent number, split by periods or keep as is
            final_contexts.append(entry)

    return final_contexts


def evaluate_rag_system(csv_file_path, output_report_path=None):
    """
    Evaluate RAG system using RAGAS framework for the specific data format.

    Expected columns: ID, PNK, question, raw_answer, rag_answer, sources, contexts
    """

    # Read the CSV file
    df = pd.read_csv(csv_file_path)

    print("Available columns:", df.columns.tolist())

    # Check required columns (RAGAS expects: question, answer, contexts)
    if 'question' not in df.columns:
        raise ValueError("Missing 'question' column")
    if 'rag_answer' not in df.columns:
        raise ValueError("Missing 'rag_answer' column")
    if 'contexts' not in df.columns:
        raise ValueError("Missing 'contexts' column")

    # Parse contexts from string to list of strings
    print("\nParsing contexts column...")
    df['contexts_parsed'] = df['contexts'].apply(parse_contexts_column)

    # Check if parsing was successful
    sample_contexts = df['contexts_parsed'].iloc[0]
    print(f"Sample parsed contexts (first entry): {len(sample_contexts)} contexts found")
    if len(sample_contexts) > 0:
        print(f"First context preview: {sample_contexts[0][:150]}...")

    # Prepare data for RAGAS
    evaluation_data = {
        'question': df['question'].tolist(),
        'answer': df['rag_answer'].tolist(),
        'contexts': df['contexts_parsed'].tolist(),
    }

    # Add ground truth if available (raw_answer column)
    if 'raw_answer' in df.columns:
        evaluation_data['ground_truth'] = df['raw_answer'].tolist()
        print("\nGround truth (raw_answer) column found - will use for correctness metrics")
    else:
        print("\nWarning: 'raw_answer' column not found. Some metrics won't be available.")

    # Convert to Hugging Face Dataset
    dataset = Dataset.from_dict(evaluation_data)

    # Define metrics based on available data
    metrics = [
        faithfulness,  # How factual the answer is given the context
        answer_relevancy,  # How relevant the answer is to the question
        context_precision,  # How precise the retrieved contexts are
        context_recall,  # How well contexts cover the ground truth
    ]

    # Add metrics that require ground truth if available
    if 'raw_answer' in df.columns:
        metrics.extend([
            answer_correctness,  # Semantic similarity to ground truth
            answer_similarity,  # Cosine similarity to ground truth
        ])

    # Run evaluation
    print("\n" + "=" * 50)
    print("Running RAGAS evaluation...")
    print("=" * 50)

    try:
        result = evaluate(
            dataset=dataset,
            metrics=metrics
        )

        # Convert results to DataFrame
        results_df = result.to_pandas()

        # Add original data for reference
        results_df['question'] = df['question']
        results_df['rag_answer'] = df['rag_answer']
        results_df['num_contexts'] = df['contexts_parsed'].apply(len)

        if 'raw_answer' in df.columns:
            results_df['ground_truth'] = df['raw_answer']

        if 'ID' in df.columns:
            results_df['ID'] = df['ID']
        if 'PNK' in df.columns:
            results_df['PNK'] = df['PNK']

        # Save results if output path is provided
        if output_report_path:
            results_df.to_csv(output_report_path, index=False)
            print(f"\n✅ Evaluation report saved to {output_report_path}")

        # Print summary statistics
        print("\n" + "=" * 50)
        print("EVALUATION SUMMARY")
        print("=" * 50)
        for metric in metrics:
            metric_name = metric.name
            if metric_name in result:
                mean_score = result[metric_name].mean()
                std_score = result[metric_name].std()
                print(f"{metric_name:20s}: {mean_score:.4f} (± {std_score:.4f})")

        # Print warning for zero contexts
        zero_contexts = (results_df['num_contexts'] == 0).sum()
        if zero_contexts > 0:
            print(f"\n⚠️  Warning: {zero_contexts} samples have no contexts!")

        return result, results_df

    except Exception as e:
        print(f"\n❌ Error during evaluation: {str(e)}")
        print("\nTroubleshooting tips:")
        print("1. Make sure you have set up your LLM credentials (OPENAI_API_KEY)")
        print("2. Check that contexts are properly parsed as lists")
        print("3. Verify that there are no empty strings in contexts")
        raise e




# Example usage with your data
if __name__ == "__main__":
    # First, test with basic statistics (doesn't require LLM credentials)

    # For full RAGAS evaluation, you need to set up LLM credentials
    # Uncomment the following lines after setting up your API key

    import os
    os.environ["OPENAI_API_KEY"] = "your-openai-api-key"

    results, detailed_df = evaluate_rag_system(
         csv_file_path="data/bm_rag.csv",
         output_report_path="data/full_ragas_evaluation.csv"
     )

    # Print individual sample scores for inspection
    # print("\n" + "="*50)
    # print("TOP 5 SAMPLES - Sample Results")
    # print("="*50)
    # for metric in ['faithfulness', 'answer_relevancy']:
    #     if metric in detailed_df.columns:
    #         print(f"\n{metric.upper()} - Top 5 best scores:")
    #         print(detailed_df.nlargest(5, metric)[['ID', 'question', metric]])