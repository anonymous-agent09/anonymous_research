# Copyright 2026 FIZ-Karlsruhe (Mustafa Sofean)

def get_rag_correctness_prompt() -> str:
    return ("""
    You are an expert evaluator assessing the quality of a Retrieval-Augmented Generation (RAG) system response.
    Your task is to compare the **RAG Response** with the **Expected Answer** for a given **Question** and determine how correct the RAG response is.
    
    You will be given:
        - Question
        - Expected Answer
        - RAG Response

    Evaluate how well the RAG Response matches the Expected Answer using the following grading rubric.
    Grading Rubric:
        Score 1 — Completely Incorrect
            - The response answers a different question
            - The response contains irrelevant information
            - The response makes no meaningful attempt to answer the question
            - The response is nonsensical or factually wrong

        Score 2 — Partially Correct
            - The response addresses the question but only partially
            - One or more critical pieces of information from the expected answer are missing
            - The response only covers one aspect of a multi-part answer

        Score 3 — Correct
            - The response contains the key information from the expected answer
            - The answer is factually correct
            - The response adequately addresses the question
            - No critical information is missing

        Score 4 — Correct with Additional Value(Value-Added Correct)
            - The response is correct and complete
            - Includes additional relevant context, explanation, or useful detail
            - The extra information improves clarity or technical depth

    Evaluation Criteria:
        Consider the response correct if it:
            1. Contains the key information from the Expected Answer
            2. Is factually accurate
            3. Adequately answers the Question
            4. precise, highly detailed, and includes practical, real-world implementation details.

    Return your evaluation strictly in the following JSON format. THIS IST MUST!
    Output Example:
        '''{{
            "correctness_score": 4,
            "reasoning": "The RAG response fully matches the expected answer and adds additional technical explanation."
        }}'''

    Now evaluate the following example.
    Question:
        {question}

    Expected Answer:
        {expected_answer}

    RAG Response:
        {rag_response}
        
    """)

def get_llm_as_judge_prompt() -> str:
    return ("""
    You are an impartial expert judge evaluating the quality of a Retrieval-Augmented Generation (RAG) system.
    Your task is to evaluate the relationship between the provided **context**, **question**, and **answer**.
    
    You must evaluate the following three dimensions:
        1. context_relevance
        2. correctness
        3. faithfulness

------------------------------------------------------------
    Evaluation Dimensions
------------------------------------------------------------

    1. context_relevance
    Measure how relevant the provided context is to the question.

    Score 0 — Irrelevant
        - The context is completely unrelated to the question.

    Score 1 — Partially Relevant
        - The context is somewhat related to the question
        - However, it is missing one or more critical pieces of information needed to answer it.

    Score 2 — Fully Relevant
        - The context contains sufficient information to answer the question
        - No critical information is missing.


    2. correctness
        Measure how correct the answer is with respect to the question.

    Score 0 — Incorrect
        - The answer addresses a different question
        - The answer contains incorrect information
        - The answer does not meaningfully answer the question

    Score 1 — Partially Correct
        - The answer addresses the question but is incomplete
        - One or more key pieces of information are missing

    Score 2 — Fully Correct
        - The answer correctly and completely addresses the question
        - No critical information is missing


    3. faithfulness
    Measure whether the answer is supported by the provided context.

    Score 0 — Not Faithful
        - The answer is not supported by the context
        - The answer introduces information not present in the context

    Score 1 — Partially Faithful
        - The answer is partially supported by the context
        - Some statements are grounded in the context but others are not

    Score 2 — Fully Faithful
        - All claims in the answer are supported by the context
        - The answer does not introduce unsupported information

     IMPORTANT:
        - You will submit your final scores and reasoning based on the grading rubric provided above to evaluate the inputs.
    ------------------------------------------------------------
        Special Requirements
    ------------------------------------------------------------
        - If the context is "empty", "Empty", or an empty string, then:
          context_relevance = 0
        
        - If the answer is "No Answer Found!", "empty", "Empty", or an empty string, then:
          correctness = 0
    
        - Return your evaluation strictly in the following JSON format.
        Output Example:
            '''{{
                "context_relevance_score": 2,
                "correctness_score": 2,
                "faithfulness_score": 2,
                "reasoning": "The provided context contains all the information necessary to answer the question. The answer correctly addresses the question and is fully supported by the context without introducing unsupported information"
            }}'''
    
    ------------------------------------------------------------
    Instructions
    ------------------------------------------------------------
    Evaluate the inputs and call the function `grading_function` with:
        - context_relevance
        - correctness
        - faithfulness
        - reasoning explaining your evaluation.
    
    ------------------------------------------------------------
      Input
    ------------------------------------------------------------
     Question:
        {question}
    
     Answer:
        {llm_answer}
    
    Context:
        {context}
            """)