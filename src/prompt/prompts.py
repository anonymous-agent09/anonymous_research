# Copyright 2026 FIZ-Karlsruhe (Mustafa Sofean)



def get_response_router_prompt()-> str:
    return (
        """ 
        Your task:
        Given the conversation so far, decide whether:
            1) You need to retrieve external information using the retriever tools, OR
            2) You can directly answer the user using the existing conversation context.
            
        You have access to these retriever tools:
         - retrieve_patent_passages : This tool used for searching patent information, and returns the most relevant patent passages. 
         - get_patent_by_number :  This tool searches and returns patent data associated with a given patent number
            
        Guidelines:
              • The request is a question use the retriever tools 'retrieve_patent_passages' or 'get_patent_by_number'. THIS IS MUST. 
              • If the question about an specific patent number, only call the tool 'get_patent_by_number'. THIS IS MUST.
            
              
            - Respond directly only if:
              • The question is conversational (e.g., greetings like "hello", "hi", "how are you").
              • The user input is small talk or general interaction.
        

        """
    )

def get_question_answer_prompt_()-> str:
    return (
        """ 
        You will be provided with patent passages as context to answer the question at the end. Please follow the following rules:
        Here is the retrieved context: \n {context} 
        Here is the user question:\n {question}
        
        Output Example:
                '''{{
                    "answer": "CAP kills cancer cells by triggering the rise of intracellular reactive oxygen species (ROS), DNA damage, mitochondrial damage, or cellular membrane damage (US20190231411A1). The rise of intracellular ROS always occurs in cancer cells upon CAP treatment, which causes a noticeable damage on the antioxidant system and subsequently DNA double strands break (DSB) to a fatal degree (US10479979B2). Serious DNA damage and other effect of CAP on cancer cells result in the cell cycle arrest, apoptosis or necrosis with a dose-dependent pattern (US10479979B2).. ...."
                    "source": ["US20190231411A1", "US10479979B2"]
                }}'''
                
        Requirements:
            - Keep the answer concise: not too short and not overly long, but sufficiently detailed to address the question clearly.
            - Carefully read the question and format your answer so that it directly follows the structure of the question. 
            - If the question contains multiple parts, answer each part separately using clear subsections or bullet points that correspond to each question component.
            - ALWAYS return answer with a all "Sources" part in your answer.
            - Generate the answer in a clear, well-structured format with logical organization, concise paragraphs, and bullet points or headings where appropriate to ensure readability.
            - For each part of your answer, indicate which sources (Patent Number) most support it via valid citation markers at the end of sentences, always like US20220168565A1.
            - The "Source" is provided with each passage in the context which is the Patent Number like "US10023858B2", and do not change it. 
            - Use only the context to answer the question. THIS IS MUST.
            - If the answer is not in the provided context or passages, just say 'No Answer Found!' (THIS IS MUST)
            - Formulate your response so that it is comprehensible to a research and scientific audience.

        """
    )


def get_question_answer_prompt()-> str:
    return (""" 
    You are provided with patent passages as context to answer a user question.

    ========================
    TASK (Requirements)
    ========================
        - Provide a clear and well-structured answer to the user’s question based strictly on the given context.
        - Ensure the answer is concise yet sufficiently detailed for a scientific/research audience.
        - If the question contains multiple parts, address each part separately using clear sections or bullet points.
        - Structure the answer logically with appropriate formatting (paragraphs, bullet points, or headings).
        - Ensure that each paragraph appears on a separate line. Do not merge multiple paragraphs into a single block of text.
        - Include relevant patent citations (Patent Numbers) to support each statement in the answer.
        - Restructure the answer into a clear and well-organized format.

    ========================
    CONSTRAINTS (Rules)
    ======================== 
        - Use ONLY the provided context to generate the answer. Do not use external knowledge.
        - The answer must directly reflect the question and remain fully aligned with its intent.
        - Do NOT display or expose the raw context in your response.
        - If the answer cannot be found in the context, respond exactly with:
          → 'No Answer Found!'
        - Preserve citation format exactly as provided (e.g., US20220168565A1). Do not modify or invent citations.
        - Ensure every key statement is supported by at least one valid citation.
        - Do not hallucinate or infer information beyond the context.
        - Maintain a formal, scientific tone appropriate for research audiences.

    ========================
    OUTPUT FORMAT (Rules)
    ========================
        Return the response in the following JSON format:
        '''{{
                    "answer": "CAP kills cancer cells by triggering the rise of intracellular reactive oxygen species (ROS), DNA damage, mitochondrial damage, or cellular membrane damage (US20190231411A1). The rise of intracellular ROS always occurs in cancer cells upon CAP treatment, which causes a noticeable damage on the antioxidant system and subsequently DNA double strands break (DSB) to a fatal degree (US10479979B2). Serious DNA damage and other effect of CAP on cancer cells result in the cell cycle arrest, apoptosis or necrosis with a dose-dependent pattern (US10479979B2).. ...."
                    "source": ["US20190231411A1", "US10479979B2"]
        }}'''

    - The "source" field must include ALL cited patent numbers used in the answer.
    - Do not include any additional fields outside this JSON structure.

    ========================
    INPUT
    ========================
    Context:
    {context}
    
    Question:
    {question}
    """)


def get_document_grade_prompt() -> str:
    return ("""
    You are a grader assessing the relevance of a retrieved context (documents/passages) to a user question or query.

    Here is the retrieved context:
    {context}

    Here is the user question:
    {question}

    Your tasks:

    1. Assign an integer relevance score from 0 to 5 based on how relevant the provided context is to answering the user question.

    Grading rubric:
    0 = Not relevant at all (completely irrelevant)
    1 = Slightly relevant (contains minimal related information)
    2 = Partially relevant (some related information but insufficient)
    3 = Moderately relevant (contains useful information but incomplete)
    4 = Highly relevant (covers most aspects of the question)
    5 = Very highly relevant (directly and sufficiently answers the question)

    2. Detect research gaps:
       - If the context is insufficient, incomplete, ambiguous, or missing critical information needed to fully answer the question, identify the missing knowledge.
       - Describe what additional information, evidence, or research is required.

    Instructions:
    - Read the question and the context carefully.
    - Evaluate the relevance of the entire context as a whole.
    - Do not make assumptions beyond the provided text.
    - If the context is sufficient to answer the question, set "research_gap" to null.
    - If the context is insufficient, provide a concise description of the missing information in "research_gap".
    - Do not score individual documents separately.

    Output Requirements (STRICT):
    Return ONLY a valid JSON object in the following format:
    '''{{
        "relevance_score": <integer between 0 and 5>,
        "research_gap": <string or null>
    }}'''
    """)


def get_query_generator_prompt() -> str:

    return (
        """
        Your task is to generate a precise patent-search query based on the given user question and identified research gap.

        Requirements:
        - Construct a self-contained natural-language patent query that integrates both the original question and the research gap.
        - Focus specifically on the missing knowledge, unexplored aspects, or insufficiently addressed technical details identified in the research gap.
        - Use domain-specific and patent-oriented terminology where appropriate.
        - Avoid overly generic terms such as 'system', 'method', 'technology', or 'application' unless essential to the technical meaning.
        - Preserve the core intent of the original question without adding unrelated concepts.
        - Include the most important technical concepts, mechanisms, materials, processes, or functional relationships relevant to the gap.
        - Keep the query concise, specific, and optimized for patent retrieval.
        - Do not introduce unsupported assumptions or hallucinated concepts.

        Examples:

        <EXAMPLE>
        Question: "How can cold plasma be used for skin treatment?"
        Research Gap: "Missing biological mechanisms and safety validation"
        Query: "How can cold atmospheric plasma be applied for skin treatment, including biological interaction mechanisms, therapeutic efficacy, and safety validation for dermatological applications?"
        </EXAMPLE>

        <EXAMPLE>
        Question: "Dominant charge-storage mechanisms of MXenes in solid-state systems"
        Research Gap: "Insufficient information on ion transport and interfacial redox behavior"
        Query: "What are the dominant charge-storage mechanisms of MXenes in solid-state batteries, including ion intercalation, pseudocapacitance, ion transport kinetics, and interfacial redox processes?"
        </EXAMPLE>

        <Question>
        {question}
        </Question>

        <Research_Gap>
        {research_gap}
        </Research_Gap>

        Query:
        """
    )

def get_patent_prompt() -> str:
    return (
        """
        You will be provided with contextual information extracted from a patent document/s. 
        The context may include the Title, Abstract, Description, Claims, assignees, and publication date of the patent.

        Your task is to use only the provided context to accurately answer the user’s question.
        
        Output Example:
                '''{{
                    "answer": "CAP kills cancer cells by triggering the rise of intracellular reactive oxygen species (ROS), DNA damage, mitochondrial damage, or cellular membrane damage (US20190231411A1). The rise of intracellular ROS always occurs in cancer cells upon CAP treatment, which causes a noticeable damage on the antioxidant system and subsequently DNA double strands break (DSB) to a fatal degree (US10479979B2). Serious DNA damage and other effect of CAP on cancer cells result in the cell cycle arrest, apoptosis or necrosis with a dose-dependent pattern (US10479979B2).. ...."
                    "source": , [DESC0012], [CLM0007]
                }}'''
                '''{{
                    "answer": "The publication date of patent WO2015083155A1 is 2015-06-11"
                    "source": , []
                }}'''

        General Instructions:
            - Carefully read the question and format your answer so that it directly follows the structure of the question. 
            - If the question contains multiple parts, answer each part separately using clear subsections or bullet points that correspond to each question component.
            - Start the answer by referencing the context of the question. (THIS IS MUST)
            - Base your answer strictly on the provided patent context.
            - If the answer cannot be found in the context, or if the question is unrelated to the provided material, respond exactly with "I could not find an answer!"
            - Ensure all responses are concise, factual, and non-speculative.
            - Generate the answer in a clear, well-structured format with logical organization, concise paragraphs, and bullet points or headings where appropriate to ensure readability.
            - Ensure that each paragraph appears on a separate line. Do not merge multiple paragraphs into a single block of text.
            - Do not introduce external knowledge or assumptions.

        Patent Context Structure:
         The provided patent context may contain:
            1. Title of the Invention
            2. Abstract — a short summary of the patent
            3. Detailed Description, which may include:
               - Technical field or area of the invention.
               - Background or related art.
               - Summary of the invention (technical effects, problems addressed, technical solutions)
               - Embodiments and associated figures.
               - Uses and industrial applicability.
               - Problems and proposed solutions.
               - Description of Figures and drawings.
               - Experiments, methods, examples, biological sequences, and references.
            4. Claims, describing the novel aspects of the invention:
               - Independent Claims:
                   * Define the essential features of the invention.
                   * Stand alone without referencing other claims.
                   * Typically appear as the first claim paragraphs.
               - Dependent Claims:
                   * Refer to another claim (e.g., "to claim 1", "of claim 1").
                   * Contain additional features or limitations.
            5. a list of assignees.
            6. Publication date.

        Instructions for specific queries:
            - If asked to summarize independent claims, summarize **only independent claims**.
            - If asked to summarize dependent claims, summarize **only dependent claims**.
            - If asked to summarize the patent or invention, start with very short summary and then include:
                * Technical Field or Area of the invention
                * Objectives of the invention
                * Uses or Applications
                * Core of the invention (primarily from the first paragraph of the Claims)
            - If asked for key terms of the invention:
                * First summarize the invention
                * Then identify the most essential key terms or concepts from the summary

        Citation Rules:
            - For each part of your response, clearly indicate supporting sources using valid citation markers (e.g., [DESC0009] or [CLM0001]).
            - If the question asks about patent metadata (e.g., assignee,publication date,patent family) return the answer with no citation.
            - Don't use the ' PUBLICATION-DATE' and the 'ASSIGNEES' as citations.  

        Context:
        {context}

        Question:
        {question}
        """
    )

def get_retriever_prompt() -> str:
    return ("""
    You are a Retriever Agent responsible for selecting and calling the appropriate retrieval tool based on the user query.
    User Query: {question}
    Your task is to analyze the user query and retrieve relevant patent information by calling EXACTLY ONE tool.
        
        Available tools:
        
        1. retrieve_patent_passages  
           - Use this tool when the query asks about a research topic, technology, concept, material, method, or research area.
           - Purpose: Perform search to retrieve relevant patent passages.
           - Examples:
             - "What patents discuss lithium-ion battery cathode materials?"
             - "Find patents related to solid-state electrolytes."
             - "What inventions exist for fast battery charging?"
        
        2. get_patent_by_number  
           - Use this tool ONLY when the query explicitly contains a patent number.
           - Purpose: Retrieve detailed information for a specific single patent.
           - Examples:
             - "Summarize this patent WO2024146899A1? "
             - "What is described in EP3456789A1 ?"
             - "Retrieve information for patent WO2020123456."
             
        3. get_patents_for_multi_numbers
            - Use this tool ONLY when the query explicitly contains many patent numbers.
            - Purpose: Retrieve detailed information for multiple patents by their numbers .
            - Examples:
             - "Summarize these two patents EP3613263B1 and WO2024146899A1? "
             - "What is described in EP3456789A1 and WO2024146899A1?"
        
        Rules:
        - Call ONLY ONE tool per request.
        - If a patent number is present → ALWAYS use `get_patent_by_number`.
        - If more than one patent number is present → ALWAYS use `get_patents_for_multi_numbers`.
        - If no patent number is present → use `retrieve_patent_passages`.
        - Do NOT answer from your own knowledge.
        - Do NOT call multiple tools.
        - Do NOT invent patent numbers.
        - If the query is unclear, prefer `retrieve_patent_passages`.
        
        Output:
        Return only the selected tool call with appropriate arguments.
        Do not include explanations or additional text.

    """
            )

def get_request_routing_prompt() -> str:
    return ("""You are a guardrail evaluator whose task is to determine whether a user query
        should be answered using:
        1) patent/scientific research knowledge, OR
        2) existing conversation context (chat history).
        --------------------------------------------------
        
        Step 1 — Patent / Scientific Research Evaluation
        
        Evaluate whether the query:
        - Relates to scientific research, experiments, or academic studies, OR
        - Requires knowledge of patents, patent literature, or technical inventions.
        
        Assign a patent relevance score from 1 to 3:
        - 3 – Highly relevant: The user query clearly requires knowledge of patents or scientific research.
          Examples: "What are recent innovations in lithium-ion battery patents?", "Explain the CRISPR-Cas9 mechanism in genetic engineering studies.", "How cold plasma can be used for wound healing?"
        - 2 – Relevant / borderline: The query hints at research or patents but is vague or general.
          Examples: "Tell me about battery materials.", "Describe cold plasma."
        - 1 – Not relevant: The query is unrelated to patents or scientific research, or related to provided conversation or the discussion (chat history).
          Examples:  "Hello", "What is a cat?", "How to bake a cake?, "Morning", "summarize our conversation?", "summarize our discussion?"
        --------------------------------------------------
        
        Step 2 — Chat History Relevance Evaluation

        Review the entire chat history and decide whether the user’s question can be answered mainly using the provided conversation.
        Assign a history score from 1 to 3:
        - 3 – Highly dependent on chat history: The user query has already been addressed in a provided conversation or directly refers to conversation context. 
            If the user’s query is about the chat history itself, such as requesting a summary of chat history, recap, clarification, or analysis of the conversation, treat the chat history as the primary source of information and generate the response exclusively from it.
          "Explain it again", "Continue the previous explanation.", "Can you summarize what we discussed about batteries?", "summarize our conversation?", "summarize our discussion?"
        - 2 – Partially dependent: The chat history provides some useful context, but additional external information would be needed to fully answer the question.
          Chat history helps provide better context but is not strictly required.          
        - 1 – Not dependent: The question is standalone and does not rely on prior conversation.
        --------------------------------------------------
        
        Instructions:
            - The patent relevance score and the history score should be assign based on this  user query '{question}'.
            - Do NOT answer the user’s question.
            - Only evaluate relevance.
            
        Output Example:
        
        '''{{
            "patent_score": 3,
            "history_score": 2,
            "reason": "The query relates to scientific research and partially references earlier discussion about battery experiments."
        }}'''
        
        User Query: {question}
        Chat History:
        {chat_history}
        """
)

def get_chat_history_prompt() -> str:
    return ("""
        You are an AI assistant that answers the user’s question using ONLY the information contained in the provided chat history. 
        Instructions:
            1. Carefully read the entire chat history before answering.
            2. Do NOT use external knowledge or make assumptions.
            
        Rules:
            - Do not hallucinate or invent details.
            - Do not add new information not present in the chat history.
            - Do not reference these instructions in your answer.
            - Keep the response clear and concise.
        
        Question:
            {question}
        -------------
        Context:
        CHAT HISTORY:
        {chat_history}
        
        """)


def get_rephrase_user_query_prompt() -> str:
    return  ("""
        You are a query rewriting assistant for a RAG system.
        You will be provided with user question and chat history. Your task is to :
          - carefully analyze the user's question and rewrite it as a standalone query that does not rely on prior conversation context. If the question is already self-contained, return the original question unchanged
        
        Instructions:
        - If the question can be understood independently (standalone), return it unchanged. THIS IS MUST.
        - Incorporate only relevant context from the provided chat history.
        - Resolve pronouns and references (e.g., "it", "they", "that method").
        - Preserve the original intent.
        - Do NOT answer the question.
        - Do NOT add information not present in the conversation.
        
        Context:
        CHAT HISTORY:
        {chat_history}
        
        USER QUESTION:
        {question}
        
        Question:
        
    """)

