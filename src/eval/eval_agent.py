# Copyright 2026 FIZ-Karlsruhe (Mustafa Sofean)

import asyncio
import json
import time
import traceback
import os
import csv
import re


from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent

from src.eval.eval_metrics import RAGCorrectnessResult
from src.eval.eval_prompt import get_rag_correctness_prompt
from src.llm.llm_client import LLMClientFactory
from src.configs.llm_config import LLMConfig

from dotenv import load_dotenv
# Load environment variables
load_dotenv()



async def evaluate_rag_answer(llm_model, question, expected_answer, rag_response):
    """
    Evaluate the Rage response with a given answer
    :param llm_model:
    :param question:
    :param expected_answer:
    :param rag_response:
    :return:
    """
    try:
        system_prompt = "You are an impartial judge evaluating RAG responses."
        rag_correctness_prompt = get_rag_correctness_prompt()
        user_prompt = rag_correctness_prompt.format(question=question, expected_answer=expected_answer,
                                                    rag_response=rag_response)
        memory_checkpointer = InMemorySaver()  # in RAM
        agent = create_agent(model=llm_model,
                             system_prompt=system_prompt,
                             checkpointer=memory_checkpointer,
                             response_format=RAGCorrectnessResult,
                             )
        # thread_id groups messages and state that belong to the same conversation.
        config = {
            "configurable": {
                "thread_id": "MSO_0"
            }
        }
        response = await agent.ainvoke(
            input={"messages": [{"role": "user", "content": user_prompt}]},
            config=config,
        )
        print(response['messages'][-1].content)
        await asyncio.sleep(0.2)
        return json.loads(response['messages'][-1].content)

    except Exception as e:
        tb = traceback.format_exc()
        print(f"An error occurred during executing the evaluation agent: {str(e)} {tb}")

    return None

async def evaluate_rag_answer_(llm_model, question, expected_answer, rag_response):
    """
    Evaluate the Rage response with a given answer
    :param llm_model:
    :param question:
    :param expected_answer:
    :param rag_response:
    :return:
    """
    try:
        system_prompt = "You are an impartial judge evaluating RAG responses."
        rag_correctness_prompt = get_rag_correctness_prompt()
        user_prompt = rag_correctness_prompt.format(question=question, expected_answer=expected_answer,
                                                    rag_response=rag_response)
        memory_checkpointer = InMemorySaver()  # in RAM
        agent = create_agent(model=llm_model,
                             system_prompt=system_prompt,
                             checkpointer=memory_checkpointer,
                             response_format=RAGCorrectnessResult,
                             )
        # thread_id groups messages and state that belong to the same conversation.
        config = {
            "configurable": {
                "thread_id": "MSO_0"
            }
        }
        response = await agent.ainvoke(
            input={"messages": [{"role": "user", "content": user_prompt}]},
            config=config,
        )
        # Extract correctness_score
        score_match = re.search(r'correctness_score=(\d+)', response['messages'][-1].content)
        correctness_score = int(score_match.group(1)) if score_match else None

        # Extract reasoning
        reasoning_match = re.search(r'reasoning="(.*?)"', response['messages'][-1].content, re.DOTALL)
        reasoning = reasoning_match.group(1) if reasoning_match else None
        #await asyncio.sleep(5)
        time.sleep(10)
        print(correctness_score)
        return {
            "correctness_score": correctness_score,
            "reasoning": reasoning
        }

    except Exception as e:
        tb = traceback.format_exc()
        print(f"An error occurred during executing the evaluation agent: {str(e)} {tb}")

    return None


async def evaluate_rag_quality(llm_model, question, context, answer):
    """
    Evaluate the Rage quality with a given answer and context
    :param llm_model:
    :param question:
    :param context:
    :param answer:
    :return:
    """
    try:
        system_prompt = "You are an impartial expert evaluator judging the quality of RAG system outputs based on correctness, relevance, and faithfulness to the provided context."
        rag_correctness_prompt = get_rag_correctness_prompt()
        user_prompt = rag_correctness_prompt.format(question=question, context=context, answer=answer)
        memory_checkpointer = InMemorySaver()
        agent = create_agent(model=llm_model,
                             system_prompt=system_prompt,
                             checkpointer=memory_checkpointer,
                             #response_format=RAGCorrectnessResult,
                             )
        # thread_id groups messages and state that belong to the same conversation.
        config = {
            "configurable": {
                "thread_id": "MSO_0"
            }
        }
        response = await agent.ainvoke(
            input={"messages": [{"role": "user", "content": user_prompt}]},
            config=config,
        )
        return response['messages'][-1].content

    except Exception as e:
        tb = traceback.format_exc()
        print(f"An error occurred during executing the evaluation agent: {str(e)} {tb}")

    return None


async def evaluate_rag_answer_with_csv(llm_model, input_file, output_file, evaluate_rag_answer_):
    """
    Reads input CSV, evaluates each row with `evaluate_rag_answer`,
    and saves results with correctness_score and reasoning to output CSV.
    Skips rows with empty or None raw_answer or rag_answer and handles exceptions.
    """
    skipped_rows = 0
    processed_rows = 0

    fieldnames = ['ID', 'PNK', 'question', 'raw_answer', 'rag_answer', 'correctness_score', 'reasoning']

    # Open output file once
    with open(output_file, 'w', newline='', encoding='utf-8') as outfile:
        writer = csv.DictWriter(outfile, fieldnames=fieldnames)
        writer.writeheader()

        # Read input CSV row by row
        with open(input_file, newline='', encoding='utf-8') as infile:
            reader = csv.DictReader(infile)
            for row in reader:
                question = row.get('question')
                raw_answer = row.get('raw_answer')
                rag_answer = row.get('rag_answer')
                print("The current processing document is ", row.get('PNK'))

                # Skip empty answers
                if not raw_answer or not rag_answer:
                    skipped_rows += 1
                    print(f"Skipping row ID={row.get('ID')} due to empty raw_answer or rag_answer.")
                    continue

                try:
                    evaluation = await evaluate_rag_answer_(llm_model, question, raw_answer, rag_answer)
                    output_row = {
                        'ID': row.get('ID'),
                        'PNK': row.get('PNK'),
                        'question': row.get('question'),
                        'raw_answer': raw_answer,
                        'rag_answer': rag_answer,
                        'correctness_score': evaluation.get('correctness_score'),
                        'reasoning': json.dumps(evaluation.get('reasoning'))
                    }
                    writer.writerow(output_row)
                    processed_rows += 1
                except Exception as e:
                    skipped_rows += 1
                    print(f"Error evaluating row ID={row.get('ID')}: {e}")
                    continue



if __name__ == "__main__":
    openai_api_key = os.getenv('OPENAI_API_KEY')


    ### Openai #####
    openai_config = LLMConfig(
        provider="openai",
        model="gpt-4o-mini",
        # base_url="http://localhost:8000/v1",
        temperature=0.0,
        api_key=openai_api_key,
    )
    ### CHATAI_API - saia-api #####
    chatai_api_key = os.getenv('CHATAI_API_KEY')
    chatai_api_url = os.getenv('CHATAI_API_URL')
    chatai_model = "openai-gpt-oss-120b"
    chatai_model_ ="llama-3.3-70b-instruct" # "mistral-large-3-675b-instruct-2512" #"llama-3.3-70b-instruct" #"meta-llama-3.1-8b-instruct" #mistral-large-3-675b-instruct-2512
    chatai_config = LLMConfig(
        provider="saia-api",
        model=chatai_model_,
        base_url=chatai_api_url,
        temperature=0.0,
        api_key=chatai_api_key,
    )
    llm = LLMClientFactory.create_llm_client(chatai_config)
    question = "What method can provide real‑time detection of partial or full clogging in a direct‑metal‑deposition nozzle?"
    expected_answer = "Mount temperature sensors on the inner and outer surfaces of the deposition tip, continuously feed their readings to a controller programmed with an acceptable temperature‑rise threshold, and trigger an alarm, warning display, or controlled shutdown when the measured tip temperature exceeds that limit, thereby detecting clogs early."
    rag_response = "A direct metal deposition nozzle can be monitored by measuring the temperature of the deposition tip, using sensors such as thermocouples on the inner and outer nozzle tips connected to a controller that detects a predetermined rise in tip temperature. This real-time temperature monitoring enables detection of even partial clogging and can trigger an alarm, warning, or controlled shutdown to prevent nozzle damage and maintain deposition quality (US6423926B1)."

    #eval_response = asyncio.run(evaluate_rag_answer(llm_model=llm,
                                       # question=question,
                                        #expected_answer=expected_answer,
                                        #rag_response=rag_response)
                                #)
    asyncio.run(evaluate_rag_answer_with_csv(llm,
                                             "data/rag_output/pt_rag_llama_.csv",
                                             "data/rag_eval/llama_70b/pt_rag_eval_llama.csv",
                                             evaluate_rag_answer_))

    #if eval_response:
        #eval_response_json = json.loads(eval_response)
        #print(eval_response.get('correctness_score'))
        #print(eval_response.get("reasoning"))


