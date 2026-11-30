import re
from collections import defaultdict
import time
from typing import Any, Dict, Iterable, Iterator, Optional, Union
import sys
import logging

sys.path.append("..")
import streamlit as st

from src.graph.agentic_rag_orch import run_agentic_rag
from src.memory.agent_memory import delete_all_chat_history_for_user

logging.basicConfig(filename='agentic_rag_service_logs.log', filemode='a',
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                    level=logging.INFO,
                    datefmt='%d-%b-%y %H:%M:%S')

def extract_citation_sources(citations: list, context: str) -> dict:
    """
    Extract text segments from a context corresponding to given citations.

    Args:
        citations (list): List of citation identifiers (e.g., ["AB001", "CLM0001"]).
        context (str): Free text containing labeled sections like [AB001] text...

    Returns:
        dict: Mapping of citation -> corresponding text found in the context.
              If a citation appears multiple times, all occurrences are returned
              as a list.
    """

    results = defaultdict(list)
    # regex to capture [CITATION] text until next [CITATION] or end
    pattern = re.compile(r"\[(.*?)\]\s*(.*?)(?=\n\s*\[|$)", re.DOTALL)
    for match in pattern.finditer(context):
        key = match.group(1).strip()
        text = match.group(2).strip()

        if key in citations:
            results[key].append(text)

    return dict(results)


def call_rag(user_id: str, question: str):
    """
    Replace this stub with your real implementation.

    Must either:
      - yield chunks (strings or dict events), and finally return a dict, OR
      - return a dict directly
    """
    # --- stub non-streaming response ---
    for word in ["Searching and thinking.......\n", "Generating response.....\n"]:
        time.sleep(0.5)
        yield word
    rag_response = run_agentic_rag(user_id, question)
    #print(rag_response)
    return rag_response



# ---------------------------------------------------------------------
# 2) STREAM NORMALIZER
# ---------------------------------------------------------------------
def _is_iterator(obj: Any) -> bool:
    return hasattr(obj, "__iter__") and hasattr(obj, "__next__")


def run_rag_streaming(user_id: str, question: str):
    try:
        result = call_rag(user_id, question)

        if _is_iterator(result):
            final_data = None

            while True:
                try:
                    ev = next(result)
                except StopIteration as stop:
                    if stop.value is not None:
                        final_data = stop.value
                    break

                if isinstance(ev, str):
                    yield {"type": "token", "text": ev}
                elif isinstance(ev, dict):
                    final_data = ev

            if final_data is None:
                final_data = {"question": question, "answer": "", "sources": []}

            yield {"type": "final", "data": final_data}
            return

        if isinstance(result, dict):
            answer_text = str(result.get("answer", ""))
            for ch in answer_text:
                yield {"type": "token", "text": ch}
                time.sleep(0.01)

            yield {"type": "final", "data": result}
            return

    except Exception as e:
        yield {"type": "error", "message": str(e)}


# ---------------------------------------------------------------------
# 3) STREAMLIT UI
# ---------------------------------------------------------------------
st.set_page_config(page_title="Agentic PatentQA", page_icon="🤖")
st.title(" 🤖 Agentic PatentQA")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "user_id" not in st.session_state:
    st.session_state.user_id = ""

# Sidebar
with st.sidebar:
    st.subheader("Settings")
    st.session_state.user_id = st.text_input(
        "User ID",
        value=st.session_state.user_id,
        placeholder="e.g. user-123",
    )

    if st.button("Clear chat"):
        postgres_params = {
            "host": "",
            "port": 5432,
            "dbname": "",
            "user": "",
            "password": "",
        }
        #remove all chat history for the user
        if st.session_state.user_id:
            delete_all_chat_history_for_user(conn_params=postgres_params,
                                             user_ID=st.session_state.user_id,
                                             table_name="")

        st.session_state.messages = []
        st.rerun()

# Render chat history
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

        # ✅ Display sources as free text line-by-line
        #if m.get("sources"):
            #st.markdown("**Sources:**")
            #citation_sources = extract_citation_sources(m["sources"], m["context"])
            #for src in m["sources"]:
                #st.markdown(f"- {src}")


prompt = st.chat_input("Ask a question...")

if prompt:
    user_id = st.session_state.user_id.strip()
    if not user_id:
        st.error("Please enter a User-ID in the sidebar.")
        st.stop()

    # Save user message
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    # Assistant response
    with st.chat_message("assistant"):
        # 🔹 Status line
        status_placeholder = st.empty()
        status_placeholder.info("🔎 Retrieving information...")

        answer_placeholder = st.empty()
        streamed_text = ""
        final_payload: Dict[str, Any] = {}
        first_token = False

        for event in run_rag_streaming(user_id, prompt):

            if event["type"] == "token":

                if not first_token:
                    status_placeholder.info("🧠 Generating answer...")
                    first_token = True

                streamed_text += event["text"]
                answer_placeholder.markdown(streamed_text)

            elif event["type"] == "final":
                final_payload = event["data"]

                answer = final_payload.get("answer", streamed_text)
                answer_placeholder.markdown(answer)

                status_placeholder.success("✅ Done")

                # ✅ Show sources as plain text
                #sources = final_payload.get("sources", [])
                #if sources:
                    #st.markdown("**Sources:**")
                    #for src in sources:
                        #st.markdown(f"- {src}")

            elif event["type"] == "error":
                status_placeholder.error("❌ Error")
                answer_placeholder.error(event["message"])

        # Save assistant message (WITHOUT context)
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": final_payload.get("answer", streamed_text),
                "sources": final_payload.get("sources", []),
            }
        )