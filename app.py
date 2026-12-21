import time
from concurrent.futures import ThreadPoolExecutor

import streamlit as st
from src.generation.rag_generator import RAGGenerator


st.set_page_config(
    page_title="OpenKnowledge AI",
    layout="centered"
)

ORGANIZATIONS = {
    "All documentation": "all",
    "Python": "python",
    "FastAPI": "fastapi",
    "PyTorch": "pytorch",
    "Scikit-learn": "scikit-learn"
}


@st.cache_resource
def load_generator():

    worker = ThreadPoolExecutor(max_workers=1)

    try:
        generator = worker.submit(RAGGenerator).result()
    except Exception:
        worker.shutdown(wait=True)
        raise

    return worker, generator


def display_answer(message):

    st.markdown(message["answer"])

    st.caption(
        f'Response time: {message["elapsed"]:.2f} seconds'
    )

    if message["sources"]:

        with st.expander("Retrieved sources"):

            for source in message["sources"]:

                st.link_button(
                    f'[{source["id"]}] {source["title"]}',
                    source["url"]
                )


st.title("OpenKnowledge AI")

st.caption(
    "AI-powered technical documentation assistant"
)

with st.sidebar:

    organization = st.selectbox(
        "Select documentation",
        list(ORGANIZATIONS)
    )

    if st.button("Clear chat"):
        st.session_state.messages = []

    st.caption("Each question is answered independently.")


if "messages" not in st.session_state:
    st.session_state.messages = []


for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        if message["role"] == "user":
            st.text(message["question"])
            st.caption(message["organization"])

        else:
            display_answer(message)


question = st.chat_input(
    "Ask a technical question...",
    max_chars=2000
)


if question and question.strip():

    question = question.strip()

    st.session_state.messages.append({
        "role": "user",
        "question": question,
        "organization": organization
    })

    with st.chat_message("user"):
        st.text(question)
        st.caption(organization)

    with st.chat_message("assistant"):

        try:

            with st.spinner("Loading retrieval models..."):
                worker, generator = load_generator()

            with st.spinner("Searching documentation..."):

                start = time.perf_counter()

                result = worker.submit(
                    generator.generate,
                    question,
                    ORGANIZATIONS[organization]
                ).result()

                elapsed = time.perf_counter() - start

            message = {
                "role": "assistant",
                "answer": result["answer"],
                "sources": result["sources"],
                "elapsed": elapsed
            }

            display_answer(message)

            st.session_state.messages.append(message)

        except Exception as error:

            st.error(
                f"Unable to generate an answer: "
                f"{type(error).__name__}"
            )