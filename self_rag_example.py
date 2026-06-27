import os
import streamlit as st
import pdfplumber

from dotenv import dotenv_values
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ==========================================
# Environment
# ==========================================

env_path = os.path.join(os.path.dirname(__file__), ".env")
config = dotenv_values(env_path)

OPENAI_API_KEY = config.get("OPENAI_API_KEY")

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=OPENAI_API_KEY)

embeddings = OpenAIEmbeddings(api_key=OPENAI_API_KEY)

# ==========================================
# PDF Reader
# ==========================================


def read_pdf(file):

    text = ""

    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            text += (page.extract_text() or "") + "\n"

    return text


# ==========================================
# Build Vector Store
# ==========================================


def build_db(text):

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200
    ).split_text(text)

    return FAISS.from_texts(chunks, embeddings)


# ==========================================
# Retrieve Context
# ==========================================


def retrieve_context(question, db):

    docs = db.similarity_search(question, k=4)

    context = "\n\n".join(doc.page_content for doc in docs)

    prompt = f"""
Question:
{question}

Context:
{context}

Can this context answer the question?

Reply ONLY YES or NO.
"""

    relevance = llm.invoke(prompt).content.strip().upper()

    return docs, context, relevance


# ==========================================
# Rewrite Question
# ==========================================


def rewrite_question(question):

    prompt = f"""
Rewrite the user's question so it better matches
language found in company documents.

Examples:

When do employees start work?
-> What are the company working hours?

Can I work remotely?
-> Does the company have a work-from-home policy?

How many vacation days do I get?
-> What is the leave policy?

Question:
{question}

Return ONLY the rewritten question.
"""

    return llm.invoke(prompt).content.strip()


# ==========================================
# Generate Answer
# ==========================================


def generate_answer(question, context):

    prompt = f"""
You are answering questions from a company document.

Question:
{question}

Context:
{context}

Instructions:
- Use ONLY the context.
- If answer exists, answer clearly.
- Simple inference is allowed.
- If answer is unavailable, reply exactly:

I could not find the answer in the document.

Answer:
"""

    return llm.invoke(prompt).content.strip()


# ==========================================
# Grounding Check
# ==========================================


def check_grounding(question, context, answer):

    prompt = f"""
Question:
{question}

Context:
{context}

Answer:
{answer}

Is the answer supported by the context
or a reasonable inference from it?

Reply ONLY YES or NO.
"""

    return llm.invoke(prompt).content.strip().upper()


# ==========================================
# Self RAG
# ==========================================

# ==========================================
# Self RAG
# ==========================================


def self_rag(question, db):

    original_question = question
    rewritten_question = None

    # ---------- First Retrieval ----------
    docs, context, relevance = retrieve_context(question, db)

    # ---------- Rewrite if Retrieval is Poor ----------
    if relevance == "NO":

        rewritten_question = rewrite_question(question)

        docs, context, relevance = retrieve_context(
            rewritten_question,
            db,
        )

    MAX_RETRIES = 3

    grounded = "NO"
    answer = ""

    # ---------- Grounding Feedback Loop ----------
    for attempt in range(MAX_RETRIES):

        answer = generate_answer(original_question, context)

        grounded = check_grounding(
            original_question,
            context,
            answer,
        )

        if grounded == "YES":
            break

        # If answer is not grounded,
        # retrieve better context again

        search_query = rewritten_question or original_question

        docs, context, relevance = retrieve_context(
            search_query,
            db,
        )

    # ---------- Still not grounded ----------
    if grounded != "YES":

        answer = "I could not find a reliable answer " "in the uploaded document."

    return (
        answer,
        relevance,
        grounded,
        docs,
        rewritten_question,
        context,
    )


# def self_rag(question, db):

#     original_question = question
#     rewritten_question = None

#     docs, context, relevance = retrieve_context(question, db)

#     if relevance == "NO":

#         rewritten_question = rewrite_question(question)

#         docs, context, relevance = retrieve_context(rewritten_question, db)

#     answer = generate_answer(original_question, context)

#     grounded = check_grounding(original_question, context, answer)

#     return (answer, relevance, grounded, docs, rewritten_question, context)


# ==========================================
# Streamlit UI
# ==========================================

st.set_page_config(page_title="Beginner Self-RAG Chatbot", layout="wide")

st.title("🤖Self-RAG Chatbot")

file = st.file_uploader("Upload PDF", type=["pdf"])

if file:

    with st.spinner("Reading PDF..."):
        text = read_pdf(file)

    with st.spinner("Building Vector DB..."):
        db = build_db(text)

    question = st.text_input("Ask a Question")

    if st.button("Get Answer") and question:

        with st.spinner("Thinking..."):

            answer, relevance, grounded, docs, rewritten_question, context = self_rag(
                question, db
            )

        if rewritten_question:

            st.info(f"🔄 Rewritten Question: {rewritten_question}")

        st.subheader("Answer")
        st.write(answer)

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Relevant", relevance)

        with col2:
            st.metric("Grounded", grounded)

        st.subheader("Retrieved Context")

        st.text_area("Context", context, height=250)

        st.subheader("Source Chunks")

        for i, doc in enumerate(docs, start=1):

            with st.expander(f"Chunk {i}"):
                st.write(doc.page_content)
