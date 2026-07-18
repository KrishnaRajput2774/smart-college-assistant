import os
from typing import TypedDict, Annotated, Literal

import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

# --------------------------------------------------------------------------
# Page config
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="College Assistant",
    page_icon="🎓",
    layout="centered",
)

PROGRAMMES = ["BCA", "BBA", "B.Com (H)"]


# --------------------------------------------------------------------------
# Cached resources (built once, reused across reruns)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading embeddings model...")
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


@st.cache_resource(show_spinner=False)
def build_retriever(path_to_pdf: str):
    embeddings = get_embeddings()
    loader = PyPDFLoader(path_to_pdf)
    document = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(document)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore.as_retriever(search_kwargs={"k": 4})


@st.cache_resource(show_spinner="Setting up the assistant...")
def build_workflow():
    academic_retriever = build_retriever("academics_handbook.pdf")
    fee_retriever = build_retriever("fee_structure.pdf")
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.4)

    class State(TypedDict):
        messages: Annotated[list, add_messages]
        programme: str
        query_type: str
        retrieved_context: str

    def classifier_node(state: State):
        last_msg = state["messages"][-1].content
        prompt = (
            "Classify the following student query into exactly one category: "
            "'academic', 'fee', or 'general'.\n\n"
            "Use 'academic' for questions about attendance, exams, grading, credits, "
            "promotion, course structure, summer training, or degree requirements.\n"
            "Use 'fee' for questions about tuition, payment, refund, late charges, "
            "scholarships, or any money-related topic.\n"
            "Use 'general' for greetings, casual talk, or anything not related to "
            "the college rules or fee.\n\n"
            f"Query: {last_msg}\n\n"
            "Return only one word: academic, fee, or general."
        )
        response = llm.invoke(prompt)
        category = response.content.strip().lower()
        if "fee" in category:
            category = "fee"
        elif "academic" in category:
            category = "academic"
        else:
            category = "general"
        return {"query_type": category}

    def academic_rag_node(state: State) -> dict:
        user_query = state["messages"][-1].content
        docs = academic_retriever.invoke(user_query)
        context = "\n\n".join([doc.page_content for doc in docs])
        return {"retrieved_context": context}

    def fee_rag_node(state: State) -> dict:
        user_query = state["messages"][-1].content
        docs = fee_retriever.invoke(user_query)
        context = "\n\n".join([doc.page_content for doc in docs])
        return {"retrieved_context": context}

    def general_rag_node(state: State) -> dict:
        return {"retrieved_context": "NO_RETRIEVAL_NEEDED"}

    def response_node(state: State) -> dict:
        context = state["retrieved_context"]
        programme = state.get("programme", "Unknown")
        query = state["messages"][-1].content
        if context == "NO_RETRIEVAL_NEEDED":
            prompt = (
                f"You are a friendly college assistant talking to a {programme} student. "
                f"Answer this question using your own general knowledge:\n\n{query}"
            )
        else:
            prompt = (
                f"You are a college assistant helping a {programme} student. "
                f"Use the following context from the official college documents to answer "
                f"the question accurately. If the context mentions specific figures for "
                f"different programmes, highlight the one relevant to {programme} if possible.\n\n"
                f"Context:\n{context}\n\n"
                f"Question: {query}\n\n"
                f"Give a clear, friendly, and precise answer."
            )
        response = llm.invoke(prompt)
        return {"messages": [("ai", response.content.strip())]}

    def router(state: State) -> Literal["fee", "academic", "general"]:
        query_type = state["query_type"]
        if query_type == "fee":
            return "fee"
        elif query_type == "academic":
            return "academic"
        else:
            return "general"

    graph = StateGraph(State)
    graph.add_node("classifier_node", classifier_node)
    graph.add_node("academic_rag_node", academic_rag_node)
    graph.add_node("fee_rag_node", fee_rag_node)
    graph.add_node("general_rag_node", general_rag_node)
    graph.add_node("response_node", response_node)

    graph.add_edge(START, "classifier_node")
    graph.add_conditional_edges(
        "classifier_node",
        router,
        {
            "fee": "fee_rag_node",
            "academic": "academic_rag_node",
            "general": "general_rag_node",
        },
    )
    graph.add_edge("fee_rag_node", "response_node")
    graph.add_edge("academic_rag_node", "response_node")
    graph.add_edge("general_rag_node", "response_node")
    graph.add_edge("response_node", END)

    return graph.compile()


# --------------------------------------------------------------------------
# Sidebar - programme selection
# --------------------------------------------------------------------------
with st.sidebar:
    st.title("🎓 College Assistant")
    st.caption("Ask me about academics, fees, or anything else.")

    st.markdown("### Your Programme")
    programme = st.radio(
        "Select your programme",
        PROGRAMMES,
        index=PROGRAMMES.index(st.session_state.get("programme", "BCA")),
        label_visibility="collapsed",
    )
    st.session_state["programme"] = programme

    st.divider()
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state["chat_history"] = []
        st.rerun()

    with st.expander("ℹ️ About"):
        st.write(
            "This assistant routes your question to the right knowledge "
            "source — the academics handbook, the fee structure, or "
            "general knowledge — before answering."
        )


# --------------------------------------------------------------------------
# Main chat area
# --------------------------------------------------------------------------
st.title("💬 College Assistant")
st.caption(f"Currently set up for **{programme}** students.")

if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

# Render past messages
for role, content in st.session_state["chat_history"]:
    avatar = "🧑" if role == "human" else "🎓"
    with st.chat_message(role, avatar=avatar):
        st.markdown(content)

# Chat input
user_query = st.chat_input("Ask about attendance, fees, exams...")

if user_query:
    st.session_state["chat_history"].append(("human", user_query))
    with st.chat_message("human", avatar="🧑"):
        st.markdown(user_query)

    with st.chat_message("ai", avatar="🎓"):
        with st.spinner("Thinking..."):
            try:
                workflow = build_workflow()
                result = workflow.invoke(
                    {
                        "programme": programme,
                        "messages": [("human", user_query)],
                    }
                )
                answer = result["messages"][-1].content
            except Exception as e:
                answer = f"⚠️ Something went wrong: {e}"
        st.markdown(answer)

    st.session_state["chat_history"].append(("ai", answer))