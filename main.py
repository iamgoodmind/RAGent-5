import streamlit as st
import os
from dotenv import load_dotenv
from agno.agent import Agent
from agno.embedder.openai import OpenAIEmbedder
from agno.knowledge.url import UrlKnowledge
from agno.models.openai import OpenAIChat
from agno.vectordb.lancedb import LanceDb, SearchType

# Load environment variables
load_dotenv()

# Page Setup
st.set_page_config(
    page_title="RAG-GPT5 + Agno",
    page_icon="🧠",
    layout="wide"
)

# Main Title
st.title("🧠 RAG-GPT5 + Agno")
st.markdown("""
Your **AI-powered Knowledge Assistant** — powered by the **Agno framework**  
and **OpenAI GPT-5** for intelligent, context-aware answers.

**With this app, you can:**
- 🔍 **Ingest & Index** knowledge from web pages into **LanceDB**
- 📚 **Search & Retrieve** contextually relevant data using semantic search
- 🧠 **Generate** accurate, structured responses with GPT-5

💡 *Pro Tip:* Add your own sources and try multi-step, complex queries.
""")

# Sidebar
with st.sidebar:
    st.header("⚙️ Configuration")

    openai_key = st.text_input(
        "🔑 OpenAI API Key",
        type="password",
        value=os.getenv("OPENAI_API_KEY", ""),
        help="Get your API key from https://platform.openai.com/"
    )

    st.subheader("🌍 Knowledge Sources")
    new_url = st.text_input(
        "Add URL",
        placeholder="https://docs.agno.com/introduction",
        help="Paste a URL to include it in your knowledge base"
    )

    if st.button("➕ Add URL to Knowledge", type="primary"):
        if new_url:
            st.session_state.urls_to_add = new_url
            st.success(f"✅ Added: {new_url}")
        else:
            st.error("⚠️ Please enter a valid URL.")

if openai_key:

    @st.cache_resource(show_spinner="📦 Loading knowledge base...")
    def load_knowledge() -> UrlKnowledge:
        kb = UrlKnowledge(
            urls=["https://docs.agno.com/introduction/agents.md"],
            vector_db=LanceDb(
                uri="tmp/lancedb",
                table_name="rag_knowledge_store",
                search_type=SearchType.vector,
                embedder=OpenAIEmbedder(api_key=openai_key),
            ),
        )
        kb.load(recreate=True)
        return kb

    @st.cache_resource(show_spinner="🤖 Initializing GPT-5 Agent...")
    def load_agent(_kb: UrlKnowledge) -> Agent:
        return Agent(
            model=OpenAIChat(id="gpt-5-nano", api_key=openai_key),
            knowledge=_kb,
            search_knowledge=True,
            instructions=[
                "Always search the knowledge base before answering.",
                "Give concise, well-structured markdown answers.",
                "Use bullet points, sections, and clear headings.",
                "Only include factual info from indexed sources."
            ],
            markdown=True,
        )

    knowledge = load_knowledge()
    agent = load_agent(knowledge)

    if knowledge.urls:
        st.sidebar.markdown("**📚 Current Sources:**")
        for idx, url in enumerate(knowledge.urls, start=1):
            st.sidebar.markdown(f"{idx}. {url}")

    if hasattr(st.session_state, 'urls_to_add') and st.session_state.urls_to_add:
        with st.spinner("🔄 Indexing new content..."):
            knowledge.urls.append(st.session_state.urls_to_add)
            knowledge.load(recreate=False, upsert=True, skip_existing=True)
        st.success(f"✅ Successfully loaded: {st.session_state.urls_to_add}")
        del st.session_state.urls_to_add
        st.rerun()

    st.divider()
    st.subheader("💬 Ask Me Anything")

    st.markdown("**Quick Prompts:**")
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("📄 What is Agno?", use_container_width=True):
            st.session_state.query = "What is Agno and how do Agents work?"
    with col2:
        if st.button("🤝 Multi-Agent Systems", use_container_width=True):
            st.session_state.query = "Explain the concept of Multi-Agent Systems in Agno."
    with col3:
        if st.button("🛠 Build a RAG system", use_container_width=True):
            st.session_state.query = "Give me a step-by-step guide to building a RAG system."

    query = st.text_area(
        "💡 Enter your question:",
        value=st.session_state.get("query", "Tell me about AI Agents."),
        height=100
    )

    if st.button("🚀 Generate Answer", type="primary"):
        if query:
            st.markdown("### 📜 Response")
            answer_placeholder = st.empty()
            answer_text = ""

            with st.spinner("🔍 Searching & Generating..."):
                for chunk in agent.run(query, stream=True):
                    if hasattr(chunk, 'event') and chunk.event == "RunResponseContent":
                        if hasattr(chunk, 'content') and chunk.content and isinstance(chunk.content, str):
                            answer_text += chunk.content
                            answer_placeholder.markdown(answer_text, unsafe_allow_html=True)
        else:
            st.error("⚠️ Please enter a question first.")

else:
    st.info("""
    👋 **Welcome!**  
    To start using **RAG-GPT5 + Agno**:
    1. Enter your **OpenAI API Key** in the sidebar  
    2. (Optional) Add your own URLs to enhance the knowledge base

    🔑 Get your API key here: [OpenAI API](https://platform.openai.com/)
    """)

# Footer
st.divider()
with st.expander("📖 How It Works"):
    st.markdown("""
    **RAG-GPT5 + Agno** combines **Retrieval-Augmented Generation (RAG)** with the **Agno AI framework**.

    **Workflow:**
    1. **Ingest** — URLs are processed & indexed into **LanceDB**  
    2. **Embed** — Content converted into vector embeddings via OpenAI  
    3. **Retrieve** — Semantic search finds the most relevant chunks  
    4. **Generate** — GPT-5 produces a clear, structured answer

    **Tech Stack:**
    - **Agno** — AI agent orchestration
    - **LanceDB** — Fast, lightweight vector database
    - **OpenAI GPT-5** — Reasoning & text generation

    **Why This Combo?**
    - Handles multi-step reasoning
    - Integrates multiple data sources
    - Suitable for both prototypes & production
    """)
