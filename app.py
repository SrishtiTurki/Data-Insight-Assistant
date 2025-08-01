import streamlit as st
import pandas as pd
from langchain_experimental.agents import create_pandas_dataframe_agent
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from langchain_google_genai import ChatGoogleGenerativeAI
import os
import warnings
warnings.filterwarnings("ignore")
from dotenv import load_dotenv
load_dotenv()
from general_preprocessing import *
from visualization import analyze_and_visualize  # Import your visualization module

st.markdown("""
    <style>
    /* Import beautiful fonts from Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&family=Inter:wght@300;400;500;600;700&family=Playfair+Display:wght@400;500;600;700&display=swap');
    
    /* Page background with subtle gradient and font */
    .stApp {
        background: linear-gradient(135deg, #f9f6fc 0%, #faf0ff 50%, #f3f0f7 100%);
        color: #333333;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }

    /* Center title with enhanced styling and beautiful font */
    .st-emotion-cache-10trblm {
        text-align: center;
        font-size: 3rem !important;
        font-weight: 700;
        color: #5a189a;
        text-shadow: 2px 2px 4px rgba(90, 24, 154, 0.2);
        margin-bottom: 2rem;
        background: linear-gradient(45deg, #5a189a, #c77dff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-family: 'Playfair Display', serif;
        letter-spacing: -1px;
    }

    /* Enhanced sidebar with gradient, shadow and font */
    .st-emotion-cache-1d3w5wq {
        background: linear-gradient(180deg, #f0e7ff 0%, #e7d6ff 100%);
        border-radius: 15px;
        padding: 20px;
        box-shadow: 0 8px 25px rgba(90, 24, 154, 0.1);
        border: 1px solid rgba(208, 191, 255, 0.3);
        font-family: 'Poppins', sans-serif;
    }

    /* Beautiful chat bubbles with enhanced styling and font */
    .stChatMessage {
        background: linear-gradient(135deg, #f8f5ff 0%, #f3f0f7 100%);
        border: 2px solid rgba(199, 125, 255, 0.2);
        border-radius: 18px;
        padding: 15px 20px;
        margin-bottom: 15px;
        box-shadow: 0 4px 15px rgba(90, 24, 154, 0.08);
        transition: all 0.3s ease;
        position: relative;
        overflow: hidden;
        font-family: 'Inter', sans-serif;
        font-size: 0.95rem;
        line-height: 1.6;
    }

    .stChatMessage:hover {
        box-shadow: 0 6px 20px rgba(90, 24, 154, 0.12);
        transform: translateY(-2px);
    }

    .stChatMessage::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3px;
        background: linear-gradient(90deg, #5a189a, #c77dff, #d0bfff);
    }

    /* Enhanced buttons with gradient, animations and font - Rectangle style */
    .stButton>button {
        background: linear-gradient(45deg, #d0bfff 0%, #c77dff 100%);
        color: #333;
        border: none;
        padding: 0.7em 2em;
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.9rem;
        transition: all 0.4s cubic-bezier(0.25, 0.46, 0.45, 0.94);
        box-shadow: 0 4px 15px rgba(199, 125, 255, 0.3);
        text-transform: uppercase;
        letter-spacing: 0.8px;
        position: relative;
        overflow: hidden;
        font-family: 'Poppins', sans-serif;
    }

    .stButton>button:hover {
        background: linear-gradient(45deg, #c77dff 0%, #9d4edd 100%);
        color: white;
        transform: translateY(-3px);
        box-shadow: 0 8px 25px rgba(199, 125, 255, 0.4);
    }

    .stButton>button:active {
        transform: translateY(-1px);
        box-shadow: 0 4px 15px rgba(199, 125, 255, 0.3);
    }

    /* Expander headers with better styling and font */
    .st-expanderHeader {
        font-weight: 600;
        color: #6a4c93;
        font-size: 1.05rem;
        padding: 12px 16px;
        background: linear-gradient(135deg, #f0e7ff 0%, #e7d6ff 100%);
        border-radius: 10px;
        border: 2px solid rgba(106, 76, 147, 0.2);
        margin-bottom: 8px;
        transition: all 0.3s ease;
        text-shadow: 1px 1px 2px rgba(106, 76, 147, 0.1);
        font-family: 'Poppins', sans-serif;
        letter-spacing: 0.3px;
    }

    .st-expanderHeader:hover {
        background: linear-gradient(135deg, #e7d6ff 0%, #d0bfff 100%);
        border-color: rgba(106, 76, 147, 0.4);
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(106, 76, 147, 0.15);
    }

    /* Enhanced chat input box with font */
    section[data-testid="stChatInput"] textarea {
        border: 2px solid #d0bfff;
        border-radius: 20px;
        padding: 15px 20px;
        background: linear-gradient(135deg, #faf9ff 0%, #f8f5ff 100%);
        box-shadow: 0 4px 15px rgba(90, 24, 154, 0.1);
        transition: all 0.3s ease;
        font-size: 1rem;
        font-family: 'Inter', sans-serif;
        line-height: 1.5;
    }

    section[data-testid="stChatInput"] textarea:focus {
        border-color: #c77dff;
        box-shadow: 0 6px 20px rgba(199, 125, 255, 0.2);
        outline: none;
        background: linear-gradient(135deg, #ffffff 0%, #faf9ff 100%);
    }

    /* Success messages enhancement */
    .stSuccess {
        background: linear-gradient(135deg, #d4f7d4 0%, #b8f5b8 100%);
        border: 2px solid #90ee90;
        border-radius: 15px;
        padding: 15px;
        box-shadow: 0 4px 15px rgba(144, 238, 144, 0.2);
    }

    /* Error messages enhancement */
    .stError {
        background: linear-gradient(135deg, #ffe4e1 0%, #ffcccb 100%);
        border: 2px solid #ff6b6b;
        border-radius: 15px;
        padding: 15px;
        box-shadow: 0 4px 15px rgba(255, 107, 107, 0.2);
    }

    /* Spinner enhancement */
    .stSpinner {
        color: #c77dff !important;
    }

    /* Metrics styling */
    .stMetric {
        background: linear-gradient(135deg, #f0e7ff 0%, #e7d6ff 100%);
        border-radius: 12px;
        padding: 15px;
        border: 2px solid rgba(199, 125, 255, 0.2);
        box-shadow: 0 4px 12px rgba(90, 24, 154, 0.08);
        transition: all 0.3s ease;
    }

    .stMetric:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 18px rgba(90, 24, 154, 0.12);
    }

    /* Dataframe styling */
    .stDataFrame {
        border-radius: 10px;
        overflow: hidden;
        box-shadow: 0 4px 15px rgba(90, 24, 154, 0.1);
    }

    /* File uploader enhancement */
    .stFileUploader {
        background: linear-gradient(135deg, #f8f5ff 0%, #f0e7ff 100%);
        border-radius: 15px;
        padding: 20px;
        border: 2px dashed #c77dff;
        box-shadow: 0 4px 15px rgba(90, 24, 154, 0.1);
        transition: all 0.3s ease;
    }

    .stFileUploader:hover {
        border-color: #9d4edd;
        background: linear-gradient(135deg, #f0e7ff 0%, #e7d6ff 100%);
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(90, 24, 154, 0.15);
    }

    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
    }

    ::-webkit-scrollbar-track {
        background: #f0e7ff;
        border-radius: 10px;
    }

    ::-webkit-scrollbar-thumb {
        background: linear-gradient(180deg, #c77dff, #d0bfff);
        border-radius: 10px;
    }

    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(180deg, #9d4edd, #c77dff);
    }

    /* Animation for page load */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }

    .stApp > div {
        animation: fadeIn 0.6s ease-out;
    }

    /* Glowing effect for active elements */
    @keyframes glow {
        0% { box-shadow: 0 0 5px rgba(199, 125, 255, 0.5); }
        50% { box-shadow: 0 0 20px rgba(199, 125, 255, 0.8); }
        100% { box-shadow: 0 0 5px rgba(199, 125, 255, 0.5); }
    }

    .stButton>button:focus {
        animation: glow 2s infinite;
    }

    /* Custom font classes for specific elements */
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Playfair Display', serif;
        font-weight: 600;
    }

    p, div, span {
        font-family: 'Inter', sans-serif;
    }

    /* Streamlit markdown headers */
    .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
        font-family: 'Playfair Display', serif;
        color: #5a189a;
        font-weight: 600;
    }

    /* Labels and small text */
    .stSelectbox label, .stTextInput label, .stFileUploader label {
        font-family: 'Poppins', sans-serif;
        font-weight: 500;
        color: #6a4c93;
        font-size: 0.9rem;
    }
    </style>
""", unsafe_allow_html=True)


# Configuration
MODEL_CHOICE = "gemini-1.5-flash"  # Options: "flan-t5-base" or "gemini-1.5-flash"

# File uploader in the sidebar
st.sidebar.markdown("**‧₊˚🖇️✩ ₊ Upload your CSV file**")
uploaded_file = st.sidebar.file_uploader("", type=["csv"])

@st.cache_resource
def load_agent(uploaded_csv):
    """Load the pandas dataframe agent with the uploaded CSV"""
    try:
        if uploaded_csv:
            df = pd.read_csv(uploaded_csv)
            # Apply preprocessing
            df = main(df)  # From general_preprocessing
            st.success("ᕙ( •̀ ᗜ •́ )ᕗ File uploaded and processed successfully!")
        else:
            df = pd.read_csv("C:/Users/CHIPTRONICS/Documents/PowerBI+ChatBot/sales_data_cleaned.csv")

        # Convert date columns
        date_columns = [col for col in df.columns if 'date' in col.lower()]
        for col in date_columns:
            df[col] = pd.to_datetime(df[col], errors='coerce')

        # Initialize LLM based on model choice
        if MODEL_CHOICE == "flan-t5-base":
            from langchain_community.llms import HuggingFacePipeline
            tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
            model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
            pipe = pipeline(
                "text2text-generation",
                model=model,
                tokenizer=tokenizer,
                max_new_tokens=256,
                truncation=True,
                temperature=0.3
            )
            llm = HuggingFacePipeline(pipeline=pipe)

        elif MODEL_CHOICE == "gemini-1.5-flash":
            if not os.getenv("GOOGLE_API_KEY"):
                st.error("Please set GOOGLE_API_KEY environment variable")
                return None, None
            llm = ChatGoogleGenerativeAI(
                model="gemini-1.5-flash",
                temperature=0.3,
                convert_system_message_to_human=True
            )
        else:
            st.error(f"Unknown model choice: {MODEL_CHOICE}")
            return None, None

        # Create the agent
        agent = create_pandas_dataframe_agent(
            llm,
            df,
            verbose=True,
            handle_parsing_errors=True,
            allow_dangerous_code=True
        )

        return agent, df

    except FileNotFoundError:
        st.error("Default CSV file not found.")
        return None, None
    except Exception as e:
        st.error(f"Failed to load agent: {str(e)}")
        return None, None


def format_response(response):
    if isinstance(response, dict):
        return response.get('output', str(response))
    return str(response)


def get_sample_questions(df):
    if df is None:
        return []

    columns = df.columns.tolist()
    sample_questions = [
        "What are the key insights from this data?",
        "Which items or categories stand out the most?",
        "What are the average values across columns?",
        "When did the peak performance occur?",
        "Can you summarize the trends in this dataset?"
    ]

    if any('region' in col.lower() for col in columns):
        sample_questions.append("Which region has the highest sales?")
    if any('product' in col.lower() for col in columns):
        sample_questions.append("What are the top selling products?")

    return sample_questions


# UI Setup
st.set_page_config(
    page_title="Data Chatbot",
    page_icon="𓆝 𓆟 𓆞 𓆝 𓆟",
    layout="centered"
)

st.title("<|°ᴗ°|> Data Insight Assistant")
st.markdown(f"**Current Model:** {MODEL_CHOICE}")
st.write("Ask any question about your data!")

# Session state initialization
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "agent_loaded" not in st.session_state:
    st.session_state.agent_loaded = False
if "show_visualizations" not in st.session_state:
    st.session_state.show_visualizations = False

# Load agent
with st.spinner("Loading AI agent and data..."):
    agent_data = load_agent(uploaded_file)
    if agent_data and len(agent_data) == 2:
        agent, df = agent_data
        st.session_state.agent_loaded = True
        st.success("ദ്ദി(˵ •̀ ᴗ - ˵ ) ✧ Agent loaded successfully!")
    else:
        agent, df = None, None
        st.session_state.agent_loaded = False

# Add visualization toggle button
if df is not None:
    if st.button("📊 Show Visualizations"):
        st.session_state.show_visualizations = not st.session_state.show_visualizations

# Display visualizations if toggled
if df is not None and st.session_state.show_visualizations:
    st.markdown("## 📈 Data Visualizations")
    analyze_and_visualize(df)  # Call your visualization module
    st.markdown("---")

# Display sample questions
if df is not None:
    with st.expander(" (╭ರ_•́) Sample Questions", expanded=False):
        for i, question in enumerate(get_sample_questions(df), 1):
            if st.button(f"{i}. {question}", key=f"sample_{i}"):
                st.session_state.sample_query = question

# Chat interface
query = st.chat_input("Type your question about the data...")

if hasattr(st.session_state, 'sample_query'):
    query = st.session_state.sample_query
    delattr(st.session_state, 'sample_query')

if query and agent and st.session_state.agent_loaded:
    st.session_state.chat_history.append(("user", query))
    with st.spinner("( ◡̀_◡́)ᕤ Analyzing your question..."):
        try:
            enhanced_prompt = f"""
            You are a data analyst. Answer this question about the data:
            Question: {query}
            Instructions:
            - If someone greets you, greet them back respectfully and ask "What can I help you with?"
            - Do not be rude and do not discriminate by any means
            - Provide specific numbers and insights, but give some details too
            - If calculating totals or averages, show the values
            - For trends, mention specific patterns
            - If the question is unclear, ask for clarification
            - Use the actual column names from the dataframe
            - Format numerical results clearly
            """
            response = agent.invoke({"input": enhanced_prompt})
            answer = format_response(response)
            st.session_state.chat_history.append(("assistant", answer))
        except Exception as e:
            error_msg = str(e)
            if "sequence length" in error_msg.lower():
                error_response = " ˙◠˙ Your question is too complex. Please try a simpler query."
            elif "parsing" in error_msg.lower():
                error_response = "˙◠˙ I had trouble understanding your question. Could you rephrase it?"
            else:
                error_response = f"˙◠˙ Error processing your question: {error_msg}"
            st.session_state.chat_history.append(("assistant", error_response))
elif query and not st.session_state.agent_loaded:
    st.error("Please wait for the agent to load before asking questions.")

# Display chat history
if st.session_state.chat_history:
    st.markdown("### (๑'ᵕ'๑)⸝* Chat History")
    for speaker, message in st.session_state.chat_history:
        with st.chat_message(speaker):
            st.write(message)

# Sidebar
with st.sidebar:
    st.header("ദ്ദി ˉ͈̀꒳ˉ͈́ )✧ Dataset Info")
    if df is not None:
        st.write(f"**Rows:** {len(df):,}")
        st.write(f"**Columns:** {len(df.columns)}")
        with st.expander("Column Names"):
            for col in df.columns:
                st.write(f"• {col}")
        with st.expander("Data Sample"):
            st.dataframe(df.head(3))

    st.header(" ⛯ Settings")
    st.write(f"**Model:** {MODEL_CHOICE}")

    if st.button(" 🗑 Clear Chat History"):
        st.session_state.chat_history = []
        st.rerun()

    st.header(" ⋆ ˚｡⋆୨୧˚✎ Tips")
    st.markdown("""
    ✦ Example Questions You Can Ask:
    - What are the key statistics in this dataset?
    - Show the top 10 items by value or frequency
    - Which time period shows the highest activity?
    - What's the average value of a certain column?
    - Compare trends across different categories

    ✦ Helpful Tips:
    - Use actual column names if possible
    - Specify timeframes or categories clearly
    - Ask one question at a time for better results
    """)


# Footer
st.markdown("---")
st.markdown("""
    <hr style="margin-top: 2em;"/>
    <div style='text-align: center; font-size: 0.9em; color: #999;'>
        ˚‧｡⋆🌻⋆｡‧˚ Built with ❤️ using <b>LangChain</b> & <b>Streamlit ⸜(｡˃ ᵕ ˂ )⸝♡ </b>
    </div>
""", unsafe_allow_html=True)
