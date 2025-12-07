from dotenv import load_dotenv
import streamlit as st
from langchain_core.prompts import load_prompt
from langchain_groq import ChatGroq  # ← Groq model

load_dotenv()

# Load Groq model
model = ChatGroq(model="llama-3.1-8b-instant", temperature=0.2)

st.header("Research Tool")

paper_input = st.selectbox(
    "Select Research Paper Name",
    [
        "Attention Is All You Need",
        "BERT: Pre-training of Deep Bidirectional Transformers",
        "GPT-3: Language Models are Few-Shot Learners",
        "Diffusion Models Beat GANs on Image Synthesis",
    ],
)

style_input = st.selectbox(
    "Select Explanation Style",
    ["Beginner-Friendly", "Technical", "Code-Oriented", "Mathematical"],
)

length_input = st.selectbox(
    "Select Explanation Length",
    [
        "Short (1-2 paragraphs)",
        "Medium (3-5 paragraphs)",
        "Long (detailed explanation)",
    ],
)

# Load your template.json
template = load_prompt("template.json")

if st.button("Summarize"):
    chain = template | model     #invoke both the model and the template from a single invoke
    result = chain.invoke(
        {
            "paper_input": paper_input,
            "style_input": style_input,
            "length_input": length_input,
        }
    )

    st.write(result.content)
