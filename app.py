import numpy as np
import streamlit as st
from PIL import Image
import pandas as pd
from sklearn.decomposition import PCA

from src.embeddings import get_embedding
from src.database import load_database, add_person, identify

st.set_page_config(page_title="facevault", page_icon="🔒", layout="centered")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Cormorant:wght@500;600&family=Manrope:wght@400;600&family=IBM+Plex+Mono:wght@400;600&display=swap');

    :root {
        --ink: #14171C;
        --paper: #1B1F26;
        --bone: #ECE6D6;
        --brass: #B08D57;
        --moss: #6E8F6B;
        --rust: #A8503F;
    }

    .stApp {
        background-color: var(--ink);
        color: var(--bone);
        font-family: 'Manrope', sans-serif;
    }

    h1, h2, h3 {
        font-family: 'Cormorant', serif !important;
        color: var(--bone) !important;
        letter-spacing: 0.01em;
    }

    .vault-eyebrow {
        font-family: 'Manrope', sans-serif;
        font-size: 0.72rem;
        letter-spacing: 0.22em;
        text-transform: uppercase;
        color: var(--brass);
        margin-bottom: -0.6rem;
    }

    .vault-title {
        font-family: 'Cormorant', serif;
        font-size: 2.6rem;
        font-weight: 600;
        color: var(--bone);
        margin-top: 0.2rem;
        margin-bottom: 0;
    }

    .vault-rule {
        border: none;
        border-top: 1px solid var(--brass);
        opacity: 0.5;
        margin: 0.6rem 0 1.4rem 0;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        border-bottom: 1px solid rgba(176, 141, 87, 0.35);
    }

    .stTabs [data-baseweb="tab"] {
        font-family: 'Manrope', sans-serif;
        font-size: 0.85rem;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        color: var(--bone);
        opacity: 0.6;
    }

    .stTabs [aria-selected="true"] {
        color: var(--brass) !important;
        opacity: 1 !important;
        border-bottom: 2px solid var(--brass) !important;
    }

    .stButton > button {
        background-color: transparent;
        color: var(--brass);
        border: 1px solid var(--brass);
        border-radius: 2px;
        font-family: 'Manrope', sans-serif;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        font-size: 0.8rem;
        padding: 0.5rem 1.4rem;
    }

    .stButton > button:hover {
        background-color: var(--brass);
        color: var(--ink);
        border: 1px solid var(--brass);
    }

    [data-testid="stTextInput"] input,
    [data-testid="stFileUploader"] {
        background-color: var(--paper) !important;
        color: var(--bone) !important;
        border: 1px solid rgba(176, 141, 87, 0.3) !important;
        border-radius: 2px !important;
    }

    .ledger-entry {
        font-family: 'Manrope', sans-serif;
        font-size: 0.95rem;
        padding: 0.5rem 0;
        border-bottom: 1px solid rgba(176, 141, 87, 0.18);
        color: var(--bone);
    }

    .ledger-entry span {
        color: var(--brass);
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.8rem;
        float: right;
    }

    .readout-box {
        background-color: var(--paper);
        border: 1px solid rgba(176, 141, 87, 0.35);
        border-radius: 3px;
        padding: 1.2rem 1.6rem;
        margin: 0.8rem 0;
    }

    .readout-label {
        font-family: 'Manrope', sans-serif;
        font-size: 0.7rem;
        letter-spacing: 0.2em;
        text-transform: uppercase;
        color: var(--brass);
        margin-bottom: 0.3rem;
    }

    .readout-number {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 2.2rem;
        font-weight: 600;
    }

    .readout-match { color: var(--moss); }
    .readout-nomatch { color: var(--rust); }

    .readout-name {
        font-family: 'Cormorant', serif;
        font-size: 1.3rem;
        color: var(--bone);
        margin-top: 0.2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="vault-eyebrow">Identity Ledger</div>', unsafe_allow_html=True)
st.markdown('<div class="vault-title">facevault</div>', unsafe_allow_html=True)
st.markdown('<hr class="vault-rule">', unsafe_allow_html=True)
st.caption("A face becomes 128 numbers. Recognizing someone is measuring the distance between them.")

tab_add, tab_identify, tab_space = st.tabs(["Add a Person", "Identify", "Vector Space"])


def to_array(uploaded_file):
    return np.array(Image.open(uploaded_file).convert("RGB"))


with tab_add:
    name = st.text_input("Name")
    photo = st.file_uploader("Photo", type=["jpg", "jpeg", "png"], key="add")
    if st.button("File this face", disabled=not (name and photo)):
        try:
            vector = get_embedding(to_array(photo))
            add_person(name.strip(), vector)
            st.success(f"Filed {name.strip()} in the ledger.")
        except ValueError as e:
            st.error(str(e))

    db = load_database()
    if db:
        st.markdown("<br>", unsafe_allow_html=True)
        for known_name, vectors in db.items():
            count = len(vectors)
            label = "entry" if count == 1 else "entries"
            st.markdown(
                f'<div class="ledger-entry">{known_name}<span>{count} {label}</span></div>',
                unsafe_allow_html=True,
            )


with tab_identify:
    db = load_database()
    if not db:
        st.info("File at least one person before identifying anyone.")
    else:
        query = st.file_uploader("Photo to identify", type=["jpg", "jpeg", "png"], key="id")
        if query is not None:
            try:
                vector = get_embedding(to_array(query))
                results = identify(vector, db)
                best_name, best_distance = results[0]
                is_match = best_distance < 10.0
                match_class = "readout-match" if is_match else "readout-nomatch"
                verdict = "MATCH" if is_match else "NO MATCH"

                st.markdown(
                    f"""
                    <div class="readout-box">
                        <div class="readout-label">{verdict}</div>
                        <div class="readout-number {match_class}">{best_distance:.2f}</div>
                        <div class="readout-name">{best_name}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown('<div class="vault-eyebrow" style="margin-top:1.4rem;">All Distances</div>', unsafe_allow_html=True)
                st.bar_chart({n: d for n, d in results})
            except ValueError as e:
                st.error(str(e))


with tab_space:
    db = load_database()
    if len(db) < 2:
        st.info("File at least two people to see them separate in space.")
    else:
        vectors, labels = [], []
        for known_name, person_vectors in db.items():
            for v in person_vectors:
                vectors.append(v)
                labels.append(known_name)
        points = PCA(n_components=2).fit_transform(np.array(vectors))
        df = pd.DataFrame(points, columns=["x", "y"])
        df["person"] = labels
        st.scatter_chart(df, x="x", y="y", color="person")