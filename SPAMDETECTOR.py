"""
SMS Spam Classifier - Streamlit Web App
Run with: streamlit run spam_app.py
"""

import streamlit as st
import pandas as pd
import torch
import torch.nn as nn
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="📱",
    layout="centered"
)

st.markdown("""
<style>
    /* background and base text */
    .stApp { background-color: #0f0f0f; color: #ffffff; }

    /* text area */
    .stTextArea textarea {
        background-color: #1a1a2e;
        color: #ffffff;
        border: 1px solid #7F77DD;
        border-radius: 8px;
        font-size: 15px;
    }

    /* button */
    .stButton button {
        background-color: #7F77DD;
        color: white;
        border-radius: 8px;
        font-weight: bold;
        font-size: 16px;
        padding: 0.5rem;
        border: none;
        transition: 0.2s;
    }
    .stButton button:hover { background-color: #5a54b0; }

    /* title */
    h1 { color: #7F77DD; font-family: 'Segoe UI', sans-serif; }
    h2, h3 { color: #a89ee8; font-family: 'Segoe UI', sans-serif; }

    /* sidebar */
    [data-testid="stSidebar"] { background-color: #1a1a2e; }

    /* metric cards */
    [data-testid="stMetric"] {
        background-color: #1a1a2e;
        border: 1px solid #7F77DD;
        border-radius: 8px;
        padding: 10px;
    }

    /* table */
    [data-testid="stDataFrame"] { background-color: #1a1a2e; }

    /* divider */
    hr { border-color: #7F77DD44; }
</style>
""", unsafe_allow_html=True)

class SpamClassifier(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.hidden = nn.Linear(input_size, 16)
        self.output = nn.Linear(16, 1)

    def forward(self, x):
        a1 = torch.relu(self.hidden(x))
        a2 = torch.sigmoid(self.output(a1))
        return a2


@st.cache_resource
def train_model():
    df = pd.read_csv(
        r"D:\awien azool codes\SMSSpamCollection",
        sep="\t", header=None, names=["label", "message"]
    )
    df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

    X_train_text, _, y_train, _ = train_test_split(
        df['message'], df['label_num'],
        test_size=0.2, random_state=42, stratify=df['label_num']
    )

    vectorizer = TfidfVectorizer(max_features=3000)
    X_train_tfidf = vectorizer.fit_transform(X_train_text)
    X_train_tensor = torch.tensor(X_train_tfidf.toarray(), dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).reshape(-1, 1)

    model = SpamClassifier(input_size=X_train_tensor.shape[1])
    loss_fn = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    progress = st.progress(0, text="Training model... please wait")
    for epoch in range(300):
        predictions = model(X_train_tensor)
        loss = loss_fn(predictions, y_train_tensor)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        progress.progress((epoch + 1) / 300, text=f"Training... epoch {epoch+1}/300")

    progress.empty()
    return model, vectorizer


def predict_message(text, model, vectorizer):
    model.eval()
    with torch.no_grad():
        vec = vectorizer.transform([text])
        vec_tensor = torch.tensor(vec.toarray(), dtype=torch.float32)
        probability = model(vec_tensor).item()
        label = "SPAM" if probability >= 0.5 else "HAM"
    return label, probability

def get_top_spam_words(text, vectorizer, model, top_n=5):
    feature_names = vectorizer.get_feature_names_out()
    vec = vectorizer.transform([text])
    tfidf_scores = vec.toarray()[0]

    # get the hidden layer weights connected to output (proxy for word importance)
    with torch.no_grad():
        hidden_weights = model.hidden.weight.data.numpy()      # shape: (16, 3000)
        output_weights = model.output.weight.data.numpy()      # shape: (1, 16)
        word_importance = np.abs(output_weights @ hidden_weights).flatten()  # shape: (3000,)

    # multiply word importance by actual tfidf score in this message
    combined = tfidf_scores * word_importance
    top_indices = combined.argsort()[::-1][:top_n]
    top_words = [(feature_names[i], combined[i]) for i in top_indices if combined[i] > 0]
    return top_words


def show_confidence_gauge(prob):
    if prob < 0.3:
        color = "#2ecc71"   # green - safe
        label = "LOW RISK"
    elif prob < 0.6:
        color = "#f39c12"   # orange - suspicious
        label = "SUSPICIOUS"
    else:
        color = "#e74c3c"   # red - spam
        label = "HIGH RISK"

    bar_width = int(prob * 100)

    st.markdown(f"""
    <div style="margin: 10px 0;">
        <div style="display:flex; justify-content:space-between; margin-bottom:4px;">
            <span style="color:#aaa; font-size:13px;">Spam Probability</span>
            <span style="color:{color}; font-weight:bold;">{label} — {prob:.1%}</span>
        </div>
        <div style="background:#2a2a2a; border-radius:10px; height:18px; overflow:hidden;">
            <div style="width:{bar_width}%; background:{color}; height:100%; border-radius:10px;
                        transition: width 0.4s ease;"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)


if "history" not in st.session_state:
    st.session_state.history = []


# ---------------------------------------------------------
# UI
# ---------------------------------------------------------
st.title("📱 SMS Spam Detector")
st.markdown("Built with **PyTorch + TF-IDF** — type any message to check if it's spam.")
st.divider()

model, vectorizer = train_model()
st.success("✅ Model ready!")
st.divider()

user_input = st.text_area(
    label="Enter an SMS message:",
    placeholder="e.g. Congratulations! You won a free iPhone, click here to claim...",
    height=120
)

if st.button("🔍 Check Message", use_container_width=True):
    if user_input.strip() == "":
        st.warning("Please enter a message first.")
    else:
        label, prob = predict_message(user_input, model, vectorizer)

        # save to history
        st.session_state.history.append({
            "Message": user_input[:60] + "..." if len(user_input) > 60 else user_input,
            "Result": label,
            "Spam %": f"{prob:.1%}"
        })

        st.divider()

        # --- RESULT ---
        if label == "SPAM":
            st.error("🚨 SPAM detected!")
        else:
            st.success("✅ Looks like HAM (not spam)")

        # --- CONFIDENCE GAUGE ---
        show_confidence_gauge(prob)

        # --- SPAM WORD HIGHLIGHTER ---
        top_words = get_top_spam_words(user_input, vectorizer, model)
        if top_words:
            st.markdown("**🔑 Words that influenced this result:**")
            cols = st.columns(len(top_words))
            for col, (word, score) in zip(cols, top_words):
                col.metric(label=word, value=f"{score:.4f}")
        else:
            st.caption("No strong spam indicators found in this message.")


if st.session_state.history:
    st.divider()
    st.markdown("### 📋 Message History (this session)")
    history_df = pd.DataFrame(st.session_state.history)
    st.dataframe(history_df, use_container_width=True, hide_index=True)

    if st.button("🗑️ Clear History"):
        st.session_state.history = []
        st.rerun()

with st.sidebar:
    st.header("About this app")
    st.markdown("""
    This classifier was built using:
    - **PyTorch** neural network (3000 → 16 → 1)
    - **TF-IDF** for text vectorization
    - **SMS Spam Collection** dataset (5,572 messages)
    - Trained for **300 epochs** with Adam optimizer
    - Test accuracy: **98.4%**
    """)
    st.divider()
    st.markdown("Built by **Samiya Tanveer**")