
import streamlit as st
import joblib
import numpy as np
import re
import os

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity

#Ticket history and management
import pandas as pd
from datetime import datetime
import uuid

#import SQLite
import sqlite3
import json

# --------------------------------
# DATABASE CONFIGURATION
# --------------------------------

DB_NAME = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "customer_support.db"
)

def initialize_database():

    conn = sqlite3.connect(DB_NAME)

    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS tickets (
            ticket_id TEXT PRIMARY KEY,
            timestamp TEXT,
            ticket_data TEXT
        )
    """)

    conn.commit()
    conn.close()

initialize_database()

print("Database initialized successfully!")

# --------------------------------
# SAVE TICKET TO DATABASE
# --------------------------------

def save_ticket(ticket_record):

    conn = sqlite3.connect(DB_NAME)

    cursor = conn.cursor()

    ticket_json = json.dumps(ticket_record)

    cursor.execute("""
        INSERT OR REPLACE INTO tickets
        (ticket_id, timestamp, ticket_data)
        VALUES (?, ?, ?)
    """, (
        ticket_record["Ticket ID"],
        ticket_record["Timestamp"],
        ticket_json
    ))

    conn.commit()
    conn.close()

# --------------------------------
# RETRIEVE TICKET HISTORY
# --------------------------------

def get_ticket_history():

    conn = sqlite3.connect(DB_NAME)

    cursor = conn.cursor()

    cursor.execute("""
        SELECT ticket_data
        FROM tickets
        ORDER BY timestamp DESC
    """)

    rows = cursor.fetchall()

    conn.close()

    records = []

    for row in rows:

        records.append(json.loads(row[0]))

    return records


# ------------------------------------------------
# PAGE CONFIGURATION
# ------------------------------------------------

st.set_page_config(
    page_title="Customer Support Ticket Triage",
    page_icon="🎫",
    layout="wide"
)


# ------------------------------------------------
# LOAD MODELS AND SUPPORTING FILES
# ------------------------------------------------

@st.cache_resource
def load_project():
    folder = os.path.dirname(os.path.abspath(__file__))

    svm_model = joblib.load(f"{folder}/calibrated_svm.pkl")
    tfidf = joblib.load(f"{folder}/tfidf_vectorizer.pkl")

    lstm_model = load_model(
        f"{folder}/customer_support_lstm.keras"
    )

    tokenizer = joblib.load(f"{folder}/tokenizer.pkl")
    label_encoder = joblib.load(f"{folder}/label_encoder.pkl")

    response_vectorizer = joblib.load(
        f"{folder}/response_vectorizer.pkl"
    )

    response_df = joblib.load(
        f"{folder}/response_database.pkl"
    )

    response_vectors = load_npz(
        f"{folder}/response_vectors.npz"
    )

    config = joblib.load(f"{folder}/project_config.pkl")

    department_mapping = joblib.load(
        f"{folder}/department_mapping.pkl"
    )

    return (
        svm_model,
        tfidf,
        lstm_model,
        tokenizer,
        label_encoder,
        response_vectorizer,
        response_df,
        response_vectors,
        config,
        department_mapping
    )


(
    calibrated_svm,
    tfidf,
    dl_model,
    tokenizer,
    label_encoder,
    response_vectorizer,
    response_df,
    response_vectors,
    config,
    department_mapping
) = load_project()


# ------------------------------------------------
# TEXT CLEANING
# ------------------------------------------------

def clean_text(text):

    text = text.lower()
    text = re.sub(r'\{\{.*?\}\}', ' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()

    return text


# ------------------------------------------------
# HYBRID INTENT PREDICTION
# ------------------------------------------------

def hybrid_predict(query):

    cleaned_query = clean_text(query)

    # SVM prediction probabilities
    query_tfidf = tfidf.transform([cleaned_query])

    svm_prob = calibrated_svm.predict_proba(query_tfidf)

    svm_class_indices = [
        list(calibrated_svm.classes_).index(label)
        for label in label_encoder.classes_
    ]

    svm_prob = svm_prob[:, svm_class_indices]

    # BiLSTM prediction probabilities
    sequence = tokenizer.texts_to_sequences([cleaned_query])

    padded_sequence = pad_sequences(
        sequence,
        maxlen=config["max_length"],
        padding="post",
        truncating="post"
    )

    lstm_prob = dl_model.predict(
        padded_sequence,
        verbose=0
    )

    # Hybrid probability fusion
    hybrid_prob = (
        0.5 * svm_prob + 0.5 * lstm_prob
    )

    predicted_index = np.argmax(hybrid_prob)

    predicted_intent = label_encoder.inverse_transform(
        [predicted_index]
    )[0]

    confidence = float(
        np.max(hybrid_prob) * 100
    )

    return predicted_intent, confidence


# ------------------------------------------------
# PRIORITY PREDICTION
# ------------------------------------------------

def predict_priority(query):

    query = query.lower()

    critical_keywords = [
        "fraud",
        "unauthorized transaction",
        "account hacked",
        "security breach",
        "stolen account"
    ]

    high_keywords = [
        "urgent",
        "immediately",
        "charged twice",
        "double charged",
        "payment failed",
        "not received refund",
        "unable to access"
    ]

    medium_keywords = [
        "delay",
        "complaint",
        "incorrect order",
        "wrong item",
        "billing issue"
    ]

    if any(word in query for word in critical_keywords):
        return "Critical"

    elif any(word in query for word in high_keywords):
        return "High"

    elif any(word in query for word in medium_keywords):
        return "Medium"

    else:
        return "Low"


# ------------------------------------------------
# DEPARTMENT ROUTING
# ------------------------------------------------

def predict_department(intent):

    return department_mapping.get(
        intent,
        "General Customer Support"
    )

# ------------------------------------------------
# RESPONSE RETRIEVAL
# ------------------------------------------------

def retrieve_response(query, predicted_intent):

    cleaned_query = clean_text(query)

    query_vector = response_vectorizer.transform(
        [cleaned_query]
    )

    matching_indices = response_df.index[
        response_df["intent"] == predicted_intent
    ].tolist()

    if len(matching_indices) == 0:

        return (
            "No suitable response found. Human review required.",
            0,
            None
        )

    intent_vectors = response_vectors[matching_indices]

    similarities = cosine_similarity(
        query_vector,
        intent_vectors
    ).flatten()

    best_position = similarities.argmax()

    best_index = matching_indices[best_position]

    best_score = float(
        similarities[best_position]
    )

    if best_score < config["similarity_threshold"]:

        return (
            "No sufficiently similar response found. Human review required.",
            round(best_score, 4),
            None
        )

    recommended_response = response_df.loc[
        best_index, "response"
    ]

    matched_query = response_df.loc[
        best_index, "instruction"
    ]

    return (
        recommended_response,
        round(best_score, 4),
        matched_query
    )


# ------------------------------------------------
# COMPLETE TICKET PROCESSING
# ------------------------------------------------

def complete_customer_support(query):

    intent, confidence = hybrid_predict(query)

    priority = predict_priority(query)

    department = predict_department(intent)

    response, similarity, matched_query = retrieve_response(
        query,
        intent
    )

    if (
        confidence < config["confidence_threshold"]
        or similarity < config["similarity_threshold"]
    ):

        status = "Human Review Required"

    else:

        status = "Response Ready for Approval"

    return {
        "Customer Query": query,
        "Predicted Intent": intent,
        "Confidence": round(confidence, 2),
        "Priority": priority,
        "Assigned Department": department,
        "Recommended Response": response,
        "Similarity Score": similarity,
        "Matched Query": matched_query,
        "Ticket Status": status
    }

# ------------------------------------------------
# STREAMLIT USER INTERFACE
# ------------------------------------------------

st.title("**Hybrid Customer Support Ticket Triage**")

st.markdown(
    """
    ### Intelligent Ticket Classification and Auto Responder

    This application uses a hybrid machine learning model
    combining **Linear SVM and BiLSTM** to classify customer
    support queries, assign priorities, route tickets, and
    recommend suitable responses.
    """
)

st.divider()

st.subheader("Enter Customer Support Query")

customer_query = st.text_area(
    "Customer Query",
    placeholder="Example: I have been charged twice for my order.",
    height=120
)

if st.button("Process Customer Ticket", type="primary"):

    if customer_query.strip() == "":

        st.warning("Please enter a customer query.")

    else:

        with st.spinner("Processing customer ticket..."):

            result = complete_customer_support(
                customer_query
            )
        # Generate ticket details
        ticket_record = result.copy()
        ticket_record["Ticket ID"] = str(uuid.uuid4())[:8].upper()
        ticket_record["Timestamp"] = datetime.now().strftime(
            "%d-%m-%Y %H:%M:%S")
        # Store ticket in session history
        save_ticket(ticket_record)
        st.success("Ticket saved successfully in database!")

        st.success("Ticket processed successfully!")

        st.divider()

        st.subheader("Ticket Analysis")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Predicted Intent",
            result["Predicted Intent"]
        )

        col2.metric(
            "Confidence",
            f'{result["Confidence"]}%'
        )

        col3.metric(
            "Priority",
            result["Priority"]
        )

        st.subheader("Department Routing")

        st.info(
            f'Assigned Department: {result["Assigned Department"]}'
        )

        st.subheader("Recommended Response")

        st.write(
            result["Recommended Response"]
        )

        st.caption(
            f'Similarity Score: {result["Similarity Score"]}'
        )

        if result["Matched Query"]:

            with st.expander("View matched dataset query"):

                st.write(result["Matched Query"])

        st.subheader("Ticket Status")

        if result["Ticket Status"] == "Human Review Required":

            st.error(result["Ticket Status"])

        else:

            st.success(result["Ticket Status"])

        st.warning(
            "The recommended response is for support-agent "
            "review and approval. It is not automatically sent "
            "to the customer."
        )

        st.divider()

        st.subheader("Complete Ticket Details")

        st.json(result)

st.divider()

st.caption(
    "Hybrid Customer Support Ticket Triage and Auto Responder | "
    "M.Sc. Data Science Project"
)
# ------------------------------------------
# TICKET HISTORY
# ------------------------------------------

st.divider()

st.header("📋 Ticket Management Dashboard")

history = get_ticket_history()

if history:

    history_df = pd.DataFrame(history)

    # Dashboard metrics

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Tickets",
        len(history_df)
    )

    col2.metric(
        "Critical Tickets",
        (history_df["Priority"] == "Critical").sum()
    )

    col3.metric(
        "Human Review Required",
        (history_df["Ticket Status"] == "Human Review Required").sum()
    )

    st.subheader("Ticket History")

    st.dataframe(
        history_df,
        use_container_width=True
    )

    # Download ticket records

    csv = history_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Ticket History (CSV)",
        data=csv,
        file_name="customer_support_tickets.csv",
        mime="text/csv"
    )
else:
    st.info("No tickets have been processed yet.")
