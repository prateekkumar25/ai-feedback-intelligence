import os
import glob

import streamlit as st
import pandas as pd
import plotly.express as px

from groq import Groq

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="AI Feedback Intelligence",
    page_icon="🎓",
    layout="wide"
)

@st.cache_data
def load_project_data():

    raw_df = pd.read_csv(
        "feedback_200_only_text.csv"
    )

    cleaned_df = pd.read_csv(
        "feedback_cleaned.csv"
    )

    analyzed_df = pd.read_csv(
        "feedback_analyzed.csv"
    )

    topic_summary = pd.read_csv(
        "topic_priority_analysis.csv"
    )

    return (
        raw_df,
        cleaned_df,
        analyzed_df,
        topic_summary
    )

raw_df, cleaned_df, analyzed_df, topic_summary = (
    load_project_data()
)

total_feedback = len(raw_df)

duplicate_feedback = raw_df.duplicated(
    subset=["feedback"]
).sum()

unique_feedback = raw_df["feedback"].nunique()

total_cleaned_feedback = len(cleaned_df)

positive_feedback = (
    analyzed_df["sentiment"] == "POSITIVE"
).sum()

negative_feedback = (
    analyzed_df["sentiment"] == "NEGATIVE"
).sum()

@st.cache_data
def load_knowledge_base():

    documents = []

    files = glob.glob(
        "knowledge_base_RAG/*.txt"
    )

    for file_path in files:

        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as file:

            text = file.read()

        documents.append(
            {
                "filename": os.path.basename(
                    file_path
                ),
                "text": text
            }
        )

    return documents

knowledge_base = load_knowledge_base()

@st.cache_resource
def create_feedback_search():

    feedback_documents = []

    for _, row in analyzed_df.iterrows():

        text = f"""
Student Feedback:
{row['feedback']}

Sentiment:
{row['sentiment']}

Topic:
{row['topic']}
"""

        feedback_documents.append(
            text
        )

    vectorizer = TfidfVectorizer(
        stop_words="english"
    )

    matrix = vectorizer.fit_transform(
        feedback_documents
    )

    return (
        vectorizer,
        matrix
    )

feedback_vectorizer, feedback_matrix = (
    create_feedback_search()
)

@st.cache_resource
def create_knowledge_search():

    if not knowledge_base:

        return None, None

    texts = [
        document["text"]
        for document in knowledge_base
    ]

    vectorizer = TfidfVectorizer(
        stop_words="english"
    )

    matrix = vectorizer.fit_transform(
        texts
    )

    return (
        vectorizer,
        matrix
    )

knowledge_vectorizer, knowledge_matrix = (
    create_knowledge_search()
)

def search_feedback(
    question,
    top_k=5
):

    question_vector = (
        feedback_vectorizer.transform(
            [question]
        )
    )

    similarities = cosine_similarity(
        question_vector,
        feedback_matrix
    )[0]

    top_indices = similarities.argsort()[
        ::-1
    ][:top_k]

    results = []

    for index in top_indices:

        results.append(
            {
                "feedback":
                    analyzed_df.iloc[index]["feedback"],

                "sentiment":
                    analyzed_df.iloc[index]["sentiment"],

                "topic":
                    analyzed_df.iloc[index]["topic"],

                "confidence":
                    analyzed_df.iloc[index]["confidence"],

                "similarity":
                    round(
                        float(
                            similarities[index]
                        ),
                        3
                    )
            }
        )

    return results

def search_knowledge_base(
    question,
    top_k=3
):

    if (
        knowledge_vectorizer is None
        or knowledge_matrix is None
    ):

        return []

    question_vector = (
        knowledge_vectorizer.transform(
            [question]
        )
    )

    similarities = cosine_similarity(
        question_vector,
        knowledge_matrix
    )[0]

    top_indices = similarities.argsort()[
        ::-1
    ][:top_k]

    results = []

    for index in top_indices:

        results.append(
            {
                "filename":
                    knowledge_base[index]["filename"],

                "text":
                    knowledge_base[index]["text"],

                "similarity":
                    round(
                        float(
                            similarities[index]
                        ),
                        3
                    )
            }
        )

    return results

groq_api_key = os.getenv(
    "GROQ_API_KEY"
)

if groq_api_key:

    client = Groq(
        api_key=groq_api_key
    )

else:

    client = None

st.sidebar.title(
    "🎓 Feedback AI"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Sentiment Analysis",
        "Topic Analysis",
        "Priority Issues",
        "AI Recommendation",
        "🤖 Ask AI"
    ]
)

if page == "Dashboard":

    st.title(
        "🎓 AI Feedback Intelligence & "
        "Recommendation System"
    )

    st.write(
        "Analyze student feedback, identify major issues, "
        "and generate AI-powered recommendations."
    )

    st.header(
        "📋 Feedback Statistics"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Feedback",
        total_feedback
    )

    col2.metric(
        "Duplicate Feedback",
        duplicate_feedback
    )

    col3.metric(
        "Unique Feedback",
        unique_feedback
    )

    col4.metric(
        "Cleaned Feedback",
        total_cleaned_feedback
    )

    st.header(
        "📈 Sentiment Overview"
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Positive",
        positive_feedback
    )

    col2.metric(
        "Negative",
        negative_feedback
    )

    sentiment_counts = (
        analyzed_df["sentiment"]
        .value_counts()
    )

    fig = px.pie(
        values=sentiment_counts.values,
        names=sentiment_counts.index,
        title="Sentiment Distribution"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.header(
        "🎯 Feedback Topics"
    )

    topic_counts = (
        analyzed_df["topic"]
        .value_counts()
    )

    fig = px.bar(
        x=topic_counts.index,
        y=topic_counts.values,
        labels={
            "x": "Topic",
            "y": "Number of Feedback"
        },
        title="Feedback by Topic"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.header(
        "🚨 Priority Issues"
    )

    priority_display = topic_summary[
        [
            "topic",
            "total_feedback",
            "negative_feedback",
            "negative_percentage",
            "priority_score",
            "priority"
        ]
    ].sort_values(
        "priority_score",
        ascending=False
    )

    st.dataframe(
        priority_display,
        use_container_width=True,
        hide_index=True
    )

elif page == "Sentiment Analysis":

    st.title(
        "📈 Sentiment Analysis"
    )

    st.write(
        "Analysis of positive and negative "
        "student feedback."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Analyzed",
        len(analyzed_df)
    )

    col2.metric(
        "Positive",
        positive_feedback
    )

    col3.metric(
        "Negative",
        negative_feedback
    )

    sentiment_counts = (
        analyzed_df["sentiment"]
        .value_counts()
    )

    fig = px.pie(
        values=sentiment_counts.values,
        names=sentiment_counts.index,
        title="Sentiment Distribution"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader(
        "📝 Analyzed Feedback"
    )

    st.dataframe(
        analyzed_df[
            [
                "feedback",
                "sentiment",
                "confidence"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )

elif page == "Topic Analysis":

    st.title(
        "🎯 Topic Analysis"
    )

    st.write(
        "Feedback grouped into academic topics."
    )

    topic_counts = (
        analyzed_df["topic"]
        .value_counts()
    )

    fig = px.bar(
        x=topic_counts.index,
        y=topic_counts.values,
        labels={
            "x": "Topic",
            "y": "Number of Feedback"
        },
        title="Feedback by Topic"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader(
        "Topic Distribution"
    )

    st.dataframe(
        topic_counts.reset_index(
            name="Feedback Count"
        ),
        use_container_width=True,
        hide_index=True
    )

elif page == "Priority Issues":

    st.title(
        "🚨 Priority Issues"
    )

    st.write(
        "Priority is calculated using feedback frequency "
        "and negative feedback percentage."
    )

    priority_display = topic_summary[
        [
            "topic",
            "total_feedback",
            "negative_feedback",
            "negative_percentage",
            "priority_score",
            "priority"
        ]
    ].sort_values(
        "priority_score",
        ascending=False
    )

    st.dataframe(
        priority_display,
        use_container_width=True,
        hide_index=True
    )

    highest_priority = (
        priority_display.iloc[0]
    )

    st.subheader(
        "🔥 Highest Priority Issue"
    )

    st.write(
        f"**Topic:** "
        f"{highest_priority['topic']}"
    )

    st.write(
        f"**Priority:** "
        f"{highest_priority['priority']}"
    )

    st.write(
        f"**Priority Score:** "
        f"{highest_priority['priority_score']}/100"
    )

    st.write(
        f"**Total Feedback:** "
        f"{highest_priority['total_feedback']}"
    )

    st.write(
        f"**Negative Feedback:** "
        f"{highest_priority['negative_feedback']}"
    )

    st.write(
        f"**Negative Percentage:** "
        f"{highest_priority['negative_percentage']}%"
    )

elif page == "AI Recommendation":

    st.title(
        "🤖 AI Recommendation"
    )

    try:

        with open(
            "ai_recommendation.txt",
            "r",
            encoding="utf-8"
        ) as file:

            ai_result = file.read()

        st.write(
            ai_result
        )

    except FileNotFoundError:

        st.info(
            "The AI recommendation will be generated "
            "by the Ask AI system."
        )

    st.subheader(
        "📚 RAG Evidence"
    )

    try:

        with open(
            "rag_evidence.txt",
            "r",
            encoding="utf-8"
        ) as file:

            rag_evidence = file.read()

        with st.expander(
            "View supporting guidelines"
        ):

            st.write(
                rag_evidence
            )

    except FileNotFoundError:

        st.warning(
            "RAG evidence file not found."
        )

elif page == "🤖 Ask AI":

    st.title(
        "🤖 AI Feedback Assistant"
    )

    st.write(
        "Ask questions about student feedback, "
        "sentiment, topics, priority issues, "
        "academic guidelines and recommended actions."
    )

    if client is None:

        st.error(
            "Groq API key is not configured."
        )

        st.write(
            "Set your API key in PowerShell:"
        )

        st.code(
            '$env:GROQ_API_KEY="YOUR_API_KEY"'
        )

        st.stop()

    if "messages" not in st.session_state:

        st.session_state.messages = []

    for message in st.session_state.messages:

        with st.chat_message(
            message["role"]
        ):

            st.write(
                message["content"]
            )

    question = st.chat_input(
        "Ask something about the feedback..."
    )

    if question:

        with st.chat_message(
            "user"
        ):

            st.write(
                question
            )

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question
            }
        )

        with st.chat_message(
            "assistant"
        ):

            with st.spinner(
                "Analyzing your feedback..."
            ):

                try:

                    feedback_results = (
                        search_feedback(
                            question,
                            top_k=5
                        )
                    )

                    feedback_context = ""

                    for item in feedback_results:

                        feedback_context += f"""

Student Feedback:
{item['feedback']}

Sentiment:
{item['sentiment']}

Topic:
{item['topic']}

Confidence:
{item['confidence']}

Similarity:
{item['similarity']}

--------------------------------
"""

                    guideline_results = (
                        search_knowledge_base(
                            question,
                            top_k=3
                        )
                    )

                    guideline_context = ""

                    for item in guideline_results:

                        guideline_context += f"""

Source:
{item['filename']}

Guideline:
{item['text']}

Similarity:
{item['similarity']}

--------------------------------
"""

                    priority_context = (
                        topic_summary[
                            [
                                "topic",
                                "total_feedback",
                                "negative_feedback",
                                "negative_percentage",
                                "priority_score",
                                "priority"
                            ]
                        ]
                        .sort_values(
                            "priority_score",
                            ascending=False
                        )
                        .to_string(
                            index=False
                        )
                    )

                    project_context = f"""

PROJECT STATISTICS
==================

Total Feedback:
{total_feedback}

Duplicate Feedback:
{duplicate_feedback}

Unique Feedback:
{unique_feedback}

Cleaned Feedback:
{total_cleaned_feedback}

Positive Feedback:
{positive_feedback}

Negative Feedback:
{negative_feedback}

PRIORITY ANALYSIS
=================

{priority_context}

RELEVANT STUDENT FEEDBACK
=========================

{feedback_context}

RELEVANT ACADEMIC GUIDELINES
============================

{guideline_context}

"""

                    system_prompt = """
You are an AI assistant for an Academic
Feedback Intelligence System.

Your job is to answer questions using
the project's actual data.

RULES:

1. Use the supplied project data.

2. Never invent statistics.

3. Never invent student feedback.

4. Never claim that an action has been
   completed unless the supplied data
   explicitly says it has been completed.

5. Clearly distinguish between:
   - feedback evidence
   - analysis
   - priority
   - recommendation
   - guideline evidence

6. If information is unavailable,
   say that it is unavailable.

7. Give direct and understandable answers.

8. When asked what should be done,
   provide practical recommended actions.

9. A recommendation is NOT a completed action.

10. Use evidence from the feedback whenever
    possible.
"""

                    user_prompt = f"""
Here is the project information:

{project_context}

User Question:

{question}

Answer the user's question using only
the project information.

If the user asks what actions should be
taken, provide recommended actions.

Do not invent completed actions.
"""

                    response = (
                        client
                        .chat
                        .completions
                        .create(

                            model=(
                                "openai/gpt-oss-20b"
                            ),

                            messages=[
                                {
                                    "role": "system",
                                    "content": system_prompt
                                },
                                {
                                    "role": "user",
                                    "content": user_prompt
                                }
                            ],

                            temperature=0.2,

                            max_tokens=600
                        )
                    )

                    answer = (
                        response
                        .choices[0]
                        .message
                        .content
                    )

                    st.write(
                        answer
                    )

                    with st.expander(
                        "📝 Relevant Student Feedback"
                    ):

                        if feedback_results:

                            for item in feedback_results:

                                st.write(
                                    f"**Feedback:** "
                                    f"{item['feedback']}"
                                )

                                st.write(
                                    f"Sentiment: "
                                    f"{item['sentiment']}"
                                )

                                st.write(
                                    f"Topic: "
                                    f"{item['topic']}"
                                )

                                st.write(
                                    "---"
                                )

                        else:

                            st.write(
                                "No relevant feedback found."
                            )

                    with st.expander(
                        "📚 RAG Supporting Guidelines"
                    ):

                        if guideline_results:

                            for item in guideline_results:

                                st.write(
                                    f"**Source:** "
                                    f"{item['filename']}"
                                )

                                st.write(
                                    item["text"]
                                )

                                st.write(
                                    "---"
                                )

                        else:

                            st.write(
                                "No relevant guideline found."
                            )

                    with st.expander(
                        "📊 Project Statistics Used"
                    ):

                        st.write(
                            f"Total Feedback: "
                            f"{total_feedback}"
                        )

                        st.write(
                            f"Duplicate Feedback: "
                            f"{duplicate_feedback}"
                        )

                        st.write(
                            f"Unique Feedback: "
                            f"{unique_feedback}"
                        )

                        st.write(
                            f"Cleaned Feedback: "
                            f"{total_cleaned_feedback}"
                        )

                        st.write(
                            f"Positive Feedback: "
                            f"{positive_feedback}"
                        )

                        st.write(
                            f"Negative Feedback: "
                            f"{negative_feedback}"
                        )

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer
                        }
                    )

                except Exception as e:

                    st.error(
                        "An error occurred while "
                        "generating the AI response."
                    )

                    st.code(
                        str(e)
                    )

st.markdown(
    """
    <style>

    .main-title {
        font-size: 40px;
        font-weight: bold;
        text-align: center;
    }

    </style>
    """,
    unsafe_allow_html=True
)
