from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from transformers import pipeline
from transformers import pipeline
import pandas as pd
import re


sentiment_model = pipeline(
    "sentiment-analysis",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
)



df = pd.read_csv("feedback_200_only_text.csv")


print("\nDataset shape:", df.shape)



print("Number of rows:", len(df))

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())



df = df.dropna(subset=["feedback"])





def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


df["clean_feedback"] = df["feedback"].apply(clean_text)




df = df.drop_duplicates(subset=["feedback"])
df = df.reset_index(drop=True)


print(df.shape)


df.to_csv("feedback_cleaned.csv", index=False)
print("Cleaned dataset saved successfully.")






all_texts = df["clean_feedback"].tolist()
results = sentiment_model(
    all_texts,
    batch_size=8
)
df["sentiment"] = [result["label"] for result in results]
df["confidence"] = [result["score"] for result in results]


print("\nSentiment distribution:")
print(df["sentiment"].value_counts())


sentiment_percentage = (
    df["sentiment"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("Sentiment Percentage:",sentiment_percentage)

df.to_csv("feedback_with_sentiment.csv", index=False)
print("dataset saved successfully.")


topic_keywords = {
    "Teaching": [
        "teacher", "teaching", "lecture", "explain",
        "explanation", "instructor", "faculty", "class"
    ],

    "Practical": [
        "practical", "coding", "programming", "lab",
        "hands-on", "project", "practice"
    ],

    "Assignments": [
        "assignment", "deadline", "workload",
        "submission", "task"
    ],

    "Infrastructure": [
        "computer", "internet", "wifi", "equipment",
        "classroom", "projector", "facility", "facilities",
        "infrastructure", "system", "laboratory"
    ],

    "Course Content": [
        "course", "content", "syllabus", "topic",
        "curriculum", "theory", "subject"
    ],

    "Examination": [
        "exam", "examination", "question paper",
        "marks", "evaluation", "timetable", "test"
    ],

    "Faculty Support": [
        "doubt", "guidance", "mentor", "support",
        "help", "assistance", "academic"
    ],

    "Attendance": [
        "attendance", "absent", "presence",
        "shortage", "attendance portal"
    ]
}


def detect_topic(text):
    text = text.lower()

    scores = {}

    for topic, keywords in topic_keywords.items():
        score = 0

        for keyword in keywords:
            if keyword in text:
                score += 1

        scores[topic] = score

    best_topic = max(scores, key=scores.get)

    if scores[best_topic] == 0:
        return "Other"

    return best_topic


df["topic"] = df["clean_feedback"].apply(detect_topic)


print(
    df[["clean_feedback","sentiment","confidence","topic"]] 
)


print("\nTopic Distribution:")
print(df["topic"].value_counts())


df.to_csv("feedback_analyzed.csv", index=False)
print("dataset saved successfully.")


negative_counts = (
    df[df["sentiment"] == "NEGATIVE"]
    .groupby("topic")
    .size()
)
print("\nNegative Feedback by Topic:")
print(negative_counts)



topic_summary = df.groupby("topic").agg(
    total_feedback=("feedback", "count"),
    negative_feedback=("sentiment", lambda x: (x == "NEGATIVE").sum())
).reset_index()




topic_summary["negative_percentage"] = (
    topic_summary["negative_feedback"]
    / topic_summary["total_feedback"]
    * 100
).round(2)




topic_summary["priority_score"] = (
    topic_summary["total_feedback"]
    * topic_summary["negative_percentage"]
)
topic_summary["priority_score"] = (
    topic_summary["priority_score"]
    / topic_summary["priority_score"].max()
    * 100
).round(2)



def priority_level(score):
    if score >= 70:
        return "HIGH"
    elif score >= 40:
        return "MEDIUM"
    else:
        return "LOW"

topic_summary["priority"] = (
    topic_summary["priority_score"]
    .apply(priority_level)
)

print(
    topic_summary.sort_values(
        "priority_score",
        ascending=False
    ).to_string(index=False)
)



highest_priority = topic_summary.sort_values(
    "priority_score",
    ascending=False
).iloc[0]

print("\n🔥 Highest Priority Issue:")
print("Topic:", highest_priority["topic"])
print("Priority Score:", highest_priority["priority_score"])
print("Priority Level:", highest_priority["priority"])



topic_summary.to_csv(
    "topic_priority_analysis.csv",
    index=False
)
print("dataset saved successfully.")




loader = DirectoryLoader(
    "knowledge_base_RAG",
    glob="*.txt",
    loader_cls=TextLoader
)

documents = loader.load()

print("Documents loaded:", len(documents))





text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

print("Total chunks:", len(chunks))




embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)






vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"
)




highest_priority_topic = topic_summary.sort_values(
    "priority_score",
    ascending=False
).iloc[0]["topic"]

print("\nHighest Priority Topic:", highest_priority_topic)

issue_feedback = df[
    df["topic"] == highest_priority_topic
]["clean_feedback"].tolist()

feedback_text = "\n".join(issue_feedback)

query = f"""
Students have provided feedback about {highest_priority_topic}.

Feedback:
{feedback_text}

Find guidelines that are relevant to the problems
mentioned in this feedback.
"""



retrieved_docs = vectorstore.similarity_search(
    query,
    k=3
)




print("\n===== RAG RETRIEVED CONTEXT =====")

for doc in retrieved_docs:
    print("\n---")
    print(doc.page_content)


unique_context = list(dict.fromkeys(
    doc.page_content for doc in retrieved_docs
))

rag_context = "\n\n".join(unique_context)

with open("rag_evidence.txt", "w", encoding="utf-8") as file:
    file.write(rag_context)



rag_context = "\n\n".join(
    doc.page_content for doc in retrieved_docs
)

print("\n===== FINAL RAG CONTEXT =====")
print(rag_context)    

print("RAG evidence saved successfully.")


