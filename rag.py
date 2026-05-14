from youtube_transcript_api import YouTubeTranscriptApi
from urllib.parse import urlparse, parse_qs

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

# -----------------------------
# OLLAMA MODEL
# -----------------------------
llm = ChatOllama(
    model="llama3"
)

# -----------------------------
# EMBEDDINGS
# -----------------------------
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = None


# -----------------------------
# EXTRACT VIDEO ID
# -----------------------------
def extract_video_id(url):
    parsed_url = urlparse(url)

    if parsed_url.hostname == "youtu.be":
        return parsed_url.path[1:]

    if parsed_url.hostname in (
        "www.youtube.com",
        "youtube.com"
    ):
        return parse_qs(parsed_url.query)["v"][0]

    return None


# -----------------------------
# CREATE VECTOR DB
# -----------------------------
def create_vector_db(video_url):
    global db

    try:
        print("Extracting video ID...")

        video_id = extract_video_id(video_url)

        if not video_id:
            return "Invalid YouTube URL."

        print("Fetching transcript...")

        api = YouTubeTranscriptApi()

        transcript = api.fetch(video_id)
        full_text = " ".join(
          [item.text for item in transcript]
        )

        document = Document(
            page_content=full_text
        )

        print("Splitting text...")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        docs = splitter.split_documents([document])

        print("Creating vector database...")

        db = Chroma.from_documents(
            documents=docs,
            embedding=embedding_model,
            persist_directory="youtube_db"
        )

        print("Database ready!")

        return "Video loaded successfully!"

    except Exception as e:
        print("ERROR:", e)
        return f"Error: {str(e)}"


# -----------------------------
# CHAT FUNCTION
# -----------------------------
def ask_question(question, chat_history=[]):
    global db

    if db is None:
        return "Please load a YouTube video first."

    retriever = db.as_retriever(
        search_kwargs={"k": 4}
    )

    docs = retriever.invoke(question)

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    history_text = ""

    for item in chat_history[-5:]:
        history_text += f"""
User: {item['question']}
Assistant: {item['answer']}
"""

    prompt = f"""
You are a smart YouTube AI assistant.

Conversation History:
{history_text}

Video Context:
{context}

Current User Question:
{question}

Instructions:
- Answer naturally
- Summarize if user asks
- Give bullet points if needed
- If answer not found, say:
  "I could not find that in the video."
"""

    response = llm.invoke(prompt)

    return response.content