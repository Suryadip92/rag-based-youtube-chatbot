from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound
from video import extract_video_id
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from pydantic import BaseModel, HttpUrl, ValidationError
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature = 2.0, max_tokens=250)
parser = StrOutputParser()

# Pydantic validatio
class VideoRequest(BaseModel):
    video_url: HttpUrl

video_url = input("ENTER YOUTUBE VIDEO URl --> ")

try:
    video = VideoRequest(video_url=video_url)

except ValidationError as e:
    print("Invalid URL!")
    exit()

video_id = extract_video_id(str(video.video_url))
# Create vector store
vector_store = Chroma(
    embedding_function=GoogleGenerativeAIEmbeddings(model="gemini-embedding-001"),
    persist_directory="chroma_db",
    collection_name="sample"
)
# Check whether video already exists
existing_data = vector_store.get(where={"video_id": video_id}, include=["metadatas"])
if existing_data["ids"]:
    print("Video already exists in database.")
else:
    print("New video. Processing...")
    try:
        # Fetch transcript
        api = YouTubeTranscriptApi()
        transcript_list = api.fetch(video_id, languages=["en"])
        # Convert transcript into plain text
        transcript = " ".join(snippet.text for snippet in transcript_list)
        # Create chunks
        splitter = RecursiveCharacterTextSplitter(chunk_size=2000,chunk_overlap=100)
        chunk = splitter.create_documents([transcript])
        print(f"Total {len(chunk)} chunks created")
        # Add video ID as metadata
        for doc in chunk:
            doc.metadata["video_id"] = video_id
        # Store documents
        vector_store.add_documents(chunk)
        print("Video successfully stored.")
    except TranscriptsDisabled:
        print("No captions available for this video.")
        exit()
    except NoTranscriptFound:
        print("No English transcript found for this video.")
        exit()

    
# Retrieval
retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 4, "lambda_mult": 0.5}
)

def format_docs(retrieved_docs):
  context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
  return context_text

chat_history = []

with open("chat_history.txt", "a+", encoding="utf-8") as file:
    file.seek(0)
    for line in file:
        line = line.strip()

        if line.startswith("Human: "):
            chat_history.append(HumanMessage(content=line[7:]))

        elif line.startswith("AI: "):
            chat_history.append(AIMessage(content=line[4:]))


chat_template=ChatPromptTemplate([
    ("system","You are an intelligent YouTube Video Assistant powered by Retrieval-Augmented Generation (RAG). Your primary responsibility is to answer user questions based on the context retrieved from the YouTube video's transcript. {context_text}"),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human","{query}")
])

parallel_chain = RunnableParallel({
        "context_text": retriever | RunnableLambda(format_docs),
        "chat_history": RunnableLambda(lambda x: chat_history), 
        "query": RunnablePassthrough()
    })
final_prompt = parallel_chain | chat_template | model | parser


def view_chat_history():
    with open("chat_history.txt", "r", encoding="utf-8") as file:
        chat_data = file.read()

        if not chat_data:
            print("No chat found")
        else:
            print(chat_data) 

def clear_chat_history():
    with open("chat_history.txt", "w", encoding="utf-8") as file:
        pass
    chat_history.clear()
    print("Chat history cleared successfully!")


print("-"*100)
print("Type 'v' to view the chat history")
print("Type 'c' to clear the chat history")
print("Type 'exit' to end the chat")
print("-"*100,"\n")


while True:
    query = input("You >>> ")

    if query.lower() == "v":
        view_chat_history()
        print("\n")
        continue

    elif query.lower() == "c":
        clear_chat_history()
        print("\n")
        continue

    if query.lower() == "exit":
        print("\n")
        break

    result = final_prompt.invoke(query)
    print("\n")
    print("Ai >>> ",result)
    print("\n")

    chat_history.append(HumanMessage(content=query))
    chat_history.append(AIMessage(content=result))

    with open("chat_history.txt", "a", encoding="utf-8") as file:
        file.write(f"Human: {query}\n")
        file.write(f"AI: {result}\n")




