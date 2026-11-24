from fastapi import FastAPI, UploadFile, File, HTTPException
from pathlib import Path
from pydantic import BaseModel
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
import aiofiles

app = FastAPI()

upload_dir = Path("uploads")

upload_dir.mkdir(parents=True, exist_ok=True)


class User(BaseModel):
    uid: str
    name: str
    email: str


class UserQuery(BaseModel):
    question: str


@app.post("/save_user")
async def save_user(user: User):
    print(user)

    with open("output.txt", "a", encoding="utf-8") as f:
        f.write(f"{user.name}, {user.email}")

    return {"message": "User saved successfully"}


def get_vector_store():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2"
    )

    vector_store = Chroma(
        persist_directory="./chrome_db", embedding_function=embeddings
    )

    return vector_store


@app.post("/file_upload")
async def upload_file(file: UploadFile = File(...)):

    if not file.filename.strip():
        raise HTTPException(status_code=400, details="Provide a valid file")

    file_path = upload_dir / file.filename

    async with aiofiles.open(file_path, "wb") as buffer:
        while chunk := await file.read((1024 * 1024)):
            await buffer.write(chunk)

    loader = PyPDFLoader(file_path)

    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.split_documents(docs)

    Chroma.from_documents(
        documents=chunks,
        embedding=HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-mpnet-base-v2"
        ),
        persist_directory="./chrome_db",
    )

    file_path.unlink()

    return {"content_type": file.content_type, "message": "File uploaded successfully"}


def retriever(question: UserQuery):
    vector_store = get_vector_store()
    results = vector_store.similarity_search(query=question, k=3)

    return results


prompt_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a document assistant.
        Answer using only the provided context.
        If the answer is not available in the context,
        say you don't know.

        Context:
        {context}""",
        ),
        ("human", "{question}"),
    ]
)


class ChatRequest(BaseModel):
    question: str


@app.post("/llm_response")
async def get_llm_response(request: ChatRequest):
    llm = ChatOllama(model="qwen2.5-coder:3b", temperature=0.7)
    results = retriever(request.question)

    if not results:
        return {"message": "No response found"}

    context = "\n\n".join(result.page_content for result in results)

    prompt = prompt_template.format_messages(context=context, question=request.question)

    answer = await llm.ainvoke(prompt)

    return {"question": request.question, "answer": answer}
