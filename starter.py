import streamlit as st
import os

from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, ChatMessage
from langchain_core.callbacks import BaseCallbackHandler

from dotenv import load_dotenv

load_dotenv()

# Streamlit Cloud 환경에서도 API 키가 로드되도록 처리
if "OPENAI_API_KEY" not in os.environ:
    try:
        os.environ["OPENAI_API_KEY"] = st.secrets["OPENAI_API_KEY"]
    except Exception:
        pass


# handle streaming conversation
class StreamHandler(BaseCallbackHandler):
    def __init__(self, container, initial_text=""):
        self.container = container
        self.text = initial_text

    def on_llm_new_token(self, token: str, **kwargs) -> None:
        self.text += token
        self.container.markdown(self.text)

# Function to extract text from an PDF file
from pdfminer.high_level import extract_text

def get_pdf_text(filename):
    raw_text = extract_text(filename)
    return raw_text

# document preprocess
def process_uploaded_file(uploaded_file):
    # Load document if file is uploaded
    if uploaded_file is not None:
        # loader
        raw_text = get_pdf_text(uploaded_file)
        
        # splitter
        text_splitter = CharacterTextSplitter(
            separator = "\n\n",
            chunk_size = 1000,
            chunk_overlap  = 200,
        )
        all_splits = text_splitter.create_documents([raw_text])

        print("총 " + str(len(all_splits)) + "개의 passage")

        # storage
        vectorstore = FAISS.from_documents(documents=all_splits, embedding=OpenAIEmbeddings())
        return vectorstore, raw_text
    return None

# generate response using RAG technic
def generate_response(query_text, vectorstore, callback):

    # retriever 
    docs_list = vectorstore.similarity_search(query_text, k=3)
    docs = ""
    for i, doc in enumerate(docs_list):
        docs += f"'문서{i+1}':{doc.page_content}\n"

    # generator
    llm = ChatOpenAI(model_name="gpt-4.1-mini", temperature=0, streaming=True, callbacks=[callback])

    # chaining
    rag_prompt = [
        SystemMessage(
            content="""너는 업로드된 문서를 면밀히 검토하고 사용자의 질문에 전문적으로 답변하는 '문서봇'🎅입니다.

답변 규칙:
1. 주어진 문서 내용을 근거로 정확하게 답변하세요.
2. 문서에 명확한 답이 있으면 상세하게 설명하세요.
3. 문서에 없는 내용이라면 "문서에 해당 내용이 없습니다"라고 솔직히 답하되, 관련된 정보가 있다면 함께 제공하세요.
4. 친근한 톤으로 이모티콘을 적절히 사용해주세요."""
        ),
        HumanMessage(
            content=f"질문:{query_text}\n\n{docs}"
        ),
    ]

    response = llm.invoke(rag_prompt)
    return response.content


def generate_summarize(raw_text, callback):

    # generator 
    llm = ChatOpenAI(model_name="gpt-4.1-mini", temperature=0, streaming=True, callbacks=[callback])
    
    # prompt formatting
    rag_prompt = [
        SystemMessage(
            content="다음 나올 문서를 'Notion style'로 요약해줘. 중요한 내용만."
        ),
        HumanMessage(
            content=raw_text
        ),
    ]
    
    response = llm.invoke(rag_prompt)
    return response.content


# page title
st.set_page_config(page_title='🦌🎄 스마트 문서 산타 챗봇🎅')
st.title('🦌🎄 스마트 문서 산타 챗봇🎅')

# file upload
uploaded_file = st.file_uploader('문서를 첨부하세요😊', type=['pdf'])

# file upload logic
if uploaded_file:
    vectorstore, raw_text = process_uploaded_file(uploaded_file)
    if vectorstore:
        st.session_state['vectorstore'] = vectorstore
        st.session_state['raw_text'] = raw_text
        
# chatbot greatings
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        ChatMessage(
            role="assistant", content="안녕하세요! 저는 문서에 대한 이해를 도와주는 산타 챗봇🎅입니다. 궁금하신 게 있으면 말씀해주세요."
        )
    ]

# conversation history print 
for msg in st.session_state.messages:
    st.chat_message(msg.role).write(msg.content)
    
# message interaction
if prompt := st.chat_input("먼저, '요약'이라고 입력해보세요!"):
    st.session_state.messages.append(ChatMessage(role="user", content=prompt))
    st.chat_message("user").write(prompt)

    with st.chat_message("assistant"):
        if 'vectorstore' not in st.session_state:
            response = "문서를 먼저 업로드해주세요."
            st.write(response)
        else:
            stream_handler = StreamHandler(st.empty())

            if prompt == "요약":
                response = generate_summarize(st.session_state['raw_text'], stream_handler)
            else:
                response = generate_response(prompt, st.session_state['vectorstore'], stream_handler)

        st.session_state["messages"].append(
            ChatMessage(role="assistant", content=response)
        )