from transformers import AutoTokenizer, T5ForConditionalGeneration
from utils import relative_path, Logger
from joblib import dump, load
import os
from langchain_community.document_loaders import CSVLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import TokenTextSplitter,RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA,LLMChain, create_history_aware_retriever
from langchain.prompts import PromptTemplate
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_community.llms import Ollama
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationChain
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.messages import HumanMessage, AIMessage


logger = Logger()
logger.info("Model module loaded")

class Model:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.model_path = relative_path(f"/models/{model_name}/model")
        self.tokenizer_path = relative_path(f"/models/{model_name}/tokenizer")
        if not os.path.exists(self.model_path):
            self.download_model()
            logger.info(f"Model {model_name} downloaded successfully")
        elif not os.path.exists(self.tokenizer_path) or os.path.exists(self.model_path):
            self.download_model()
            logger.info(f"Model {model_name} downloaded successfully")
        else:
            self.load_model()
            logger.info(f"Model {model_name} loaded successfully")
    
    def __str__(self) -> str:
        return f"Model Name: {self.model_name}\nModel Path: {self.model_path}\nTokenizer Path: {self.tokenizer_path}"
    
    def __repr__(self) -> str:
        self.__str__()

    def refresh_model(self):
        self.download_model()

    def download_model(self):
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = T5ForConditionalGeneration.from_pretrained(self.model_name)
        self.tokenizer.save_pretrained(self.tokenizer_path)
        self.model.save_pretrained(self.model_path)

    def load_model(self):
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = T5ForConditionalGeneration.from_pretrained(self.model_path)

    def generate_response(self, input_text: str):
        input_text = input_text
        inputs = self.tokenizer(input_text, return_tensors="pt", max_length=512, truncation=True)
        # Optimized for speed: use greedy decoding (num_beams=1) and reduce max_length
        outputs = self.model.generate(
            inputs.input_ids, 
            max_length=512,  # Reduced from 1080 for faster generation
            num_beams=1,  # Greedy decoding (faster than beam search)
            do_sample=False,  # Deterministic, faster
            early_stopping=True,
            pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
        )
        ret = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Reduced logging for performance
        return ret

class Chatbot:
    def __init__(self, model_name: str, csv_file: str, embedding_file: str, chunks_file: str,fass_index_file:str):
        self.model_name = model_name
        self._llm = None
        self.csv_file = relative_path(csv_file)
        self.embedding_file = relative_path(embedding_file)
        self.chunks_file = relative_path(chunks_file)
        self.fass_index_file = relative_path(fass_index_file)
        self.embeddings_saved = False
        self.chunks_saved = False
        self.faiss_index_saved = False
        self._db = None
        self._embeddings = None  # Cache embeddings
        self.memory = ConversationBufferMemory(memory_key="chat_history")
        # Shorter, more direct prompt for faster processing
        self.PROMPT_TEMPLATE = """Explain medical terms simply. Use context if provided.
        Context: {context}
        Question: {question}
        Answer:"""
        self.PROMPT = PromptTemplate.from_template(self.PROMPT_TEMPLATE)
        self._qa_chain = None
        self.chat_history = []
        # Cache RAG chain components for context-aware queries
        self._history_aware_retriever = None
        self._question_answer_chain = None
        self._contextualize_q_prompt = None
        self._qa_prompt = None


    @property
    def llm(self):
        if self._llm is None:
            logger.info("Loading LLM")
            # Aggressively optimize Ollama for 2-5 second responses
            self._llm = Ollama(
                model=self.model_name,
                temperature=0.0,  # Minimum temperature for fastest, most deterministic responses
                num_predict=150,  # Reduced from 256 for much faster generation
                top_k=10,  # Further reduced for faster sampling
                top_p=0.8,  # Reduced for speed
                repeat_penalty=1.1,
                num_ctx=1024,  # Reduced context window for faster processing
                num_thread=4,  # Use multiple threads if available
            )
            logger.info("LLM loaded successfully with speed-optimized parameters")
        return self._llm
    
    @property
    def embeddings(self):
        """Get or load embeddings model"""
        if self._embeddings is None:
            if os.path.exists(self.embedding_file):
                logger.info(f"Loading embeddings from pickle file: {self.embedding_file}")
                with open(self.embedding_file, "rb") as f:
                    self._embeddings = load(f)
                logger.info(f"Embeddings loaded successfully")
            else:
                logger.info("Creating new embeddings model")
                self._embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
                with open(self.embedding_file, "wb") as f:
                    dump(self._embeddings, f)
                logger.info(f"Embeddings saved to file: {self.embedding_file}")
        return self._embeddings
    
    @property
    def db(self):
        if self._db is None:
            logger.info("Loading and chunking documents")
            self._db = self.load_and_chunk_documents()
            logger.info("Documents loaded and chunked successfully")
        return self._db
    
    @property
    def qa_chain(self):
        if self._qa_chain is None:
            # Optimize retriever: use only 1 chunk for maximum speed
            retriever = self.db.as_retriever(
                search_kwargs={"k": 1}  # Only 1 chunk for fastest processing
            )
            self._qa_chain = RetrievalQA.from_chain_type(
                self.llm,
                retriever=retriever,
                chain_type_kwargs={"prompt": self.PROMPT},
                return_source_documents=False,  # Don't return source docs for speed
            )
        return self._qa_chain
    
    def load_and_chunk_documents(self):
        """
        Load documents from CSV file, chunk them, and create FAISS index.

        Args:
        - csv_file (str): Path to the CSV file containing documents.

        Returns:
        - FAISS: FAISS index containing chunked documents.
        """
        # Get embeddings (will load from cache if available)
        embeddings = self.embeddings
        
        # Load chunks if available
        chunks = None
        if os.path.exists(self.chunks_file):
            logger.info(f"Loading chunks from pickle file: {self.chunks_file}")
            with open(self.chunks_file, "rb") as f:
                chunks = load(f)
            self.chunks_saved = True
            logger.info(f"Chunks loaded successfully")
        
        # If chunks don't exist, create them
        if not self.chunks_saved:
            logger.info(f"Loading documents from CSV file: {self.csv_file}")
            loader = CSVLoader(file_path=self.csv_file)
            data = loader.load()

            # Chunk documents
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=128, chunk_overlap=50)
            chunks = text_splitter.split_documents(data)
            logger.info(f"Documents chunked successfully")
            with open(self.chunks_file, "wb") as f:
                dump(chunks, f)
            logger.info(f"Chunks saved to file: {self.chunks_file}")
        
        # Build FAISS index
        if os.path.exists(self.fass_index_file):
            logger.info(f"Loading FAISS index from file: {self.fass_index_file}")
            db = FAISS.load_local(self.fass_index_file, embeddings=embeddings, allow_dangerous_deserialization=True)
            self.faiss_index_saved = True
            logger.info(f"FAISS index loaded successfully")
        else:
            logger.info("Building FAISS index")
            db = FAISS.from_documents(chunks, embeddings)
            db.save_local(self.fass_index_file)
            logger.info(f"FAISS index saved to file: {self.fass_index_file}")
        return db
    
    def get_answer(self,data: dict):
        result = self.qa_chain(data)
        return result['result']
    
    def reset_conversation(self):
        self.chat_history = []
    
    def preload_components(self):
        """Pre-initialize all components to avoid lazy loading delays"""
        logger.info("Pre-loading chatbot components...")
        # Trigger loading of all components
        _ = self.llm  # Load LLM
        _ = self.db  # Load database/FAISS index
        _ = self.embeddings  # Load embeddings
        _ = self.qa_chain  # Load QA chain
        # Pre-create context-aware components
        _ = self._get_history_aware_retriever()
        _ = self._get_question_answer_chain()
        logger.info("All chatbot components pre-loaded successfully")

    def get_chatbot_answer(self, user_input: str,require_context=False):
        """
        Retrieve answer from the chatbot for a given query.

        Args:
        - llm (Ollama): Initialized Ollama model instance.
        - db (FAISS): FAISS index containing chunked documents.
        - query (str): Query for which the chatbot should provide an answer.

        Returns:
        - dict: Dictionary containing the chatbot's answer.
        """
        if require_context:
            history = self.memory.load_memory_variables({})
            if history['chat_history']:
                history = history['chat_history']
            else:
                history = ""
            data = {"query": user_input, "context": history}
            result = self.get_answer(data)
            self.memory.save_context({"chat_history": result})
        result = self.get_answer({"query": user_input})
        return result
    
    def _get_contextualize_q_prompt(self):
        """Get or create contextualize question prompt (cached)"""
        if self._contextualize_q_prompt is None:
            # Shorter prompt for faster processing
            contextualize_q_system_prompt = """Reformulate the question to be standalone. Don't answer, just reformulate."""
            self._contextualize_q_prompt = ChatPromptTemplate.from_messages(
                [
                    ("system", contextualize_q_system_prompt),
                    MessagesPlaceholder("chat_history"),
                    ("human", "{input}"),
                ]
            )
        return self._contextualize_q_prompt
    
    def _get_qa_prompt(self):
        """Get or create QA prompt (cached)"""
        if self._qa_prompt is None:
            # Shorter prompt for faster processing
            qa_system_prompt = """Explain medical terms simply. Use context: {context}"""
            self._qa_prompt = ChatPromptTemplate.from_messages(
                [
                    ("system", qa_system_prompt),
                    MessagesPlaceholder("chat_history"),
                    ("human", "{input}"),
                ]
            )
        return self._qa_prompt
    
    def _get_history_aware_retriever(self):
        """Get or create history-aware retriever (cached) - kept for backward compatibility"""
        if self._history_aware_retriever is None:
            # Use only 1 chunk for speed
            retriever = self.db.as_retriever(search_kwargs={"k": 1})
            contextualize_q_prompt = self._get_contextualize_q_prompt()
            self._history_aware_retriever = create_history_aware_retriever(
                self.llm, retriever, contextualize_q_prompt
            )
        return self._history_aware_retriever
    
    def _get_question_answer_chain(self):
        """Get or create question answer chain (cached)"""
        if self._question_answer_chain is None:
            qa_prompt = self._get_qa_prompt()
            self._question_answer_chain = create_stuff_documents_chain(self.llm, qa_prompt)
        return self._question_answer_chain
    
    def get_chatbot_answer_with_context(self, question):
        """Get chatbot answer with conversation context - FAST PATH for 2-5 second responses"""
        # FAST PATH: Use direct retrieval instead of history-aware (saves 1 LLM call)
        # This makes only ONE LLM call instead of two, significantly faster
        
        # Get relevant context directly (fast vector search) - limit to 200 chars
        retriever = self.db.as_retriever(search_kwargs={"k": 1})  # Only 1 chunk for speed
        docs = retriever.get_relevant_documents(question)
        context = ""
        if docs:
            context = docs[0].page_content[:200]  # Limit context to 200 chars
        
        # Build prompt with minimal history (last 2 exchanges only, max 100 chars each)
        recent_history = self.chat_history[-4:] if len(self.chat_history) > 4 else self.chat_history
        history_text = ""
        if recent_history:
            for msg in recent_history[-4:]:  # Only last 4 messages
                if isinstance(msg, HumanMessage):
                    history_text += f"Q: {msg.content[:80]}\n"  # Limit to 80 chars
                elif isinstance(msg, AIMessage):
                    history_text += f"A: {msg.content[:80]}\n"  # Limit to 80 chars
        
        # Ultra-compact prompt for fastest processing
        if context:
            prompt = f"Context: {context}\n\n{history_text}Q: {question}\nA:"
        else:
            prompt = f"{history_text}Q: {question}\nA:"
        
        # Single LLM call (much faster than history-aware retriever)
        response = self.llm.invoke(prompt)
        
        # Update chat history
        self.chat_history.extend([HumanMessage(content=question), AIMessage(content=response)])
        
        return response
    
