import os
import glob
import logging
from dotenv import load_dotenv
load_dotenv(override=True)

# document loaders and splitters
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# azure components
from langchain_openai import AzureOpenAIEmbeddings
from langchain_community.vectorstores import AzureSearch

# setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("indexer")


def index_docs():
    """
    This function performs an ETL procedure:
    it reads PDFs from backend/data, chunks them, and uploads vectors to Azure AI Search.
    """

    # define the path of the pdf files
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_folder = os.path.join(current_dir, "../../backend/data")

    # environment variables check
    logger.info("="*50)
    logger.info("Environment Configuration Check: ")
    logger.info(f"AZURE_OPENAI_ENDPOINT: {os.getenv("AZURE_OPENAI_ENDPOINT")}")
    logger.info(f"AZURE_OPENAI_API_VERSION: {os.getenv("AZURE_OPENAI_API_VERSION")}")
    logger.info(f"AZURE_OPENAI_EMBEDDING_DEPLOYMENT: {os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")}")
    logger.info(f"AZURE_SEARCH_ENDPOINT: {os.getenv("AZURE_SEARCH_ENDPOINT")}")
    logger.info(f"AZURE_SEARCH_INDEX_NAME: {os.getenv("AZURE_SEARCH_INDEX_NAME")}")
    logger.info("="*50)

    # validating the required variables
    required_vars = [
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_API_KEY",
        "AZURE_SEARCH_ENDPOINT",
        "AZURE_SEARCH_API_KEY",
        "AZURE_SEARCH_INDEX_NAME"
    ]

    missing_vars = [var for var in required_vars if not os.getenv(var)]
    if missing_vars:
        logger.warning(f"Missing require variables : {missing_vars}")
        logger.warning("Please check your .env file and make sure all the variables are set")
        return
    
    # initializing the embedding model to use for the vector store
    try:
        logger.info("Initializing Azure OpenAI Embeddings ....")
        embeddings = AzureOpenAIEmbeddings(
            model=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT"),
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
        )
        logger.info("Embeddings Successfully Initialized !")
    except Exception as e:
        logger.error(f"Failed to initialize embeddings : {e}")
        logger.error("Please verify your Azure OpenAI deployment, API key and endpoint.")
        return
    
    # initializing Azure Search vector store
    try:
        logger.info("Initializing Azure Search Vector Store ....")
        vectore_store = AzureSearch(
            azure_search_endpoint=os.getenv("AZURE_SEARCH_ENDPOINT"),
            azure_search_key=os.getenv("AZURE_SEARCH_API_KEY"),
            index_name=os.getenv("AZURE_SEARCH_INDEX_NAME"),
            embedding_function=embeddings.embed_query
        )
        logger.info("Vector Store Successfully Initialized !")
    except Exception as e:
        logger.error(f"Failed to initialize Azure Search Vector Store : {e}")
        logger.error("Please verify your Azure Search API key, endpoint and index name.")
        return
    
    # finding all PDFs in the data folder
    pdf_files = glob.glob(os.path.join(data_folder, "*.pdf"))
    if not pdf_files:
        logger.warning(f"No PDF files found in {data_folder}. Please add files.")
    logger.info(f"Found {len(pdf_files)}, PDF files to process: \n {[os.path.basename(f) for f in pdf_files]}")

    # splitting the docs one by one into chunks of text
    all_splits = []
    for pdf_path in pdf_files:
        try:
            logger.info(f"Loading {os.path.basename(pdf_path)}")
            
            loader = PyPDFLoader(pdf_path)
            raw_docs = loader.load()

            # chunking strategy
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )
            splits = text_splitter.split_documents(raw_docs)
            for split in splits:
                split.metadata["source"] = os.path.basename(pdf_path)

            all_splits.extend(splits)

            logger.info(f"Split into {len(splits)} chunks.")

        except Exception as e:
            logger.error(f"Failed to process {os.path.basename(pdf_path)} : {e}")

    # Uploading to Azure Search Index (the knowledge base)
    if all_splits:
        logger.info(f"Uploading {len(all_splits)} chunks to Azure Search Index {os.getenv("AZURE_SEARCH_INDEX_NAME")}")
        try:
            vectore_store.add_documents(documents=all_splits)
            logger.info("="*50)
            logger.info("Indexing Complete ! Knowledge Base ready.")
            logger.info(f"Total chunks indexed : {len(all_splits)}")
            logger.info("="*50)
        
        except Exception as e:
            logger.error(f"Failed to upload documents to Azure Search : {e}")
            logger.error("Please check the Azure Search configuration and try again")
    else:
        logger.warning("No documents were processed.")


if __name__ == "__main__":
    index_docs()