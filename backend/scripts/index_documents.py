import os
import glob
import logging
from dotenv import load_dotenv
load_dotenv(override=True)

# document loaders and splitters
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.src.providers import get_embeddings, get_vector_store

# setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("indexer")


def index_docs():
    """
    This function performs an ETL procedure:
    it reads PDFs from backend/data, chunks them, and uploads vectors to the configured vector store.
    """

    # define the path of the pdf files
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_folder = os.path.join(current_dir, "../../backend/data")

    try:
        logger.info("Initializing embeddings and vector store ...")
        embeddings = get_embeddings()
        vector_store = get_vector_store(embeddings=embeddings)
        logger.info("Vector store ready.")
    except Exception as e:
        logger.error("Failed to initialize embeddings/vector store: %s", e)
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

    # Uploading to the vector store (the knowledge base)
    if all_splits:
        logger.info(f"Uploading {len(all_splits)} chunks to the vector store")
        try:
            vector_store.add_documents(documents=all_splits)
            logger.info("="*50)
            logger.info("Indexing Complete ! Knowledge Base ready.")
            logger.info(f"Total chunks indexed : {len(all_splits)}")
            logger.info("="*50)

        except Exception as e:
            logger.error(f"Failed to upload documents to the vector store : {e}")
            logger.error("Please check the vector store configuration and try again")
    else:
        logger.warning("No documents were processed.")


if __name__ == "__main__":
    index_docs()