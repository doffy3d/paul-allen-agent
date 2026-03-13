import os
import time
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from llama_index.core import VectorStoreIndex, Document
from llama_index.vector_stores.pinecone import PineconeVectorStore
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.core import Settings
from llama_index.core.node_parser import SimpleNodeParser

load_dotenv()

EMBEDDING_DIM = 1024  #required by task specs
INDEX_NAME = "paul-allen-wiki-enhanced"
WIKI_URL = "https://en.wikipedia.org/wiki/Paul_Allen"

#check API keys first
print("Checking API keys...")
openai_key = os.getenv("OPENAI_API_KEY")
pinecone_key = os.getenv("PINECONE_API_KEY")

if not openai_key:
    print("ERROR: OPENAI_API_KEY not found in .env file")
    exit(1)
print("OPENAI_API_KEY found")

if not pinecone_key:
    print("ERROR: PINECONE_API_KEY not found in .env file")
    exit(1)
print("PINECONE_API_KEY found")

#initialize Pinecone
print("\nConnecting to Pinecone...")
pc = Pinecone(api_key=pinecone_key)
print("Connected")

print("\nSetting up embedding model...")
Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small", dimensions=EMBEDDING_DIM)
print("Embedding model ready")

def create_pinecone_index():
    #Create Pinecone index if it doesn't exist
    existing_indexes = pc.list_indexes().names()
    print(f"\nExisting indexes: {existing_indexes}")
    
    if INDEX_NAME in existing_indexes:
        print(f"Index {INDEX_NAME} already exists, deleting it...")
        pc.delete_index(INDEX_NAME)
        time.sleep(5)
        print("Index deleted")
    
    print(f"Creating new index: {INDEX_NAME}")
    pc.create_index(
        name=INDEX_NAME, 
        dimension=EMBEDDING_DIM, 
        metric="cosine", 
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )
    print("Waiting for index to be ready (15 seconds)...")
    time.sleep(15)
    print("Index created")

def scrape_wikipedia_page(url):
    print(f"\nFetching {url}...")
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'} #Using common user agent to avoid being blocked
    response = requests.get(url, headers=headers)
    
    if response.status_code != 200:
        raise Exception(f"Failed to fetch page: {response.status_code}")
    
    soup = BeautifulSoup(response.content, 'html.parser')
    
    #wikipedia main content in this div
    content_div = soup.find('div', {'id': 'mw-content-text'})
    if not content_div:
        content_div = soup.find('main') #To main tag if the div isnt found
    
    if not content_div:
        raise Exception("Could not find Wikipedia content")
    
    paragraphs = content_div.find_all('p')
    text = "\n".join([p.get_text() for p in paragraphs])
    
    print(f"Extracted {len(text)} characters from {len(paragraphs)} paragraphs")
    
    return text

def create_and_store_index():
    print("\n" + "="*60)
    print("ENHANCED PAUL ALLEN WIKI INDEXER")
    print("="*60 + "\n")
    
    # 1. Set up index
    create_pinecone_index()
    
    # 2. Get data
    print("\nScraping Wikipedia...")
    text = scrape_wikipedia_page(WIKI_URL)
    
    # 3. Create document object
    print("\nCreating document object...")
    document = Document(text=text, metadata={"source": WIKI_URL, "title": "Paul Allen - Wikipedia", "scraped_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    
    # 4. Connect to Pinecone
    print("\nConnecting to Pinecone index...")
    pinecone_index = pc.Index(INDEX_NAME)
    vector_store = PineconeVectorStore(pinecone_index=pinecone_index)
    
    # 5. Generate embeddings and store them
    print("\nGenerating embeddings and storing in Pinecone...")
    print("This take time...")
    index = VectorStoreIndex.from_documents([document], vector_store=vector_store, show_progress=True, embed_model=Settings.embed_model)
    print("\nWaiting for data to be indexed")
    time.sleep(10)
    
    # 6. Verify the data was actually stored
    print("\n Checking stored data:")
    stats = pinecone_index.describe_index_stats()
    print(f"Total vectors: {stats['total_vector_count']}")
    print(f"Dimensions: {stats['dimension']}")
    
    # 7. Final message
    print("\n" + "="*60)
    if stats['total_vector_count'] > 0:
        print(f"SUCCESS! Indexed {stats['total_vector_count']} vectors")
        print(f"Index name: {INDEX_NAME}")
        print("\nYou can now run app_enhanced.py")
    else:
        print("ERROR: Index is still empty!")
        print("Trying alternative method...")
        
        # Alternative approach.....
        print("\nTrying manual chunking...")
        from llama_index.core.node_parser import SentenceSplitter
        
        parser = SentenceSplitter(chunk_size=512, chunk_overlap=50)
        nodes = parser.get_nodes_from_documents([document])
        
        print(f"Created {len(nodes)} chunks")
        
        for i, node in enumerate(nodes):
            print(f"   Adding chunk {i+1}/{len(nodes)}...")
            embedding = Settings.embed_model.get_text_embedding(node.text)
            node.embedding = embedding
        
        vector_store.add(nodes)
        time.sleep(5)
        
        stats = pinecone_index.describe_index_stats()
        print(f"\nAfter manual addition: {stats['total_vector_count']} vectors")
        
        if stats['total_vector_count'] > 0:
            print(f"SUCCESS! Indexed {stats['total_vector_count']} vectors")
        else:
            print("Failed to store data. Check Pinecone configuration.")
    
    print("="*60)

if __name__ == "__main__":
    create_and_store_index()