import os
import chainlit as cl
from dotenv import load_dotenv
from pinecone import Pinecone
from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.pinecone import PineconeVectorStore
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.core import Settings
from llama_index.core.tools import QueryEngineTool, ToolMetadata
from llama_index.core.agent import ReActAgent

load_dotenv()

#initialize Pinecone
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

#set up global settings
Settings.llm = OpenAI(model="gpt-3.5-turbo", temperature=0.1, max_tokens=512)
Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small", dimensions=1024)

def load_vector_index():
    #load the existing Pinecone index
    print("Loading enhanced index...")
    pinecone_index = pc.Index("paul-allen-wiki-enhanced")
    
    #check status
    stats = pinecone_index.describe_index_stats()
    print(f"Index stats: {stats}")
    
    if stats['total_vector_count'] == 0: #works?
        print("Index is empty! Run index_enhanced.py first.")
    else:
        print(f"Index contains {stats['total_vector_count']} vectors")
    
    vector_store = PineconeVectorStore(pinecone_index=pinecone_index)
    index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
    print("Index loaded")
    return index

def check_query_allowed(query: str) -> tuple[bool, str]:
    query_lower = query.lower()

    paul_keywords = ["paul allen", "paul", "allen", "microsoft", "seahawks", "trail blazers", "vulcan", "octopus", "philanthropy", "co-founder", "gates", "seattle", "yacht", "born", "birth", "died", "death", "life", "career", "he", "him", "his"]
    
    for keyword in paul_keywords:
        if keyword in query_lower:
            return True, ""
        
    return False, "I can only answer questions about Paul Allen."

@cl.on_chat_start
async def start():
    index = load_vector_index()
    query_engine = index.as_query_engine(similarity_top_k=3) #k=5 - No big difference
    
    tools = [
        QueryEngineTool(
            query_engine=query_engine,
            metadata=ToolMetadata(name="paul_allen_knowledge_base", description="Provides information about Paul Allen - his life, career, yacht, philanthropy, and historical artifacts.")
        )
    ]
    
    agent = ReActAgent.from_tools(
        tools,
        llm=Settings.llm,
        verbose=True,
        max_iterations=5, #pls take a look at this
        system_prompt="""You are an expert on Paul Allen (Microsoft co-founder).
        
        CRITICAL RULES:
        1. ONLY answer questions about Paul Allen
        2. If the question is NOT about Paul Allen, respond with: "I can only answer questions about Paul Allen."
        3. If someone greets you (hi, hello), respond with: "Hello! I can answer questions about Paul Allen."
        4. Use the knowledge base tool for ALL questions about Paul Allen
        
        Examples:
        User: Who is Paul Allen? - Use tool and answer
        User: When was he born? - Use tool and answer
        User: Tell me about his yacht - Use tool and answer
        User: Who is Einstein? - "I can only answer questions about Paul Allen."
        User: How to bake a cake? - "I can only answer questions about Paul Allen."
        """
    )
    
    cl.user_session.set("agent", agent)
    
    await cl.Message(
        content="Hello! I can answer questions about Paul Allen. What would you like to know?"
    ).send()

@cl.on_message
async def handle_message(message: cl.Message):
    query = message.content.strip()
    query_lower = query.lower()
    
    greetings = ["hi", "hello", "hey", "zdravo", "cao", "ćao"]
    if query_lower in greetings or any(g in query_lower for g in ["how are you", "what's up"]):
        await cl.Message(content="Hello! I can answer questions about Paul Allen. What would you like to know?").send()
        return
    
    is_allowed, rejection_message = check_query_allowed(query)
    
    if not is_allowed:
        await cl.Message(content=rejection_message).send()
        return
    
    agent = cl.user_session.get("agent")
    
    if not agent:
        await cl.Message(content="Agent not initialized properly.").send()
        return
    
    try:
        response = agent.chat(query)

        answer = ""
       #just to be sure 
        if hasattr(response, 'response'):
            answer = response.response
        elif hasattr(response, 'text'):
            answer = response.text
        elif hasattr(response, 'message'):
            answer = response.message
        elif hasattr(response, 'content'):
            answer = response.content
        elif isinstance(response, str):
            answer = response
        elif isinstance(response, dict) and 'response' in response:
            answer = response['response']
        else:
            answer = str(response)
        
        if "Answer:" in answer:
            answer = answer.split("Answer:")[-1].strip()
        
        if answer:
            await cl.Message(content=answer).send()
        else:
            await cl.Message(content="I can only answer questions about Paul Allen.").send()
            
    except Exception as e:
        print(f"Error: {e}")
        
        #try to get ansfer from error if possible
        if hasattr(e, 'response') and e.response:
            await cl.Message(content=str(e.response)).send()
        else:
            await cl.Message(content="I can only answer questions about Paul Allen.").send()