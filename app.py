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
from router_config import setup_router

load_dotenv()

#initialize Pinecone
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

#settings
Settings.llm = OpenAI(model="gpt-3.5-turbo", temperature=0.1, max_tokens=512)
Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small", dimensions=1024)

#initialize router for content filtering
router = setup_router()

def load_vector_index():
    # TODO: Maybe add retry logic here?
    pinecone_index = pc.Index("paul-allen-wiki")
    vector_store = PineconeVectorStore(pinecone_index=pinecone_index)
    index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
    return index

def check_query_allowed(query: str) -> tuple[bool, str]:
    try:
        route = router(query)
        
        if route.name:
            #blocked categories with friendly messages
            messages = {
                "politics": "Sorry, I only know about Paul Allen. Politics is above my pay grade!",
                "cooking": "I'd love to help, but I'm not a chef!",
                "roleplay": "I'm here to talk about Paul Allen, not pretend to be someone else."
            }
            return False, messages.get(route.name, "I can only answer questions about Paul Allen.")
    except Exception as e:
        print(f"Router error (not critical): {e}")
    
    return True, ""

@cl.on_chat_start
async def start():
    index = load_vector_index()
    #create query engine
    query_engine = index.as_query_engine(similarity_top_k=5)
    
    #create tool from the query engine
    tools = [QueryEngineTool(query_engine=query_engine, metadata=ToolMetadata(name="paul_allen_knowledge_base", description="Use this for ANY questions about Paul Allen."))]
    
    #create ReAct agent - don't let it loop forever
    agent = ReActAgent.from_tools(tools, llm=Settings.llm,verbose=True, max_iterations=5, system_prompt="I AM A SPECIALIZED ASSISTANT FOR PAUL ALLEN ONLY. "
                  "If a question is not about Paul Allen's life, career, yacht, "
                  "philanthropy, or historical expeditions, I MUST respond with: "
                  "'I can only answer questions about Paul Allen.' "
                  "I will NOT use my general knowledge about other topics.") #kept verbose for transparency it shows how agent uses tools
    
    #store agent in session
    cl.user_session.set("agent", agent)
    
    #welcome message
    await cl.Message(content="Hello! I'm a specialized assistant for questions about Paul Allen. How can I help you today?").send()

@cl.on_message
async def handle_message(message: cl.Message):
    #check if query is allowed
    is_allowed, rejection_message = check_query_allowed(message.content)
    
    if not is_allowed:
        await cl.Message(content=rejection_message).send()
        return
    
    #get agent from session
    agent = cl.user_session.get("agent")
    
    if not agent:
        await cl.Message(content="Agent not initialized properly. Please restart the chat.").send()
        return
    
    #create a message for response
    msg = cl.Message(content="")
    await msg.send()
    
    try:
        response = agent.chat(message.content)
        
        msg.content = str(response)
        await msg.update()
            
    except Exception as e:
        msg.content = f"Error: {str(e)}"
        await msg.update()