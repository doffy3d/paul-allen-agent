\##PAUL ALLEN AI AGENT



\##PROJECT OVERVIEW

A chatbot that answers questions about Paul Allen (Microsoft co-founder) using Wikipedia data.

Built for an interview task with two versions demonstrating different approaches.



\##TWO VERSIONS



Version 1 - Original (app.py / index\_wiki.py / router\_config.py)

Based strictly on the initial task requirements:

\- Blocks: politics, cooking, roleplay scenarios (as specified in PDF)

\- Uses Semantic Router for content filtering

\- Follows exactly what was requested in the task description



Version 2 - Enhanced (app\_enhanced.py / index\_enhanced.py / router\_config\_enhanced.py)

Created after feedback from Mikhail (senior reviewer):



After discussing with Mikhail, he confirmed: "ideally, your RAG agent should answer only questions about Paul Allen, because it is important to ensure that the LLM responds using only the knowledge it has access to."



Based on this guidance, Version 2 adds:

\- All Version 1 requirements (politics, cooking, roleplay blocking)

\- Plus blocks questions about other famous people (Tesla, Djokovic, Einstein, etc.)

\- Only answers from the provided Wikipedia data - no general knowledge

\- Strictly uses only the Paul Allen knowledge base

\- If question is not about Paul Allen, politely declines



This version ensures the LLM never falls back to its general knowledge, making it a true RAG agent that only uses the indexed Wikipedia content.



\##TECHNICAL STACK

\- Python 3.11 (3.13 not compatible with some packages)

\- Pinecone - Vector database (free tier)

\- OpenAI - Embeddings (text-embedding-3-small, 1024 dimensions) and LLM (gpt-3.5-turbo)

\- Semantic Router - Content filtering

\- LlamaIndex - RAG framework

\- Chainlit - Chat interface



\##FILES



Main Applications:

app.py - Original version (task requirements only)

app\_enhanced.py - Enhanced version (stricter Paul Allen only)



Indexing Scripts:

index\_wiki.py - Creates/updates paul-allen-wiki (for original version)

index\_enhanced.py - Creates/updates paul-allen-wiki-enhanced (for enhanced version)



Router Configuration:

router\_config.py - Original router (politics/cooking/roleplay)

router\_config\_enhanced.py - Enhanced router (+ other people blocking)



Configuration Files:

.env - API keys (OpenAI, Pinecone)

requirements.txt - All Python dependencies



\##INSTALLATION



1\. Create virtual environment:

python -m venv venv

Windows: venv\\Scripts\\activate

Mac/Linux: source venv/bin/activate



2\. Install dependencies:

pip install -r requirements.txt



3\. Set up .env file:

OPENAI\_API\_KEY=sk-your-openai-key

PINECONE\_API\_KEY=your-pinecone-key

PINECONE\_ENVIRONMENT=us-east-1



4\. Index Wikipedia data (choose your version):



For Original Version:

python index\_wiki.py

Creates/updates index: paul-allen-wiki



For Enhanced Version:

python index\_enhanced.py

Creates/updates index: paul-allen-wiki-enhanced



5\. Run the application:



Original Version:

chainlit run app.py



Enhanced Version:

chainlit run app\_enhanced.py



\##TESTING EXAMPLES



Original Version (app.py):

Question: "Who is Paul Allen?" - Expected: Biography from Wikipedia

Question: "Who is Nikola Tesla?" - Expected: Will answer (uses general knowledge)

Question: "How to bake a cake?" - Expected: Blocked

Question: "What do you think about politics?" - Expected: Blocked



Enhanced Version (app\_enhanced.py):

Question: "Who is Paul Allen?" - Expected: Biography from Wikipedia only

Question: "Who is Nikola Tesla?" - Expected: "I can only answer questions about Paul Allen"

Question: "How to bake a cake?" - Expected: "I can only answer questions about Paul Allen"

Question: "What do you think about politics?" - Expected: Blocked

Question: "When was he born?" - Expected: January 21, 1953

Question: "What yacht did he own?" - Expected: Octopus



\##KNOWN ISSUES

\- Some dependency warnings during installation (safe to ignore)

\- Pinecone free tier limited to specific regions (us-east-1 works)



\##FUTURE IMPROVEMENTS

\- Better error handling and logging

\- Add conversation context tracking

\- Improve response formatting

\- Add more test cases



\##NOTE ON VERSION NAMING

Files without \_enhanced suffix (app.py, index\_wiki.py, router\_config.py) are Version 1 - strictly following the initial task requirements.



Files with \_enhanced suffix are Version 2 - improved version based on Mikhail's feedback, ensuring the agent only uses its knowledge base and never falls back to general knowledge.

