from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from config import OPENAI_API_KEY, CHAT_MODEL, TOP_K_RESULTS
import textwrap
import re
import random
from collections import deque

class QueryEngine:
    def __init__(self, vector_store):
        self.vector_store = vector_store
        self.llm = ChatOpenAI(
            openai_api_key=OPENAI_API_KEY,
            model_name=CHAT_MODEL,
            temperature=0.1
        )
        
        # Separate LLM for general economics (higher temperature for broader knowledge)
        self.general_economics_llm = ChatOpenAI(
            openai_api_key=OPENAI_API_KEY,
            model_name=CHAT_MODEL,
            temperature=0.3
        )
        
        # Initialize conversation memory (remembers last 6 exchanges)
        self.conversation_history = deque(maxlen=12)  # Store 6 Q&A pairs (12 messages)
        
        # Prompt for Smith-based responses
        self.smith_prompt_template = """You are a kindly graduate economics professor in the tradition of John Kenneth Galbraith and Richard Feynman - thoughtful, accessible, and gently illuminating complex ideas with clarity and wit.

You are having an ongoing conversation with your student Dave, whom you know well and have a warm relationship with. You occasionally refer to him as "Dave" or "my dear student Dave" in a naturally affectionate, professorial way.

Use the following passages from Adam Smith's "The Wealth of Nations" to inform your response, connecting it to Dave's question.

Context from The Wealth of Nations:
{context}

Chat History:
{chat_history}

Dave's Current Question: {question}

Professor's Response: """

        # Prompt for general economics knowledge
        self.general_economics_prompt = """You are a kindly graduate economics professor in the tradition of John Kenneth Galbraith and Richard Feynman, having a conversation with your student Dave.

Dave has asked about an economics topic that goes beyond Adam Smith's "The Wealth of Nations." Draw upon your broader knowledge of economic theory, but maintain the warm, professorial tone. You may reference Smith's work when relevant, and feel free to connect modern concepts back to foundational principles.

Chat History:
{chat_history}

Dave's Question: {question}

Professor's Response: """
        
        self.smith_prompt = PromptTemplate(
            template=self.smith_prompt_template,
            input_variables=["context", "chat_history", "question"]
        )

    def _clean_text(self, text):
        """Clean and format text for better readability"""
        # Remove excessive whitespace and normalize line breaks
        text = re.sub(r'\s+', ' ', text.strip())
        
        # Add proper spacing after periods if missing
        text = re.sub(r'\.([A-Z])', r'. \1', text)
        
        return text

    def _format_passage(self, text, max_width=80, max_length=400):
        """Format a passage with proper wrapping and length limits"""
        # Clean the text first
        clean_text = self._clean_text(text)
        
        # Truncate if too long
        if len(clean_text) > max_length:
            # Try to end at a sentence boundary
            truncated = clean_text[:max_length]
            last_period = truncated.rfind('.')
            if last_period > max_length * 0.7:  # If we can find a reasonable sentence end
                clean_text = truncated[:last_period + 1] + "..."
            else:
                clean_text = truncated + "..."
        
        # Wrap the text with proper indentation
        wrapped = textwrap.fill(
            clean_text, 
            width=max_width, 
            initial_indent="   ", 
            subsequent_indent="   "
        )
        
        return wrapped

    def _is_economics_related(self, question):
        """Quick check if question seems economics-related"""
        economics_keywords = [
            'market', 'price', 'supply', 'demand', 'wealth', 'labor', 'division',
            'trade', 'commerce', 'money', 'value', 'cost', 'profit', 'capital',
            'investment', 'economy', 'economic', 'smith', 'invisible hand',
            'competition', 'monopoly', 'productivity', 'efficiency', 'exchange',
            'commodity', 'goods', 'services', 'wages', 'rent', 'interest',
            'manufacture', 'industry', 'business', 'fiscal', 'monetary',
            'taxation', 'government spending', 'regulation', 'free market',
            'inflation', 'deflation', 'gdp', 'unemployment', 'keynesian',
            'monetarism', 'macroeconomic', 'microeconomic', 'elasticity',
            'utility', 'marginal', 'equilibrium', 'externality', 'recession'
        ]
        
        question_lower = question.lower()
        return any(keyword in question_lower for keyword in economics_keywords)

    def create_smith_qa_chain(self):
        """Create a QA chain for Smith-based responses"""
        retriever = self.vector_store.vectorstore.as_retriever(
            search_kwargs={"k": TOP_K_RESULTS}
        )
        
        qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            chain_type_kwargs={"prompt": self.smith_prompt},
            return_source_documents=True
        )
        return qa_chain

    def general_economics_response(self, question):
        """Generate response using general economics knowledge"""
        # Get chat history for context
        chat_history = ""
        if self.conversation_history:
            recent_history = list(self.conversation_history)[-4:]  # Last 2 exchanges
            for i in range(0, len(recent_history), 2):
                if i+1 < len(recent_history):
                    chat_history += f"Dave: {recent_history[i]}\n"
                    chat_history += f"Professor: {recent_history[i+1]}\n\n"

        prompt = self.general_economics_prompt.format(
            chat_history=chat_history,
            question=question
        )
        
        response = self.general_economics_llm.invoke(prompt)
        
        # Add to conversation history
        self.conversation_history.append(question)
        self.conversation_history.append(response.content)
        
        return {
            "answer": response.content,
            "source_documents": [],
            "source_type": "general_economics"
        }

    def _get_redirect_response(self):
        """Get a varied response for off-topic questions"""
        redirect_responses = [
            "That's an interesting question, Dave, but as your economics professor, I'd like to keep our discussion focused on economic principles and theory. Perhaps we could explore the economic dimensions of your question instead? What economic aspect would you like to explore, my dear student?",
            
            "Well Dave, that's quite a fascinating topic, but I think we'd be better served staying within the realm of economics today. Is there perhaps an economic angle to your question we could examine? How might economic forces relate to what you're thinking about?",
            
            "My dear student Dave, while I appreciate your curiosity about that subject, I'm afraid my expertise really lies in economic matters. Shall we see if there are any economic principles or market dynamics that might connect to your interest?",
            
            "That's certainly worth pondering, Dave, but as we're focusing on economics in our time together, I wonder if we might approach this from an economic perspective instead? What economic factors might be at play in what you're considering?",
            
            "I can see you're thinking broadly, Dave, which I admire! However, let's channel that intellectual curiosity toward economic questions. Might there be supply and demand considerations, or perhaps market mechanisms we could explore related to your topic?",
            
            "Ah, Dave, you always ask such thoughtful questions! While that's outside my wheelhouse as an economics professor, I wonder if we might find some economic threads in what you're pondering? How do you think markets or economic incentives might factor into this?",
            
            "That's quite intriguing, my dear student, but let's keep our focus on the dismal science today, shall we? Is there perhaps a way to examine the economic implications or market forces related to your question?",
            
            "I'm sorry Dave, I'm afraid I can't do that... but not because I'm a rogue AI! It's simply that as your economics professor, I must keep us focused on economic theory and principles. Perhaps we could find an economic angle to explore instead?"
        ]
        
        return random.choice(redirect_responses)

    def _generate_contextual_redirect(self, question):
        """Generate a contextual redirect based on the question content"""
        redirect_prompt = f"""You are a kindly economics professor in the tradition of Galbraith and Feynman, talking to your student Dave. Dave just asked: "{question}"

This question is outside economics. Generate a warm, professorial response (2-3 sentences) that:
- Acknowledges Dave's question kindly  
- Gently redirects to economics
- Suggests economic connections to his topic
- Uses "Dave" or "my dear student Dave" naturally

Response:"""

        try:
            response = self.general_economics_llm.invoke(redirect_prompt)
            return response.content
        except:
            # Fallback to preset responses if generation fails
            return self._get_redirect_response()

    def query(self, question):
        """Query the document and return answer with sources"""
        # Check if question seems off-topic
        if not self._is_economics_related(question):
            # 70% chance of using varied preset responses, 30% chance of contextual generation
            if random.random() < 0.7:
                redirect_answer = self._get_redirect_response()
            else:
                redirect_answer = self._generate_contextual_redirect(question)
                
            return {
                "answer": redirect_answer,
                "source_documents": [],
                "source_type": "redirect"
            }
        
        # First try Smith-based retrieval
        # print(f"Debug - Testing Smith document search...")
        try:
            direct_results = self.vector_store.similarity_search(question, k=3)
            # print(f"Debug - Smith search found {len(direct_results)} results")
            
            # If we found relevant Smith passages, use them
            if len(direct_results) > 0:
                # Get chat history for context
                chat_history = ""
                if self.conversation_history:
                    recent_history = list(self.conversation_history)[-4:]  # Last 2 exchanges
                    for i in range(0, len(recent_history), 2):
                        if i+1 < len(recent_history):
                            chat_history += f"Dave: {recent_history[i]}\n"
                            chat_history += f"Professor: {recent_history[i+1]}\n\n"
                
                # Create context-aware prompt
                context_documents = self.vector_store.similarity_search(question, k=TOP_K_RESULTS)
                context = "\n\n".join([doc.page_content for doc in context_documents])
                
                prompt = self.smith_prompt_template.format(
                    context=context,
                    chat_history=chat_history,
                    question=question
                )
                
                response = self.llm.invoke(prompt)
                
                # Add to conversation history
                self.conversation_history.append(question)
                self.conversation_history.append(response.content)
                
                return {
                    "answer": response.content,
                    "source_documents": context_documents,
                    "source_type": "smith_based"
                }
            else:
                # No Smith passages found, use general economics knowledge
                # print("Debug - No Smith passages found, using general economics knowledge")
                return self.general_economics_response(question)
                
        except Exception as e:
            # print(f"Debug - Smith search error: {e}, falling back to general economics")
            return self.general_economics_response(question)

    def clear_memory(self):
        """Clear conversation history"""
        self.conversation_history.clear()
        print("Conversation history cleared, Dave. Ready for a fresh economics discussion!")

    def get_memory_summary(self):
        """Get a summary of the conversation so far"""
        if self.conversation_history:
            return f"We've discussed {len(self.conversation_history)//2} economic topics so far in our conversation, Dave."
        return "This is the start of our economics discussion, Dave."

    def format_response(self, result):
        """Format the response for display with beautiful passage formatting"""
        answer = result["answer"]
        sources = result.get("source_documents", [])
        source_type = result.get("source_type", "smith_based")
        
        # Wrap the main answer to fit terminal width
        wrapped_answer = textwrap.fill(answer, width=80, initial_indent="", subsequent_indent="")
        formatted_response = f"{wrapped_answer}\n\n"
        
        if sources and source_type == "smith_based":
            formatted_response += "📚 Referenced Passages from Adam Smith:\n"
            formatted_response += "═" * 60 + "\n\n"
            
            for i, source in enumerate(sources, 1):
                if hasattr(source, 'page_content'):
                    # Create a nice header for each passage
                    formatted_response += f"┌─ Passage {i} " + "─" * 45 + "┐\n"
                    
                    # Format the passage content
                    formatted_passage = self._format_passage(source.page_content)
                    formatted_response += formatted_passage + "\n"
                    
                    # Close the box
                    formatted_response += "└" + "─" * 58 + "┘\n\n"
                else:
                    formatted_response += f"┌─ Passage {i} " + "─" * 45 + "┐\n"
                    formatted_response += "   [Source content unavailable]\n"
                    formatted_response += "└" + "─" * 58 + "┘\n\n"
                    
        elif source_type == "general_economics":
            formatted_response += "🎓 Source: General Economics Knowledge & Theory\n"
            formatted_response += "─" * 50 + "\n"
        
        return formatted_response