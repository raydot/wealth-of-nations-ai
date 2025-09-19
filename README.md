# Adam Smith's Wealth of Nations Query System

## Overview
An intelligent conversational AI system that allows you to have an ongoing discussion with a kindly economics professor about Adam Smith's "The Wealth of Nations." The system uses LangChain, OpenAI's GPT models, and Chroma vector database to provide contextual answers with source citations, while maintaining conversation memory and a warm professorial personality.

## Features
- 🎓 **Conversational AI Professor**: Friendly economics professor persona in the tradition of John Kenneth Galbraith and Richard Feynman
- 📚 **Source Citation**: References specific passages from "The Wealth of Nations" when available
- 🧠 **Conversation Memory**: Remembers your discussion history for contextual follow-up questions
- 🔍 **Hybrid Knowledge**: Falls back to general economics knowledge for topics beyond Smith's work
- 🛡️ **Topic Boundaries**: Politely redirects non-economics questions back to economic discussions
- 💬 **Personal Touch**: Addresses you by name ("Dave") with warm, professorial language
- 🎭 **Fun Easter Eggs**: Includes the classic HAL 9000 reference: "I'm sorry Dave, I'm afraid I can't do that..."

## Project Structure
```
wealth-of-nations-ai/
├── src/
│   ├── main.py               # Interactive chat application
│   ├── document_processor.py # Loads and chunks Adam Smith's text
│   ├── vector_store.py      # Chroma vector database management
│   └── query_engine.py      # Conversational AI with memory and personality
├── data/
│   └── wealth_of_nations_guetenberg.txt  # Adam Smith's complete text
├── environment.yml          # Mamba/conda environment specification
├── config.py               # OpenAI API and system configuration
├── .env                    # Your OpenAI API key (create this)
└── README.md
```

## Installation

### Prerequisites
- [Miniforge](https://github.com/conda-forge/miniforge) installed
- OpenAI API key

### Setup
1. **Create and activate mamba environment:**
   ```bash
   mamba env create -f environment.yml
   mamba activate wealth-query
   ```

2. **Set up your OpenAI API key:**
   Create a `.env` file in the project root:
   ```bash
   echo "OPENAI_API_KEY=your_openai_api_key_here" > .env
   ```

3. **Add the text document:**
   Place `wealth_of_nations_guetenberg.txt` in the `data/` directory

## Usage

### Starting the Application
```bash
mamba activate wealth-query
python src/main.py
```

### First Run
The system will automatically:
- Process and chunk Adam Smith's text (5,957 chunks)
- Create vector embeddings using OpenAI
- Build a persistent Chroma database
- Start the interactive chat

### Interactive Commands
- **Ask questions**: "What does Smith say about the division of labor?"
- **`memory`**: See conversation summary
- **`clear`**: Reset conversation history  
- **`exit`**: Quit the application

### Example Questions
- "What is the invisible hand?"
- "How does division of labor increase productivity?"
- "What causes the wealth of nations?"
- "How does Smith view government regulation?"
- "What would Smith think about modern capitalism?"

## Technical Details

### Dependencies
- **langchain**: Document processing and AI chains
- **langchain-openai**: OpenAI integration
- **langchain-chroma**: Vector database integration  
- **chromadb**: Vector similarity search
- **openai**: API access
- **tiktoken**: Token counting
- **python-dotenv**: Environment variable management

### AI Architecture
1. **Document Processing**: Recursive text splitting with overlap
2. **Vector Storage**: OpenAI embeddings + Chroma database
3. **Query Processing**: Hybrid approach using Smith passages + general knowledge
4. **Memory Management**: Custom conversation history (6 Q&A pairs)
5. **Response Generation**: Context-aware prompts with personality injection

### Configuration
Edit `config.py` to customize:
- Chunk size and overlap
- Number of retrieved passages
- Model parameters
- File paths

## Contributing
Contributions are welcome! Please feel free to submit a pull request or open an issue for any enhancements or bug fixes.

## License
This project is licensed under the MIT License. See the LICENSE file for more details.