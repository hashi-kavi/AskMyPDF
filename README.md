# AskMyPDF


AskMyPDF is a modern Streamlit-based app that lets you chat with any PDF using state-of-the-art language models and vector search. The UI features a persistent sidebar, chat history, and source tracking for a seamless research experience.

## Features
- Upload and process PDF files
- Chat with your PDF using natural language
- See all previous questions and answers in the sidebar
- View sources for every answer (with page references)
- Clear chat and sources with one click
- Modern, responsive UI with tabs and persistent sidebar

## Requirements
- Python 3.8+
- Streamlit
- LangChain and related libraries
- Groq API key (for Llama-3.3-70b)
- HuggingFace account (for embeddings)

## Setup
1. Clone this repository:
   ```sh
   git clone https://github.com/hashi-kavi/AskMyPDF.git
   cd AskMyPDF
   ```
2. (Optional) Create and activate a virtual environment:
   ```sh
   python -m venv .venv
   .venv\Scripts\activate  # On Windows
   source .venv/bin/activate  # On macOS/Linux
   ```
3. Install dependencies:
   ```sh
   pip install -r requirements.txt
   ```

4. Set your Groq API key as an environment variable:
   ```sh
   set GROQ_API_KEY=your-groq-api-key-here  # On Windows
   export GROQ_API_KEY=your-groq-api-key-here  # On macOS/Linux
   ```
5. (Optional) For HuggingFace embeddings, login with:
   ```sh
   huggingface-cli login
   ```
6. Run the app:
   ```sh
   streamlit run app.py
   ```

## Usage
- Upload your PDF file using the Streamlit interface.
- Ask questions about the content and get instant answers.
- View sources for every answer in the "Sources" tab.
- Clear chat and sources from the sidebar at any time.


## Screenshots
![UI Screenshot](assets/image.png)

## License
MIT License

## Credits
- [LangChain](https://github.com/langchain-ai/langchain)
- [Streamlit](https://streamlit.io/)
- [Groq](https://groq.com/)
- [HuggingFace](https://huggingface.co/)
