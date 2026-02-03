# AskMyPDF

AskMyPDF is a Streamlit-based application that allows you to query and interact with the contents of PDF documents using modern language models and vector search.

## Features
- Upload and process PDF files
- Split documents into manageable chunks
- Embed and search content using vector databases
- Ask questions and retrieve relevant answers from your PDFs

## Requirements
- Python 3.8+
- Streamlit
- LangChain and related libraries
- OpenAI API key (or compatible embedding provider)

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
4. Set your OpenAI API key as an environment variable:
   ```sh
   set OPENAI_API_KEY=your-api-key-here  # On Windows
   export OPENAI_API_KEY=your-api-key-here  # On macOS/Linux
   ```
5. Run the app:
   ```sh
   streamlit run app.py
   ```

## Usage
- Upload your PDF file using the Streamlit interface.
- Ask questions about the content and get instant answers.

## License
MIT License

## Credits
- [LangChain](https://github.com/langchain-ai/langchain)
- [Streamlit](https://streamlit.io/)
- [OpenAI](https://openai.com/)
