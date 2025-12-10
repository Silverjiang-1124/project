"""
Streamlit entrypoint that delegates to the main app in kb_reader.py.
Keeping this thin avoids code duplication between app.py and kb_reader.py.
"""

from kb_reader import main


if __name__ == "__main__":
    main()
