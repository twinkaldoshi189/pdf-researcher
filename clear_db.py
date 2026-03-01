#!/usr/bin/env python3
"""Helper script to clear the vector database."""
import shutil
import os

chroma_db_path = "./chroma_db"

if os.path.exists(chroma_db_path):
    shutil.rmtree(chroma_db_path)
    print(f"✓ Cleared vector database at {chroma_db_path}")
    print("\nYou can now run: python3 main.py your_document.pdf llama2")
else:
    print(f"No vector database found at {chroma_db_path}")
