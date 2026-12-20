
import os
import streamlit as st

# Project root: directory containing app.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# FAISS directory
INDEX_DIR = os.path.join(
    BASE_DIR,
    "faiss_index",
    "faiss_index"
)

# Required files
INDEX_PATH = os.path.join(INDEX_DIR, "index.faiss")
CHUNKS_PATH = os.path.join(INDEX_DIR, "chunks.json")
CONFIG_PATH = os.path.join(INDEX_DIR, "config.json")
MANIFEST_PATH = os.path.join(
    INDEX_DIR,
    "documents_manifest.json"
)

# Check folder
if not os.path.isdir(INDEX_DIR):

    st.error("FAISS folder is missing!")

    st.write("Expected location:", INDEX_DIR)

    st.stop()

# Check individual files
required_files = [
    INDEX_PATH,
    CHUNKS_PATH,
    CONFIG_PATH,
    MANIFEST_PATH
]

missing_files = [
    path for path in required_files
    if not os.path.isfile(path)
]

if missing_files:

    st.error("Some FAISS files are missing.")

    st.write("Missing files:")

    for path in missing_files:
        st.code(path)

    st.write("Files currently found:")

    st.write(os.listdir(INDEX_DIR))

    st.stop()

st.success("All four FAISS files found!")
