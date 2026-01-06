#!/usr/bin/env python3
"""
Script to rebuild the vector store with all documents
Run this whenever you add new documents or want to refresh the database
"""

import os
import shutil
from src.data_loader import load_all_documents
from src.vectorstore import FaissVectorStore

def rebuild_vectorstore():
    """Rebuild FAISS vector store"""
    
    print("\n" + "="*60)
    print("🔄 REBUILDING VECTOR STORE")
    print("="*60 + "\n")
    
    # Step 1: Load all documents
    print("📚 Step 1: Loading documents...")
    data_directory = "data"
    documents = load_all_documents(data_directory)
    print(f"✅ Total documents loaded: {len(documents)}\n")
    
    # Step 2: Backup old vector store
    faiss_store_path = 'faiss_store'
    if os.path.exists(faiss_store_path):
        backup_path = f'{faiss_store_path}_backup'
        if os.path.exists(backup_path):
            shutil.rmtree(backup_path)
        shutil.move(faiss_store_path, backup_path)
        print(f"✅ Old vector store backed up to: {backup_path}\n")
    
    # Step 3: Build new vector store
    print("🔨 Step 2: Building new vector store...")
    store = FaissVectorStore('faiss_store')
    store.build_from_documents(documents)
    
    print("\n" + "="*60)
    print("✅ VECTOR STORE REBUILT SUCCESSFULLY!")
    print("="*60 + "\n")
    
    # Step 4: Test the vector store
    print("🧪 Step 3: Testing with sample queries...")
    test_queries = [
        "What is holiday?",
        "2025 holidays",
        "calendar"
    ]
    
    for query in test_queries:
        results = store.query(query, top_k=1)
        if results:
            print(f"\n✓ Query: '{query}'")
            print(f"  Found {len(results)} result(s)")
        else:
            print(f"\n✗ Query: '{query}' - No results found")
    
    print("\n" + "="*60)
    print("🎉 All done! Your system is ready to use.")
    print("="*60 + "\n")

if __name__ == "__main__":
    rebuild_vectorstore()
