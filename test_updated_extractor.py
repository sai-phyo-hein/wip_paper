#!/usr/bin/env python3
"""
Test script for the updated CustomGraphExtractor
"""

from langchain_community.chat_models import ChatLlamaCpp, ChatOpenAI
from langchain_core.documents import Document
from custom_extractor import CustomGraphExtractor

def test_updated_extractor():
    # Initialize LLM with GGUF model (original)
    llm = ChatLlamaCpp(
        model_path="models/gemma-3-1b-it-Q8_0.gguf",
        temperature=0.0,
        verbose=False,
        n_batch=64, 
        n_ctx=32768,
        kv_cache=True,
        logits_all=False,
        echo=False,
        n_threads=None
    )

    test_llm = ChatOpenAI(
        model_name="gpt-3.5-turbo",
        temperature=0.0,
        verbose=False,
        openai_api_key="api-key"
    )
    
    # Initialize extractor
    extractor = CustomGraphExtractor(test_llm, verbose=0)
    
    # Test documents
    test_documents = [
        Document(page_content=(
            "Context Engineering is a discipline focused on designing and optimizing the contextual information provided to AI systems to improve their performance and accuracy. "
            "It involves carefully crafting prompts, selecting relevant data, and structuring inputs to guide AI models towards desired outputs. "
            "By understanding the nuances of context, engineers can reduce ambiguity and enhance the reliability of AI-generated responses. "
            "This field draws from cognitive science, linguistics, and machine learning to create more intuitive human-AI interactions. "
            "Effective context engineering requires iterative testing and refinement to balance informativeness with conciseness. "
            "It plays a crucial role in applications ranging from natural language processing to autonomous systems. "
            "As AI models grow more sophisticated, context engineering becomes increasingly vital for achieving precise and contextually appropriate results. "
            "Practitioners must consider cultural, temporal, and situational factors when engineering contexts. "
            "Ultimately, context engineering bridges the gap between raw data and meaningful AI understanding."
        )),
        Document(page_content="Tesla was founded by Elon Musk. Tesla manufactures electric vehicles in California.")
    ]
    
    print("Testing updated CustomGraphExtractor...")
    print("=" * 50)
    
    # Test node extraction
    for i, doc in enumerate(test_documents):
        print(f"\nTesting document {i+1}: {doc.page_content}")
        print("-" * 30)
        
        # Extract nodes
        result = extractor.convert_to_graph_documents_chunked([doc])
        
        print(f"Extracted {len(result[0].nodes)} nodes:")
        for node in result[0].nodes:
            print(node.id, "|", node.type) 
        print(f"\nExtracted {len(result[0].relationships)} relationships:")
        for rel in result[0].relationships:
            print(rel.source.id, f"--[{rel.type}]-->", rel.target.id)
    
    print("\n" + "=" * 50)
    print("Test completed successfully!")
    
    # Clean up LLM to free memory
    print("Cleaning up LLM and freeing memory...")
    del extractor
    del llm
    del test_llm
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("Memory cleanup completed!")

if __name__ == "__main__":
    test_updated_extractor()