"""
Gemini-based re-ranking and answer generation.
Uses Google's Gemini model for intelligent passage ranking and final answer generation.
"""

import google.generativeai as genai
import os
import json
from typing import List, Dict, Any
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Configure Gemini API
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    print("Warning: GOOGLE_API_KEY not found in environment variables")
else:
    print(f"Using API key: {api_key[:10]}...")

genai.configure(api_key=api_key)
model = genai.GenerativeModel("gemini-2.5-flash")

def re_rank(question: str, passages: List[Dict[str, Any]]) -> List[int]:
    """
    Re-rank passages using Gemini based on relevance to the question.
    
    Args:
        question: The user's question
        passages: List of passage dictionaries with 'text' and other metadata
        
    Returns:
        List of indices representing the re-ranked order
    """
    if not passages:
        return []
    
    # Create prompt for re-ranking
    prompt = f"""We have {len(passages)} candidate passages for answering the question: "{question}"

Please rank these passages from most relevant (1) to least relevant ({len(passages)}) for answering the question.
Return only a JSON list of numbers representing the ranking order (1-indexed).

Passages:
"""
    
    for i, passage in enumerate(passages, 1):
        prompt += f"\n{i}. {passage['text'][:500]}{'...' if len(passage['text']) > 500 else ''}\n"
    
    prompt += "\nReturn only a JSON array like [3, 1, 2, ...] representing the ranking from most to least relevant."
    
    try:
        response = model.generate_content(prompt)
        
        # Check if response is valid
        if not response or not response.text:
            print("Warning: Empty response from Gemini API, using original order")
            return list(range(len(passages)))
        
        response_text = response.text.strip()
        
        # Check if response contains JSON
        if not response_text or response_text == "":
            print("Warning: Empty response text from Gemini API, using original order")
            return list(range(len(passages)))
        
        # Try to extract JSON from response (sometimes Gemini adds extra text)
        import re
        json_match = re.search(r'\[.*?\]', response_text)
        if json_match:
            json_str = json_match.group(0)
        else:
            json_str = response_text
        
        ranking = json.loads(json_str)
        
        # Validate ranking is a list of numbers
        if not isinstance(ranking, list) or not all(isinstance(x, int) for x in ranking):
            print("Warning: Invalid ranking format from Gemini API, using original order")
            return list(range(len(passages)))
        
        # Convert 1-indexed ranking to 0-indexed indices
        chosen_idx = [r - 1 for r in ranking if 1 <= r <= len(passages)]
        
        # Ensure we have all indices
        if len(chosen_idx) != len(passages):
            print(f"Warning: Incomplete ranking ({len(chosen_idx)}/{len(passages)}), filling with original order")
            missing_idx = [i for i in range(len(passages)) if i not in chosen_idx]
            chosen_idx.extend(missing_idx)
            
        return chosen_idx[:len(passages)]  # Ensure we don't exceed passage count
    
    except (json.JSONDecodeError, Exception) as e:
        print(f"Error in re-ranking: {e}")
        print(f"Response text: {response.text[:200] if response and response.text else 'No response'}...")
        # Fallback to original order
        return list(range(len(passages)))

def generate_answer(question: str, context: str) -> str:
    """
    Generate an answer using Gemini based on the provided context.
    
    Args:
        question: The user's question
        context: Relevant context passages
        
    Returns:
        Generated answer
    """
    prompt = f"""Answer the question using only the context provided below. Be concise and accurate.
If the context doesn't contain enough information to answer the question, say so.

Context:
{context}

Question: {question}

Answer:"""
    
    try:
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        return f"Error generating answer: {str(e)}"

def generate_answer_with_sources(question: str, ranked_passages: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Generate an answer with source attribution.
    
    Args:
        question: The user's question
        ranked_passages: List of ranked passage dictionaries
        
    Returns:
        Dictionary with answer and sources
    """
    if not ranked_passages:
        return {
            "answer": "No relevant passages found to answer the question.",
            "sources": []
        }
    
    # Combine top passages for context
    context_parts = []
    sources = []
    
    for i, passage in enumerate(ranked_passages[:3]):  # Use top 3 passages
        context_parts.append(f"Source {i+1}: {passage['text']}")
        sources.append({
            "index": i + 1,
            "title": passage.get("title", "Unknown"),
            "similarity": passage.get("similarity", 0.0),
            "text_preview": passage["text"][:200] + "..." if len(passage["text"]) > 200 else passage["text"]
        })
    
    context = "\n\n".join(context_parts)
    answer = generate_answer(question, context)
    
    return {
        "answer": answer,
        "sources": sources,
        "context_used": len(context_parts)
    }
