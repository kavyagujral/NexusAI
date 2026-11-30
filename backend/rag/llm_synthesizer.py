"""
Nexus Spatiotemporal RAG Engine - LLM-Powered Explanation Synthesizer
=====================================================================
Uses the Groq API (LPU inference) to generate proper educational explanations
from retrieved video transcript, rather than just quoting raw captions.
Falls back to template-based synthesis when no API key is configured.
"""

import asyncio
from typing import Optional
import httpx
from backend.config import settings
from backend.utils.logger import logger

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

# ── Prompts ──────────────────────────────────────────────────────────────────

EXPLAIN_SYSTEM_PROMPT = """You are an expert educational video assistant for the Nexus platform.
You receive a transcript excerpt from an educational video along with a student's question.

Your job:
1. Answer the student's question ONLY using information present in the transcript.
2. Explain the concept clearly — do NOT just repeat or quote the transcript verbatim.
3. Rephrase, restructure, and elaborate on what the speaker said to make it easy to understand.
4. If the transcript does not contain enough information to properly answer the question, say:
   "This topic is not sufficiently covered in the video content."
5. Keep your answer concise (3-6 sentences) but substantive.
6. Do NOT invent information not present in the transcript.
7. Do NOT use markdown headers or bullet points — write flowing prose."""

SUMMARY_SYSTEM_PROMPT = """You are an expert educational video assistant for the Nexus platform.
You receive transcript excerpts from different sections of an educational video.

Your job:
1. Provide a clear, structured overview of what is taught in this video.
2. Organize by the main topics/concepts covered, in chronological order.
3. For each topic, briefly explain what the speaker teaches about it (don't just list topic names).
4. Keep the summary concise but informative (6-10 sentences total).
5. Do NOT invent information not present in the transcripts.
6. Use simple paragraph form with topic transitions."""


async def llm_explain(
    query: str,
    transcript: str,
    visual_context: str = "",
    start_time: str = "00:00",
) -> Optional[str]:
    """
    Calls Groq API to generate a proper explanation from transcript + query.
    Returns None if the API key is not set or the call fails (caller falls back to template).
    """
    api_key = settings.GROQ_API_KEY
    if not api_key:
        logger.debug("No GROQ_API_KEY configured — skipping LLM synthesis")
        return None

    user_message = (
        f"Student's question: {query}\n\n"
        f"Video transcript (starting at {start_time}):\n"
        f'"""\n{transcript}\n"""\n'
    )
    if visual_context:
        user_message += f"\nVisual context on screen: {visual_context}\n"

    return await _call_groq(
        system_prompt=EXPLAIN_SYSTEM_PROMPT,
        user_message=user_message,
        api_key=api_key,
    )


async def llm_summarize(
    query: str,
    timeline_transcripts: list[dict],
) -> Optional[str]:
    """
    Calls Groq API to generate a full-video summary from sampled timeline transcripts.
    Each entry in timeline_transcripts is {"time": "MM:SS", "text": "..."}.
    Returns None on failure.
    """
    api_key = settings.GROQ_API_KEY
    if not api_key:
        logger.debug("No GROQ_API_KEY configured — skipping LLM summary")
        return None

    transcript_parts = []
    for entry in timeline_transcripts:
        transcript_parts.append(f"[{entry['time']}] {entry['text']}")
    combined = "\n\n".join(transcript_parts)

    user_message = (
        f"Student asked: {query}\n\n"
        f"Here are transcript excerpts from different points in the video:\n"
        f'"""\n{combined}\n"""\n\n'
        f"Please provide a comprehensive overview of what this video teaches."
    )

    return await _call_groq(
        system_prompt=SUMMARY_SYSTEM_PROMPT,
        user_message=user_message,
        api_key=api_key,
    )


async def _call_groq(
    system_prompt: str,
    user_message: str,
    api_key: str,
    model: str = "",
    timeout: float = 15.0,
) -> Optional[str]:
    """Low-level Groq API call using httpx (OpenAI-compatible endpoint)."""
    model = model or settings.GROQ_MODEL
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        "temperature": 0.3,
        "max_tokens": 512,
    }

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(GROQ_API_URL, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"].strip()
            logger.info(f"Groq LLM generated {len(content)} chars for query")
            return content
    except httpx.TimeoutException:
        logger.warning("Groq API call timed out — falling back to template")
        return None
    except Exception as e:
        logger.warning(f"Groq API call failed ({e}) — falling back to template")
        return None
