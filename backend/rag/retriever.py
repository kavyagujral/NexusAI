"""
Nexus Spatiotemporal RAG Engine - Spatiotemporal Retriever
==========================================================
Retrieves timestamped multimodal moments matching user queries from ChromaDB and constructs
structured, explainable RAG responses with temporal markers, visual context, and transcripts.
"""

from typing import List, Dict, Any, Optional, Tuple
import asyncio
import math
import numpy as np
from pydantic import BaseModel, Field
from backend.config import settings
from backend.rag.embeddings import QueryEmbedder, get_embedding_model, get_cross_encoder
from backend.rag.vector_store import vector_store, ChromaVectorStore
from backend.rag.synthesizer import (
    format_timestamp,
    group_windows_into_topics,
    synthesize_comprehensive_explanation,
    synthesize_comprehensive_explanation_async,
    synthesize_video_summary,
    synthesize_video_summary_async,
    TopicSegment
)
from backend.utils.logger import logger


class RetrievalResult(BaseModel):
    """Structured topic-level response returned by the Spatiotemporal RAG engine."""
    video_id: str
    answer: str
    timestamp_start: float
    timestamp_end: float
    topic_start_time: str = Field(default="00:00", description="e.g. '00:00'")
    formatted_timestamp: str = Field(..., description="e.g. 'Starts at 00:00'")
    transcript: str
    visual_context: List[str]
    relevant_frame: str
    similarity_score: float


class SpatiotemporalRetriever:
    """
    Coordinates semantic vector retrieval in ChromaDB, merges contiguous 2-second windows
    into cohesive topic segments with clear start times, and synthesizes structured explanations.
    """

    def __init__(self, embedder: Optional[QueryEmbedder] = None, store: Optional[ChromaVectorStore] = None):
        self.embedder = embedder or QueryEmbedder()
        self.vector_store = store or vector_store
        # Cache of (collection_count, passages_list, normalized_passage_embeddings) per video_id
        self._passage_cache: Dict[str, Tuple[int, List[Dict[str, Any]], np.ndarray]] = {}
        logger.info("Initialized SpatiotemporalRetriever with ChromaDB backend, CrossEncoder & Topic Synthesizer")

    async def query(
        self,
        query_text: str,
        video_id: Optional[str] = None,
        top_k: int = 3,
        min_similarity: Optional[float] = None
    ):
        """
        Executes spatiotemporal search for a given natural language query.
        Filters unlinked questions, merges 2.0s discretization windows into cohesive topics,
        and synthesizes a comprehensive explanation with topic starting time.
        
        Returns:
            Tuple: (results, synthesized_explanation, topic_start_time, topic_start_seconds)
        """
        logger.info(f"Executing query: '{query_text}' on video_id={video_id} (min_similarity={min_similarity})")
        query_vector = self.embedder.embed_query(query_text)
        
        threshold = min_similarity if min_similarity is not None else settings.MIN_RETRIEVAL_SIMILARITY
        
        is_summary = self._is_summary_query(query_text)
        if is_summary and video_id:
            raw_matches = await asyncio.to_thread(
                self._sample_timeline_passages,
                video_id=video_id,
                num_samples=max(top_k, 5),
            )
        else:
            # Query ChromaDB for candidate windows (expanding k to capture contiguous topic context)
            candidate_k = max(top_k * 4, 12)
            raw_matches = await asyncio.to_thread(
                self._retrieve_and_rerank,
                query_text=query_text,
                query_vector=query_vector,
                video_id=video_id,
                candidate_k=candidate_k,
                threshold=threshold
            )

        if not raw_matches:
            logger.info(f"No video segments met the relevance threshold ({threshold:.2f}) for query: '{query_text}'")
            return [], None, None, None

        # Group granular 2-second windows into cohesive topic segments
        topic_segments = group_windows_into_topics(raw_matches, proximity_seconds=8.0)
        
        if not topic_segments:
            return [], None, None, None

        # Synthesize direct, comprehensive explanation for the question
        if is_summary:
            topic_segments.sort(key=lambda s: s.topic_start_seconds)
            explanation = await synthesize_video_summary_async(query_text, topic_segments)
        else:
            explanation = await synthesize_comprehensive_explanation_async(query_text, topic_segments)
        
        # Primary topic start marker
        first_topic = topic_segments[0]
        topic_start_time = first_topic.topic_start_time
        topic_start_seconds = first_topic.topic_start_seconds

        # Map merged topic segments to RetrievalResult objects (capped at top_k)
        results: List[RetrievalResult] = []
        for seg in topic_segments[:top_k]:
            results.append(
                RetrievalResult(
                    video_id=seg.video_id,
                    answer=seg.explanation,
                    timestamp_start=seg.topic_start_seconds,
                    timestamp_end=seg.topic_end_seconds,
                    topic_start_time=seg.topic_start_time,
                    formatted_timestamp=seg.display_timestamp,
                    transcript=seg.transcript,
                    visual_context=seg.visual_context,
                    relevant_frame=seg.relevant_frame,
                    similarity_score=seg.similarity_score
                )
            )

        return results, explanation, topic_start_time, topic_start_seconds

    @staticmethod
    def _is_summary_query(query_text: str) -> bool:
        """Detects whole-video overview/summary questions."""
        q = query_text.lower().strip().rstrip("?!.")
        summary_phrases = (
            "whole video", "entire video", "full video", "summarize", "summary",
            "overview", "what is explained in", "what is this video about",
            "explain the video", "explain this video", "explain me the",
            "topics covered", "key takeaways", "all about",
            "what does this video", "what does the video", "what is in this video",
            "what is covered", "what are the topics", "what all is",
            "what is explained", "what is taught", "what is discussed",
        )
        return any(phrase in q for phrase in summary_phrases)

    def _sample_timeline_passages(self, video_id: str, num_samples: int = 5) -> List[Dict[str, Any]]:
        """Samples evenly spaced passages across the entire video timeline."""
        model = get_embedding_model()
        collection = getattr(self.vector_store, "collection", None)
        if model == "FALLBACK" or model is None or collection is None or collection.count() == 0:
            return []

        passages, _ = self._get_or_build_passages(video_id, collection, model)
        if not passages:
            return []

        n = len(passages)
        k = min(num_samples, n)
        indices = [int(round(i * (n - 1) / max(1, k - 1))) for i in range(k)] if k > 1 else [0]
        sampled: List[Dict[str, Any]] = []
        for rank, idx in enumerate(indices):
            p = dict(passages[idx])
            p["similarity_score"] = round(0.95 - 0.02 * rank, 4)
            sampled.append(p)
        return sampled

    def _get_or_build_passages(
        self, video_id: str, collection: Any, model: Any
    ) -> Tuple[List[Dict[str, Any]], np.ndarray]:
        """
        Builds and caches 12-second (6-chunk) overlapping passage windows and their
        normalized SentenceTransformer embeddings for fast repeated querying.
        """
        total_count = collection.count()
        cached = self._passage_cache.get(video_id)
        if cached is not None and cached[0] == total_count:
            return cached[1], cached[2]

        res = collection.get(where={"video_id": str(video_id)}, include=["metadatas"])
        ids_list = res.get("ids") or []
        metas_list = res.get("metadatas") or []
        if not ids_list:
            return [], np.zeros((0, 384), dtype=np.float32)

        chunks = []
        for cid, meta in zip(ids_list, metas_list):
            raw_labels = meta.get("visual_label", "general")
            visual_labels = [lbl.strip() for lbl in raw_labels.split(",") if lbl.strip()]
            chunks.append({
                "id": cid,
                "video_id": meta.get("video_id", "unknown"),
                "timestamp_start": float(meta.get("timestamp_start", 0.0)),
                "timestamp_end": float(meta.get("timestamp_end", 0.0)),
                "transcript": meta.get("transcript", ""),
                "visual_labels": visual_labels,
                "frame_reference": meta.get("frame_path", ""),
            })
        chunks.sort(key=lambda c: c["timestamp_start"])

        # Group into overlapping 6-chunk (~12s) passages with stride 2 (~4s) for coherent context
        passages: List[Dict[str, Any]] = []
        stride = 2 if len(chunks) > 12 else 1
        win_size = min(6, len(chunks))
        for i in range(0, len(chunks), stride):
            win = chunks[i : i + win_size]
            if not win:
                continue
            combined_text = " ".join(c["transcript"].strip() for c in win if c["transcript"].strip())
            if not combined_text:
                continue
            vis_labels: List[str] = []
            for c in win:
                for lbl in c["visual_labels"]:
                    if lbl not in vis_labels:
                        vis_labels.append(lbl)
            mid_chunk = win[len(win) // 2]
            passages.append({
                "id": f"{win[0]['id']}_win",
                "video_id": win[0]["video_id"],
                "timestamp_start": win[0]["timestamp_start"],
                "timestamp_end": win[-1]["timestamp_end"],
                "transcript": combined_text,
                "visual_labels": vis_labels,
                "frame_reference": mid_chunk["frame_reference"],
                "similarity_score": 0.0,
            })

        if not passages:
            return [], np.zeros((0, 384), dtype=np.float32)

        p_embs = model.encode(
            [p["transcript"] for p in passages],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        self._passage_cache[video_id] = (total_count, passages, p_embs)
        return passages, p_embs

    def _retrieve_and_rerank(
        self,
        query_text: str,
        query_vector: List[float],
        video_id: Optional[str],
        candidate_k: int,
        threshold: float,
    ) -> List[Dict[str, Any]]:
        """
        Two-stage retrieval:
        1. Fast cached bi-encoder search over 12s passage windows.
        2. Cross-Encoder verification (ms-marco-MiniLM-L-6-v2) on top candidates to
           reject questions that merely share a common topic word without being explained.
        """
        model = get_embedding_model()
        collection = getattr(self.vector_store, "collection", None)

        if model == "FALLBACK" or model is None or collection is None:
            return self.vector_store.search_similar(
                query_embedding=query_vector,
                video_id=video_id,
                top_k=candidate_k,
                min_similarity=threshold,
            )

        if collection.count() == 0:
            return []

        if video_id:
            passages, p_embs = self._get_or_build_passages(video_id, collection, model)
        else:
            passages = self.vector_store.search_similar(
                query_embedding=query_vector,
                video_id=None,
                top_k=max(candidate_k * 5, 60),
                min_similarity=0.0,
            )
            if not passages:
                return []
            p_embs = model.encode(
                [p["transcript"] for p in passages],
                convert_to_numpy=True,
                normalize_embeddings=True,
            )

        if not passages:
            return []

        q_emb = model.encode(query_text, convert_to_numpy=True, normalize_embeddings=True)
        bi_scores = p_embs @ q_emb

        top_n = min(10, len(passages))
        top_idxs = np.argsort(-bi_scores)[:top_n]
        candidates = [dict(passages[i]) for i in top_idxs]
        cand_bi = [float(bi_scores[i]) for i in top_idxs]

        ce = get_cross_encoder()
        if ce != "FALLBACK" and ce is not None:
            pairs = [(query_text, c["transcript"]) for c in candidates]
            ce_logits = ce.predict(pairs)
            scored: List[Dict[str, Any]] = []
            for c, bi_s, logit in zip(candidates, cand_bi, ce_logits):
                # Cross-encoder logit > 0.0 (sigmoid > 0.50) indicates genuine question-passage grounding
                if float(logit) <= 0.0 or bi_s < threshold:
                    continue
                ce_prob = 1.0 / (1.0 + math.exp(-float(logit)))
                combined = 0.65 * ce_prob + 0.35 * bi_s
                c["similarity_score"] = round(min(1.0, max(0.0, combined)), 4)
                scored.append(c)
        else:
            scored = []
            for c, bi_s in zip(candidates, cand_bi):
                if bi_s >= threshold:
                    c["similarity_score"] = round(min(1.0, max(0.0, bi_s)), 4)
                    scored.append(c)

        scored.sort(key=lambda m: m["similarity_score"], reverse=True)
        return scored[:candidate_k]

