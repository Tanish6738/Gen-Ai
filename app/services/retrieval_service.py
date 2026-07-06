# app/services/retrieval_service.py
import structlog
from app.repositories.vector_repository import VectorRepository
from app.embeddings.base import EmbeddingProvider
from app.config.settings import get_settings
from app.services.reranker_service import RerankerService

logger = structlog.get_logger()

class RetrievalService:
    def __init__(self, embedding_provider: EmbeddingProvider, vector_repo: VectorRepository):
        self.embedding_provider = embedding_provider
        self.vector_repo = vector_repo
        self.settings = get_settings()
        
        # ONLY load the reranker if we are running locally. 
        # Cloud (Free Tier) doesn't have enough RAM for it.
        if self.settings.embedding_provider == "local":
            self.reranker = RerankerService()
        else:
            self.reranker = None
            logger.info("Skipping CrossEncoder reranker (Cloud/Lean Mode)")
    
    async def retrieve(self, query: str, top_k: int = 5, user_id: str | None = None) -> list[dict]:
        log = logger.bind(query_preview=query[:50])
        query_vector = await self.embedding_provider.embed(query)
        
        fetch_k = top_k * 4 if self.reranker else top_k
        chunks = await self.vector_repo.search(
            query_vector=query_vector,
            top_k=fetch_k,
            score_threshold=0.3,
            user_id=user_id,
        )
        
        log.info("Initial retrieval from Qdrant", count=len(chunks))
        
        results = []
        for chunk in chunks:
            results.append({
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "filename": chunk.filename,
                "page_number": chunk.page_number,
                "content": chunk.content,
                "score": chunk.score,
            })
            
        if self.reranker:
            results = self.reranker.rerank(query, results, top_k=top_k)
            log.info("Reranking complete", final_count=len(results))
        
        return results[:top_k]