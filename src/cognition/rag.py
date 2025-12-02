"""
RAG (检索增强生成) 模块
Uses vector database for context retrieval
"""
import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from loguru import logger


@dataclass
class Document:
    """文档数据结构"""
    id: str
    content: str
    metadata: dict = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


@dataclass
class SearchResult:
    """搜索结果"""
    document: Document
    score: float


class RAGEngine:
    """
    RAG 检索引擎
    
    使用向量数据库进行文档检索和上下文增强
    """
    
    def __init__(
        self,
        vector_db_path: str = "./data/vector_db",
        embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        top_k: int = 3,
        score_threshold: float = 0.7
    ):
        """
        初始化 RAG 引擎
        
        Args:
            vector_db_path: 向量数据库存储路径
            embedding_model: 嵌入模型名称
            top_k: 返回最相关的 K 个文档
            score_threshold: 相关性分数阈值
        """
        self.vector_db_path = Path(vector_db_path)
        self.embedding_model_name = embedding_model
        self.top_k = top_k
        self.score_threshold = score_threshold
        
        self._embedder = None
        self._vector_store = None
        self._collection = None
        self._documents: dict[str, Document] = {}
    
    def initialize(self) -> None:
        """初始化 RAG 引擎"""
        self._init_embedder()
        self._init_vector_store()
    
    def _init_embedder(self) -> None:
        """初始化嵌入模型"""
        try:
            from sentence_transformers import SentenceTransformer
            
            logger.info(f"Loading embedding model: {self.embedding_model_name}")
            self._embedder = SentenceTransformer(self.embedding_model_name)
            logger.info("Embedding model loaded successfully")
        except ImportError:
            logger.warning("sentence-transformers not available, using mock embedder")
            self._embedder = None
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            self._embedder = None
    
    def _init_vector_store(self) -> None:
        """初始化向量存储"""
        try:
            import chromadb
            
            # 确保目录存在
            self.vector_db_path.mkdir(parents=True, exist_ok=True)
            
            # 创建持久化客户端
            self._vector_store = chromadb.PersistentClient(
                path=str(self.vector_db_path)
            )
            
            # 获取或创建集合
            self._collection = self._vector_store.get_or_create_collection(
                name="knowledge_base",
                metadata={"hnsw:space": "cosine"}
            )
            
            logger.info(f"Vector store initialized at {self.vector_db_path}")
        except ImportError:
            logger.warning("chromadb not available, using in-memory store")
            self._vector_store = None
            self._collection = None
        except Exception as e:
            logger.error(f"Failed to initialize vector store: {e}")
            self._vector_store = None
            self._collection = None
    
    def add_document(self, document: Document) -> None:
        """
        添加文档到知识库
        
        Args:
            document: 要添加的文档
        """
        self._documents[document.id] = document
        
        if self._collection is not None and self._embedder is not None:
            try:
                # 生成嵌入
                embedding = self._embedder.encode(document.content).tolist()
                
                # 添加到向量存储
                self._collection.add(
                    ids=[document.id],
                    embeddings=[embedding],
                    documents=[document.content],
                    metadatas=[document.metadata]
                )
                
                logger.debug(f"Document added: {document.id}")
            except Exception as e:
                logger.error(f"Failed to add document: {e}")
    
    def add_documents(self, documents: list[Document]) -> None:
        """批量添加文档"""
        for doc in documents:
            self.add_document(doc)
    
    def search(self, query: str, top_k: Optional[int] = None) -> list[SearchResult]:
        """
        搜索相关文档
        
        Args:
            query: 查询文本
            top_k: 返回文档数量
            
        Returns:
            搜索结果列表
        """
        k = top_k or self.top_k
        
        if self._collection is None or self._embedder is None:
            # 使用简单的关键词匹配作为后备
            return self._keyword_search(query, k)
        
        try:
            # 生成查询嵌入
            query_embedding = self._embedder.encode(query).tolist()
            
            # 向量搜索
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=k
            )
            
            search_results = []
            for i, doc_id in enumerate(results['ids'][0]):
                score = 1 - results['distances'][0][i]  # 转换距离为相似度
                
                if score >= self.score_threshold:
                    document = Document(
                        id=doc_id,
                        content=results['documents'][0][i],
                        metadata=results['metadatas'][0][i] if results['metadatas'] else {}
                    )
                    search_results.append(SearchResult(document=document, score=score))
            
            return search_results
            
        except Exception as e:
            logger.error(f"Vector search error: {e}")
            return self._keyword_search(query, k)
    
    async def search_async(self, query: str, top_k: Optional[int] = None) -> list[SearchResult]:
        """异步搜索"""
        return await asyncio.to_thread(self.search, query, top_k)
    
    def _keyword_search(self, query: str, top_k: int) -> list[SearchResult]:
        """简单的关键词搜索（后备方案）"""
        results = []
        
        for doc in self._documents.values():
            content = doc.content
            
            # 计算字符匹配分数（支持中文）
            # 检查查询中的每个字符是否在文档中
            matches = sum(1 for char in query if char in content and char.strip())
            score = matches / len(query) if query else 0
            
            if score > 0:
                results.append(SearchResult(document=doc, score=score))
        
        # 按分数排序
        results.sort(key=lambda x: x.score, reverse=True)
        
        return results[:top_k]
    
    def get_context(self, query: str) -> str:
        """
        获取 RAG 上下文
        
        Args:
            query: 用户查询
            
        Returns:
            格式化的上下文字符串
        """
        results = self.search(query)
        
        if not results:
            return ""
        
        context_parts = []
        for i, result in enumerate(results, 1):
            context_parts.append(f"[参考{i}] {result.document.content}")
        
        return "\n\n".join(context_parts)
    
    async def get_context_async(self, query: str) -> str:
        """异步获取上下文"""
        return await asyncio.to_thread(self.get_context, query)
    
    def load_knowledge_base(self, file_path: str) -> None:
        """
        从文件加载知识库
        
        支持的格式：
        - .txt: 纯文本，每行一个文档
        - .json: JSON 数组，每个元素包含 id, content, metadata
        """
        path = Path(file_path)
        
        if not path.exists():
            logger.warning(f"Knowledge base file not found: {file_path}")
            return
        
        if path.suffix == ".txt":
            self._load_txt_knowledge(path)
        elif path.suffix == ".json":
            self._load_json_knowledge(path)
        else:
            logger.warning(f"Unsupported knowledge base format: {path.suffix}")
    
    def _load_txt_knowledge(self, path: Path) -> None:
        """加载 TXT 格式知识库"""
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        
        documents = []
        for i, line in enumerate(lines):
            line = line.strip()
            if line:
                documents.append(Document(
                    id=f"txt_{i}",
                    content=line
                ))
        
        self.add_documents(documents)
        logger.info(f"Loaded {len(documents)} documents from {path}")
    
    def _load_json_knowledge(self, path: Path) -> None:
        """加载 JSON 格式知识库"""
        import json
        
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        documents = []
        for item in data:
            documents.append(Document(
                id=item.get("id", f"json_{len(documents)}"),
                content=item["content"],
                metadata=item.get("metadata", {})
            ))
        
        self.add_documents(documents)
        logger.info(f"Loaded {len(documents)} documents from {path}")
    
    def clear(self) -> None:
        """清空知识库"""
        self._documents.clear()
        
        if self._collection is not None:
            try:
                # 删除并重新创建集合
                self._vector_store.delete_collection("knowledge_base")
                self._collection = self._vector_store.get_or_create_collection(
                    name="knowledge_base",
                    metadata={"hnsw:space": "cosine"}
                )
            except Exception as e:
                logger.error(f"Failed to clear vector store: {e}")
