import chromadb
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI

class VectorStore:
    def __init__(self, config):
        self.config = config
        
        # 初始化模型
        embed_path = config.EMBEDDING_MODEL_PATH
        self.embeddings = HuggingFaceEmbeddings(model_name=embed_path)

        # 初始化Chroma客户端
        self.chroma_client = chromadb.PersistentClient(
            path=config.CHROMA_PERSIST_DIRECTORY
        )
        
        # 父文档和子文档使用不同的集合
        self.parent_vectorstore = Chroma(
            client=self.chroma_client,
            collection_name="parent_documents",
            embedding_function=self.embeddings
        )
        
        self.child_vectorstore = Chroma(
            client=self.chroma_client,
            collection_name="child_documents",
            embedding_function=self.embeddings
        )
        
        # 初始化上下文压缩器
        self.llm = ChatOpenAI(
            api_key=self.config.OPENAI_API_KEY,
            base_url=self.config.OPENAI_BASE_URL,
            model=self.config.OPENAI_MODEL
        )

    def add_documents(self, parent_docs, child_docs, document_id):
        # 为所有文档添加document_id 元数据
        for doc in parent_docs + child_docs:
            doc.metadata["document_id"] = str(document_id)
        
        # 存储父文档和子文档，设置batch_size防止超过API限制
        parent_ids = self.parent_vectorstore.add_documents(parent_docs, batch_size=10)
        child_ids = self.child_vectorstore.add_documents(child_docs, batch_size=10)
        return parent_ids, child_ids

    def delete_documents(self, document_id):
        """删除指定文档的所有向量"""
        try:
            # 删除父文档
            parent_results = self.parent_vectorstore.get(where={"document_id": str(document_id)})
            if parent_results and 'ids' in parent_results and parent_results['ids']:
                self.parent_vectorstore.delete(ids=parent_results['ids'])
            
            # 删除子文档
            child_results = self.child_vectorstore.get(where={"document_id": str(document_id)})
            if child_results and 'ids' in child_results and child_results['ids']:
                self.child_vectorstore.delete(ids=child_results['ids'])
            
            return True
        except Exception as e:
            print(f"删除向量失败: {e}")
            return False