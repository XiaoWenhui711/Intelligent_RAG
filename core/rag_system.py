from uuid import uuid4
from typing import Iterable

from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.documents import Document
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor



class RAGSystem:
    def __init__(self, config, db_manager, vector_store):
        self.config = config
        self.db_manager = db_manager
        self.vector_store = vector_store

        # 初始化LLM
        self.llm = ChatOpenAI(
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_BASE_URL,
            model=config.OPENAI_MODEL,
            temperature=0.7,
            streaming=True,
        )

        # 初始化文档压缩器
        self.compressor = LLMChainExtractor.from_llm(self.llm)

        # RAG提示模板
        self.rag_prompt = PromptTemplate(
            template="""你是一个智能助手。请基于以下上下文信息回答用户的问题。如果上下文中没有相关信息，请诚实地说明。

上下文信息:
{context}

历史对话:
{chat_history}

用户问题: {question}

请提供准确、有帮助的回答:""",
            input_variables=["context", "chat_history", "question"],
        )

    def generate_session_id(self) -> str:
        return uuid4().hex

    def _format_history(self, chat_history: Iterable[dict]) -> str:
        lines = []
        for message in chat_history:
            role = message.get("role", "user")
            content = message.get("content", "")
            lines.append(f"{role}: {content}")
        return "\n".join(lines)

    def _build_context(
        self, question: str, selected_doc_ids: Iterable[int] | None
    ) -> str:
        if not hasattr(self.vector_store, "child_vectorstore"):
            return ""
        try:
            if selected_doc_ids:
                doc_ids = [str(doc_id) for doc_id in selected_doc_ids]
                docs = self.vector_store.child_vectorstore.similarity_search(
                    question,
                    k=self.config.TOP_K,
                    filter={"document_id": {"$in": doc_ids}},
                )
            else:
                docs = self.vector_store.child_vectorstore.similarity_search(
                    question, k=self.config.TOP_K
                )
        except Exception:
            return ""
        return "\n\n".join(doc.page_content for doc in docs)

    def normal_chat(self, question, session_id):
        """普通模式聊天"""
        try:
            chat_history = self.db_manager.get_chat_history(session_id)
            
            # 构建消息列表
            messages = []
            
            # 添加系统提示
            messages.append(SystemMessage(content="你是一个友好的AI助手，请用中文回答用户的问题。"))
            
            # 添加历史对话（最近5轮）
            for chat in chat_history[-5:]:
                messages.append(HumanMessage(content=chat.user_message))
                messages.append(AIMessage(content=chat.assistant_message))
            
            # 添加当前问题
            messages.append(HumanMessage(content=question))
            
            # 调用LLM
            response = self.llm.invoke(messages)
            answer = response.content
            
            # 保存会话记录
            self.db_manager.save_chat_history(session_id, question, answer)
            
            return answer
        except Exception as e:
            print(f"普通模式聊天失败: {e}")
            import traceback
            traceback.print_exc()
            return f"抱歉，我无法回答您的问题。错误信息：{str(e)}"

    def normal_chat_stream(self, question, session_id):
        """普通模式聊天（流式输出）"""
        try:
            chat_history = self.db_manager.get_chat_history(session_id)
            
            # 构建消息列表
            messages = []
            messages.append(SystemMessage(content="你是一个友好的AI助手，请用中文回答用户的问题。"))
            
            for chat in chat_history[-5:]:
                messages.append(HumanMessage(content=chat.user_message))
                messages.append(AIMessage(content=chat.assistant_message))
            
            messages.append(HumanMessage(content=question))
            
            # 流式调用LLM
            full_answer = ""
            for chunk in self.llm.stream(messages):
                if hasattr(chunk, 'content') and chunk.content:
                    full_answer += chunk.content
                    yield full_answer
            
            # 保存会话记录
            if full_answer:
                self.db_manager.save_chat_history(session_id, question, full_answer)
        except Exception as e:
            print(f"普通流式聊天失败: {e}")
            import traceback
            traceback.print_exc()
            yield f"抱歉，我无法回答您的问题。错误信息：{str(e)}"

    def create_retriever(self, use_compression=True, selected_doc_ids=None):
        """创建检索器"""
        # 构建搜索参数
        search_kwargs = {
            "k": self.config.TOP_K * 2,
        }
        
        # 如果指定了文档ID，添加过滤条件
        if selected_doc_ids:
            doc_ids = [str(doc_id) for doc_id in selected_doc_ids]
            search_kwargs["filter"] = {"document_id": {"$in": doc_ids}}
        
        # 创建子文档检索器（用于初始检索）
        child_retriever = self.vector_store.child_vectorstore.as_retriever(
            search_kwargs=search_kwargs
        )
        
        if use_compression:
            # 使用上下文压缩检索器
            compression_retriever = ContextualCompressionRetriever(
                base_compressor=self.compressor,
                base_retriever=child_retriever
            )
            return compression_retriever
        else:
            return child_retriever

    def get_parent_documents(self, child_docs):
        """根据子文档获取对应的父文档"""
        parent_ids = set()
        for doc in child_docs:
            if 'parent_id' in doc.metadata:
                parent_ids.add(doc.metadata['parent_id'])
        
        return self.get_parent_documents_by_metadata(list(parent_ids))

    def get_parent_documents_by_metadata(self, parent_ids):
        """根据parent_id列表获取父文档"""
        if not parent_ids:
            return []
        
        parent_docs = []
        for parent_id in parent_ids:
            try:
                results = self.vector_store.parent_vectorstore.get(
                    where={"parent_id": parent_id},
                    include=["documents", "metadatas"]
                )
                docs = results.get("documents") if results else None
                metas = results.get("metadatas") if results else None
                if docs:
                    for index, text in enumerate(docs):
                        metadata = metas[index] if metas and index < len(metas) else {}
                        parent_docs.append(Document(page_content=text, metadata=metadata))
            except Exception as e:
                print(f"获取父文档时出错 (parent_id: {parent_id}): {e}")
                continue
        
        return parent_docs

    def chat_with_documents(self, question, selected_doc_ids, session_id):
        """基于文档的RAG对话"""
        try:
            # 直接使用向量检索，避免压缩器导致空结果
            search_filter = None
            if selected_doc_ids:
                doc_ids = [str(doc_id) for doc_id in selected_doc_ids]
                search_filter = {"document_id": {"$in": doc_ids}}

            retrieved_docs = self.vector_store.child_vectorstore.similarity_search(
                question,
                k=self.config.TOP_K,
                filter=search_filter
            )
            
            if not retrieved_docs:
                return "抱歉，在所选文档中未找到相关信息。请尝试调整问题或选择其他文档。", []
            
            # 获取父文档以提供更完整的上下文
            parent_docs = self.get_parent_documents(retrieved_docs)
            context_docs = parent_docs or retrieved_docs
            
            # 构建上下文
            context = "\n\n".join([doc.page_content for doc in context_docs])
            print("最终检索的上下文: ", context[:500])
            
            # 获取历史对话
            chat_history = self.db_manager.get_chat_history(session_id)
            history_text = "\n".join([
                f"用户: {chat.user_message}\n助手: {chat.assistant_message}"
                for chat in chat_history[-3:]
            ])
            
            # 构建完整提示
            full_prompt = self.rag_prompt.format(
                context=context,
                chat_history=history_text,
                question=question
            )
            
            # 生成回答
            response = self.llm.invoke(full_prompt)
            answer = response.content
            
            # 保存对话历史
            self.db_manager.save_chat_history(
                session_id=session_id,
                user_message=question,
                assistant_message=answer,
                document_ids=",".join(map(str, selected_doc_ids)) if selected_doc_ids else None
            )
            
            return answer, retrieved_docs
        except Exception as e:
            print(f"RAG模式聊天失败: {e}")
            import traceback
            traceback.print_exc()
            return f"抱歉，我无法回答您的问题。错误信息：{str(e)}", []

    def chat_with_documents_stream(self, question, selected_doc_ids, session_id):
        """基于文档的RAG对话（流式输出）"""
        try:
            # 直接使用向量检索，避免压缩器导致空结果
            search_filter = None
            if selected_doc_ids:
                doc_ids = [str(doc_id) for doc_id in selected_doc_ids]
                search_filter = {"document_id": {"$in": doc_ids}}

            retrieved_docs = self.vector_store.child_vectorstore.similarity_search(
                question,
                k=self.config.TOP_K,
                filter=search_filter
            )
            
            if not retrieved_docs:
                yield "抱歉，在所选文档中未找到相关信息。请尝试调整问题或选择其他文档。", []
                return
            
            # 获取父文档
            parent_docs = self.get_parent_documents(retrieved_docs)
            context_docs = parent_docs or retrieved_docs
            context = "\n\n".join([doc.page_content for doc in context_docs])
            
            # 获取历史对话
            chat_history = self.db_manager.get_chat_history(session_id)
            history_text = "\n".join([
                f"用户: {chat.user_message}\n助手: {chat.assistant_message}"
                for chat in chat_history[-3:]
            ])
            
            # 构建提示
            full_prompt = self.rag_prompt.format(
                context=context,
                chat_history=history_text,
                question=question
            )
            
            # 流式生成回答
            full_answer = ""
            for chunk in self.llm.stream(full_prompt):
                if hasattr(chunk, 'content') and chunk.content:
                    full_answer += chunk.content
                    yield full_answer, None
            
            # 保存对话历史
            if full_answer:
                self.db_manager.save_chat_history(
                    session_id=session_id,
                    user_message=question,
                    assistant_message=full_answer,
                    document_ids=",".join(map(str, selected_doc_ids)) if selected_doc_ids else None
                )
            
            yield full_answer, retrieved_docs
        except Exception as e:
            print(f"RAG流式聊天失败: {e}")
            import traceback
            traceback.print_exc()
            yield f"抱歉，我无法回答您的问题。错误信息：{str(e)}", []
