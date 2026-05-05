from sqlalchemy import create_engine, Column, Integer, String, Boolean, DateTime, Text, ForeignKey, Index
from sqlalchemy.dialects.mysql import MEDIUMTEXT
from sqlalchemy.orm import sessionmaker, relationship, declarative_base
from datetime import datetime

Base = declarative_base()

class Document(Base):
    __tablename__ = 'documents'

    id = Column(Integer, primary_key=True, autoincrement=True)
    filename = Column(String(255), nullable=False)
    file_path = Column(String(500), nullable=False)
    content = Column(MEDIUMTEXT, nullable=False)
    chunk_count = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.now)
    is_active = Column(Boolean, default=True)

    # 关联关系
    parent_chunks = relationship("ParentChunk", back_populates="document", cascade="all, delete-orphan")
    child_chunks = relationship("ChildChunk", back_populates="document", cascade="all, delete-orphan")

class ParentChunk(Base):
    __tablename__ = 'parent_chunks'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(Integer, ForeignKey('documents.id'), nullable=False)
    parent_id = Column(String(100), nullable=False, unique=True)
    content = Column(Text, nullable=False)
    json_metadata = Column(Text)
    vector_id = Column(String(100))
    created_at = Column(DateTime, default=datetime.now)

    document = relationship("Document", back_populates="parent_chunks")
    child_chunks = relationship("ChildChunk", back_populates="parent_chunk", cascade="all, delete-orphan")

    # 索引
    __table_args__ = (
        Index('idx_parent_document_id', 'document_id'),
        Index('idx_parent_id', 'parent_id'),
    )

class ChildChunk(Base):
    __tablename__ = 'child_chunks'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(Integer, ForeignKey('documents.id'), nullable=False)
    parent_chunk_id = Column(Integer, ForeignKey('parent_chunks.id'), nullable=False)
    child_id = Column(String(100), nullable=False)
    content = Column(Text, nullable=False)
    json_metadata = Column(Text)
    vector_id = Column(String(100))
    created_at = Column(DateTime, default=datetime.now)

    document = relationship("Document", back_populates="child_chunks")
    parent_chunk = relationship("ParentChunk", back_populates="child_chunks")

    # 索引
    __table_args__ = (
        Index('idx_child_document_id', 'document_id'),
        Index('idx_child_parent_id', 'parent_chunk_id'),
        Index('idx_child_id', 'child_id'),
    )

class ChatSession(Base):
    """会话表"""
    __tablename__ = 'chat_sessions'

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(100), nullable=False, unique=True)
    title = Column(String(255), default="新对话")
    created_at = Column(DateTime, default=datetime.now)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now)

class ChatHistory(Base):
    __tablename__ = 'chat_history'

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(100), nullable=False)
    user_message = Column(Text)
    assistant_message = Column(Text)
    document_ids = Column(String(500))
    used_chunks = Column(Text)
    created_at = Column(DateTime, default=datetime.now)

class DatabaseManager:
    def __init__(self, config):
        self.config = config
        self.engine = None
        self.SessionLocal = None
        self.init_database()

    def init_database(self):
        # 创建数据库连接
        connection_string = f"mysql+pymysql://{self.config.MYSQL_USER}:{self.config.MYSQL_PASSWORD}@{self.config.MYSQL_HOST}:{self.config.MYSQL_PORT}/{self.config.MYSQL_DATABASE}"
        
        try:
            self.engine = create_engine(connection_string, echo=False)
            # 创建所有的表
            Base.metadata.create_all(self.engine)
            self.SessionLocal = sessionmaker(bind=self.engine)
            print("数据库连接成功")
        except Exception as e:
            print(f"数据库连接失败: {e}")
            raise

    def get_session(self):
        return self.SessionLocal()

    def get_all_documents(self):
        session = self.get_session()
        try:
            return session.query(Document).filter(Document.is_active == True).order_by(Document.created_at.desc()).all()
        finally:
            session.close()

    def get_document_by_id(self, document_id):
        """根据ID获取文档"""
        session = self.get_session()
        try:
            return session.query(Document).filter(Document.id == document_id).first()
        finally:
            session.close()

    def get_document_chunks(self, document_id, limit=10):
        """获取文档的知识片段用于预览"""
        session = self.get_session()
        try:
            chunks = session.query(ChildChunk).filter(
                ChildChunk.document_id == document_id
            ).order_by(ChildChunk.id).limit(limit).all()
            return chunks
        finally:
            session.close()

    def create_document(self, filename, file_path, content, chunk_count):
        """创建文档记录并返回ID"""
        session = self.get_session()
        try:
            document = Document(
                filename=filename,
                file_path=file_path,
                content=content,
                chunk_count=chunk_count
            )
            session.add(document)
            session.commit()
            return document.id
        except Exception as e:
            session.rollback()
            print(f"创建文档失败: {e}")
            raise e
        finally:
            session.close()

    def delete_document(self, document_id):
        """软删除文档"""
        session = self.get_session()
        try:
            document = session.query(Document).filter(Document.id == document_id).first()
            if document:
                document.is_active = False
                session.commit()
                return True
            return False
        except Exception as e:
            session.rollback()
            print(f"删除文档失败: {e}")
            raise e
        finally:
            session.close()

    def batch_delete_documents(self, document_ids):
        """批量删除文档"""
        session = self.get_session()
        try:
            session.query(Document).filter(Document.id.in_(document_ids)).update(
                {"is_active": False}, synchronize_session=False
            )
            session.commit()
            return True
        except Exception as e:
            session.rollback()
            print(f"批量删除文档失败: {e}")
            raise e
        finally:
            session.close()

    def get_chat_history(self, session_id, limit=50):
        """获取会话历史"""
        session = self.get_session()
        try:
            chats = session.query(ChatHistory).filter(
                ChatHistory.session_id == session_id
            ).order_by(ChatHistory.created_at.asc()).limit(limit).all()
            return chats if chats else []
        finally:
            session.close()

    def get_latest_message(self, session_id):
        """获取会话最新一条消息预览"""
        session = self.get_session()
        try:
            chat = session.query(ChatHistory).filter(
                ChatHistory.session_id == session_id
            ).order_by(ChatHistory.created_at.desc()).first()
            if not chat:
                return ""
            text = chat.user_message or chat.assistant_message or ""
            text = text.replace("\n", " ").strip()
            return text[:40] + ("..." if len(text) > 40 else "")
        finally:
            session.close()

    def get_all_sessions(self):
        """获取所有会话列表"""
        session = self.get_session()
        try:
            return session.query(ChatSession).order_by(ChatSession.updated_at.desc()).all()
        finally:
            session.close()

    def create_session(self, session_id, title="新对话"):
        """创建新会话"""
        session = self.get_session()
        try:
            chat_session = ChatSession(session_id=session_id, title=title)
            session.add(chat_session)
            session.commit()
            return chat_session.id
        except Exception as e:
            session.rollback()
            print(f"创建会话失败: {e}")
            raise e
        finally:
            session.close()

    def delete_session(self, session_id):
        """删除会话及其历史"""
        session = self.get_session()
        try:
            session.query(ChatHistory).filter(ChatHistory.session_id == session_id).delete()
            session.query(ChatSession).filter(ChatSession.session_id == session_id).delete()
            session.commit()
            return True
        except Exception as e:
            session.rollback()
            print(f"删除会话失败: {e}")
            raise e
        finally:
            session.close()

    def update_session_title(self, session_id, title):
        """更新会话标题"""
        session = self.get_session()
        try:
            session.query(ChatSession).filter(ChatSession.session_id == session_id).update(
                {"title": title}
            )
            session.commit()
        except Exception as e:
            session.rollback()
            print(f"更新会话标题失败: {e}")
        finally:
            session.close()

    def save_chat_history(self, session_id, user_message, assistant_message, document_ids=None, used_chunks=None):
        session = self.get_session()
        try:
            chat_history = ChatHistory(
                session_id=session_id,
                user_message=user_message,
                assistant_message=assistant_message,
                document_ids=document_ids,
                used_chunks=used_chunks
            )
            session.add(chat_history)
            
            # 更新会话的更新时间
            session.query(ChatSession).filter(ChatSession.session_id == session_id).update(
                {"updated_at": datetime.now()}
            )
            
            session.commit()
        except Exception as e:
            print(f"保存聊天记录失败: {e}")
            session.rollback()
            raise e
        finally:
            session.close()

    def save_chunks(self, document_id, parent_docs, child_docs, parent_vector_ids, child_vector_ids):
        """保存文档块到数据库"""
        session = self.get_session()
        try:
            parent_chunk_map = {}
            for parent_doc, vector_id in zip(parent_docs, parent_vector_ids):
                parent_chunk = ParentChunk(
                    document_id=document_id,
                    parent_id=parent_doc.metadata.get('parent_id'),
                    content=parent_doc.page_content,
                    json_metadata=str(parent_doc.metadata),
                    vector_id=vector_id
                )
                session.add(parent_chunk)
                session.flush()
                parent_chunk_map[parent_chunk.parent_id] = parent_chunk.id

            for index, (child_doc, vector_id) in enumerate(zip(child_docs, child_vector_ids)):
                parent_id = child_doc.metadata.get('parent_id', 'unknown')
                parent_chunk_id = parent_chunk_map.get(parent_id)
                if parent_chunk_id is None:
                    raise ValueError(f"未找到父块: {parent_id}")

                child_chunk = ChildChunk(
                    document_id=document_id,
                    parent_chunk_id=parent_chunk_id,
                    child_id=child_doc.metadata.get('child_id') or f"child_{index}",
                    content=child_doc.page_content,
                    json_metadata=str(child_doc.metadata),
                    vector_id=vector_id
                )
                session.add(child_chunk)

            session.commit()
        except Exception as e:
            session.rollback()
            print(f"保存文档块失败: {e}")
            raise e
        finally:
            session.close()

    def save_document_with_chunks(self, filename, file_path, content, parent_docs, child_docs, parent_vector_ids, child_vector_ids):
        """保存文档及其块到数据库"""
        doc_id = self.create_document(filename, file_path, content, len(child_docs))
        self.save_chunks(doc_id, parent_docs, child_docs, parent_vector_ids, child_vector_ids)
        return doc_id
