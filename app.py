import time
import streamlit as st
from config.config import Config
from core.database import DatabaseManager
from core.document_processor import DocumentProcessor
from core.vector_store import VectorStore
from core.rag_system import RAGSystem


def build_message_html(role: str, content: str, show_cursor: bool = False) -> str:
    """构建消息气泡HTML"""
    message_class = "message user" if role == "user" else "message"
    avatar_class = "user-avatar" if role == "user" else "assistant-avatar"
    content_class = "user-message" if role == "user" else "assistant-message"
    avatar_icon = "🧑" if role == "user" else "🤖"
    cursor = "<span class='streaming-cursor'></span>" if show_cursor else ""

    return f"""
        <div class="{message_class}">
            <div class="message-avatar {avatar_class}">
                {avatar_icon}
            </div>
            <div class="message-content {content_class}">
                {content}{cursor}
            </div>
        </div>
        """


def display_message(role: str, content: str, docs=None) -> None:
    """显示带头像与样式的消息，并可选显示参考文档"""
    st.markdown(build_message_html(role, content), unsafe_allow_html=True)

    if docs and role == "assistant":
        with st.expander(" 参考来源", expanded=False):
            for i, doc in enumerate(docs, 1):
                snippet = getattr(doc, "page_content", str(doc))
                preview = f"{snippet[:200]}{'...' if len(snippet) > 200 else ''}"
                st.markdown(
                    f"""
                    <div class="doc-card">
                        <strong>📄 片段 {i}</strong><br/>
                        {preview}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def render_welcome_message() -> None:
    st.markdown(
        """
        <div class="message">
            <div class="message-avatar assistant-avatar">🤖</div>
            <div class="message-content assistant-message">
                👋 你好！我是你的AI智能助手。<br/><br/>
                💡 <strong>我能做什么：</strong><br/>
                • 📚 基于你上传的文档回答问题<br/>
                • 💬 进行日常对话交流<br/>
                • 🔎 提供准确的信息检索<br/><br/>
                请上传文档或直接开始对话吧！
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def init_chat_history() -> None:
    st.session_state.messages = []


def build_ui() -> None:
    st.set_page_config(page_title="智能文档检索助手", layout="wide", page_icon="🤖", initial_sidebar_state="expanded")
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;600;700&display=swap');
            :root {
                --bg-soft: #f6f7fb;
                --card: #ffffff;
                --border: #e6e8ef;
                --text: #1f2430;
                --muted: #6b7280;
                --primary: #3b82f6;
                --primary-2: #60a5fa;
                --assistant: #f3f4f8;
                --user: #e8f1ff;
                --danger: #ef4444;
                --success: #10b981;
            }
            body { color: var(--text); font-family: 'Manrope', sans-serif; }
            .stApp {
                background: radial-gradient(circle at top, #ffffff 0%, #f6f7fb 55%, #f3f4f8 100%);
            }
            .main .block-container {
                max-width: 1040px;
                padding-top: 24px;
                padding-bottom: 36px;
            }
            .hero {
                background: #ffffff;
                color: var(--text);
                padding: 20px 24px;
                border-radius: 16px;
                text-align: left;
                margin: 8px 0 18px 0;
                border: 1px solid var(--border);
                box-shadow: 0 8px 16px rgba(15, 23, 42, 0.05);
            }
            .hero-title { font-size: 26px; font-weight: 700; }
            .hero-subtitle { font-size: 14px; opacity: 0.9; }
            .mode-badge-normal, .mode-badge-kb {
                display: inline-block;
                padding: 4px 12px;
                border-radius: 999px;
                font-size: 13px;
                font-weight: 500;
                margin-bottom: 12px;
            }
            .mode-badge-normal {
                background: #f0fdf4;
                color: #166534;
                border: 1px solid #bbf7d0;
            }
            .mode-badge-kb {
                background: #fdf4ff;
                color: #86198f;
                border: 1px solid #fbcfe8;
            }
            .stChatMessage { max-width: 760px; }
            .chat-container {
                background: var(--card);
                border: 1px solid var(--border);
                border-radius: 18px;
                padding: 20px 24px;
                margin-bottom: 16px;
                box-shadow: 0 10px 18px rgba(15, 23, 42, 0.06);
            }
            .chat-title { font-size: 18px; font-weight: 700; }
            .chat-subtitle { font-size: 13px; color: var(--muted); }
            .message {
                display: flex;
                align-items: flex-start;
                gap: 12px;
                margin: 12px 0;
            }
            .message.user { flex-direction: row-reverse; }
            .message-avatar {
                width: 32px;
                height: 32px;
                display: flex;
                align-items: center;
                justify-content: center;
                border-radius: 999px;
                font-size: 16px;
                background: #eef2ff;
                border: 1px solid var(--border);
            }
            .assistant-avatar { background: #ede9fe; }
            .user-avatar { background: #dbeafe; }
            .message-content {
                max-width: 640px;
                padding: 12px 16px;
                border-radius: 16px;
                border: 1px solid var(--border);
                line-height: 1.6;
                box-shadow: 0 6px 12px rgba(15, 23, 42, 0.04);
            }
            .assistant-message { background: var(--assistant); }
            .user-message { background: var(--user); }
            .doc-card {
                background: var(--card);
                border: 1px dashed var(--border);
                border-radius: 10px;
                padding: 10px 12px;
                margin: 8px 0;
                color: var(--muted);
                font-size: 13px;
            }
            .status-indicator {
                border-radius: 999px;
                padding: 6px 12px;
                font-size: 13px;
                display: inline-block;
            }
            .status-rag {
                background: #e8f1ff;
                color: #1d4ed8;
                border: 1px solid #c7d2fe;
            }
            .status-normal {
                background: #ffffff;
                color: #475569;
                border: 1px solid var(--border);
            }
            .error-message {
                background: #fef2f2;
                border: 1px solid #fecaca;
                color: #991b1b;
                padding: 12px;
                border-radius: 8px;
                margin: 8px 0;
            }
            .session-item {
                background: var(--card);
                border: 1px solid var(--border);
                border-radius: 8px;
                padding: 10px;
                margin: 6px 0;
                cursor: pointer;
                transition: all 0.2s;
            }
            .session-item:hover {
                border-color: var(--primary);
                box-shadow: 0 2px 8px rgba(90, 123, 255, 0.1);
            }
            [data-testid="stSidebar"] {
                background-color: #f7f8fb;
                border-right: 1px solid var(--border);
            }
            [data-testid="stChatInput"] textarea {
                background: #ffffff;
                border: 1px solid var(--border);
                border-radius: 12px;
                padding: 12px;
            }
            [data-testid="stChatInput"] button {
                border-radius: 10px;
                background: var(--primary);
                color: #ffffff;
            }
            .preview-content {
                background: #f9fafb;
                border-left: 3px solid var(--primary);
                padding: 10px;
                margin: 8px 0;
                border-radius: 4px;
                font-size: 12px;
                max-height: 200px;
                overflow-y: auto;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def upload_and_process_document(uploaded_file, doc_processor, vector_store, db_manager):
    """上传并处理文档，带进度条"""
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    try:
        # 步骤1: 加载文档 (20%)
        status_text.text(f"📄 正在加载文档 {uploaded_file.name}...")
        documents = doc_processor.load_document(uploaded_file)
        progress_bar.progress(20)
        time.sleep(0.3)
        
        # 步骤2: 创建文档块 (40%)
        status_text.text("️ 正在切分文档块...")
        parent_docs, child_docs = doc_processor.create_parent_child_chunks(documents, uploaded_file.name)
        progress_bar.progress(40)
        time.sleep(0.3)
        
        # 步骤3: 创建文档记录 (70%)
        status_text.text("💾 正在创建文档记录...")
        content = "\n".join([doc.page_content for doc in documents])
        doc_id = db_manager.create_document(
            filename=uploaded_file.name,
            file_path="",
            content=content,
            chunk_count=len(child_docs)
        )
        parent_id_map = {}
        for index, parent_doc in enumerate(parent_docs):
            old_parent_id = parent_doc.metadata.get("parent_id")
            new_parent_id = f"{doc_id}_parent_{index}"
            parent_doc.metadata["parent_id"] = new_parent_id
            parent_doc.metadata["document_id"] = str(doc_id)
            if old_parent_id:
                parent_id_map[old_parent_id] = new_parent_id

        for index, child_doc in enumerate(child_docs):
            old_parent_id = child_doc.metadata.get("parent_id")
            child_doc.metadata["parent_id"] = parent_id_map.get(old_parent_id, old_parent_id)
            child_doc.metadata["child_id"] = f"{doc_id}_child_{index}"
            child_doc.metadata["document_id"] = str(doc_id)
        progress_bar.progress(70)
        time.sleep(0.3)

        # 步骤4: 添加到向量存储并保存块 (90%)
        status_text.text("🗄️ 正在生成向量并存储...")
        parent_vectors_ids, child_vectors_ids = vector_store.add_documents(parent_docs, child_docs, doc_id)
        db_manager.save_chunks(
            document_id=doc_id,
            parent_docs=parent_docs,
            child_docs=child_docs,
            parent_vector_ids=parent_vectors_ids,
            child_vector_ids=child_vectors_ids
        )
        
        progress_bar.progress(100)
        status_text.text("✅ 处理完成！")
        time.sleep(0.5)
        
        st.success(f"✨ 文档 {uploaded_file.name} 处理完成！共 {len(child_docs)} 个知识片段。")
        return True
        
    except FileNotFoundError as e:
        st.error(f"❌ 文件未找到: {str(e)}")
        return False
    except PermissionError as e:
        st.error(f"❌ 权限错误，无法访问文件: {str(e)}")
        return False
    except ValueError as e:
        st.error(f"❌ 文件格式错误: {str(e)}")
        return False
    except Exception as e:
        st.error(f"❌ 处理文档 {uploaded_file.name} 时出错：{str(e)}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        progress_bar.empty()
        status_text.empty()


@st.cache_resource
def init_system():
    config = Config()
    db_manager = DatabaseManager(config)
    doc_processor = DocumentProcessor(config)
    vector_store = VectorStore(config)
    rag_system = RAGSystem(config, db_manager, vector_store)
    return config, db_manager, doc_processor, vector_store, rag_system


def stream_response_generator(rag_system, message, selected_doc_ids, session_id, is_rag_mode):
    """流式响应生成器"""
    if is_rag_mode:
        for content, docs in rag_system.chat_with_documents_stream(
            message, selected_doc_ids, session_id
        ):
            yield content, docs
    else:
        for content in rag_system.normal_chat_stream(message, session_id):
            yield content, None


def display_streaming_message(role, generator, docs_placeholder=None):
    """显示流式消息"""
    message_class = "message user" if role == "user" else "message"
    avatar_class = "user-avatar" if role == "user" else "assistant-avatar"
    content_class = "user-message" if role == "user" else "assistant-message"
    avatar_icon = "🧑" if role == "user" else "🤖"

    message_placeholder = st.empty()
    final_content = ""
    retrieved_docs = None

    for content, docs in generator:
        final_content = content
        if docs is not None:
            retrieved_docs = docs
        
        display_content = content + "<span class='streaming-cursor'></span>"

        message_placeholder.markdown(f"""
        <div class="{message_class}">
            <div class="message-avatar {avatar_class}">
                {avatar_icon}
            </div>
            <div class="message-content {content_class}">
                {display_content}
            </div>
        </div>
        """, unsafe_allow_html=True)

    message_placeholder.markdown(f"""
    <div class="{message_class}">
        <div class="message-avatar {avatar_class}">
            {avatar_icon}
        </div>
        <div class="message-content {content_class}">
            {final_content}
        </div>
    </div>
    """, unsafe_allow_html=True)

    if retrieved_docs and role == "assistant" and docs_placeholder:
        with docs_placeholder:
            with st.expander("📚 参考来源", expanded=False):
                for i, doc in enumerate(retrieved_docs, 1):
                    snippet = getattr(doc, "page_content", str(doc))
                    preview = f"{snippet[:200]}{'...' if len(snippet) > 200 else ''}"
                    st.markdown(f"""
                    <div class="doc-card">
                        <strong> 片段 {i}</strong><br/>
                        {preview}
                    </div>
                    """, unsafe_allow_html=True)

    return final_content, retrieved_docs


def main():
    build_ui()
    config, db_manager, doc_processor, vector_store, rag_system = init_system()
    documents = db_manager.get_all_documents()
    
    # 初始化会话状态
    if 'session_id' not in st.session_state or st.session_state.session_id is None:
        st.session_state.session_id = rag_system.generate_session_id()
        db_manager.create_session(st.session_state.session_id, "新对话")
    
    if 'messages' not in st.session_state:
        init_chat_history()
    
    if 'current_tab' not in st.session_state:
        st.session_state.current_tab = "chat"

    selected_doc_ids = []
    
    with st.sidebar:
        st.markdown("### 🎯 功能导航")
        
        # 标签页切换
        tabs = st.radio("功能导航", ["💬 对话", "📚 知识库", "📜 历史会话"], 
                   label_visibility="collapsed",
                       key="sidebar_tabs")
        
        if tabs == "💬 对话":
            st.session_state.current_tab = "chat"
            
            # 当前会话信息
            st.markdown("###  当前对话")
            st.caption(f"会话ID: {st.session_state.session_id[:8]}...")
            
            if st.button("🆕 新建对话", use_container_width=True):
                st.session_state.session_id = rag_system.generate_session_id()
                db_manager.create_session(st.session_state.session_id, "新对话")
                init_chat_history()
                st.rerun()
        
        elif tabs == "📚 知识库":
            st.session_state.current_tab = "knowledge"
            st.markdown("### 📁 文档管理")

            # 文档上传
            uploaded_files = st.file_uploader(
                "上传知识库文档",
                type=['pdf', 'docx', 'txt'],
                accept_multiple_files=True,
                help="支持 PDF、Word 和txt文件"
            )

            if uploaded_files:
                for uploaded_file in uploaded_files:
                    if st.button(f" 处理 {uploaded_file.name}", key=f"process_{uploaded_file.name}"):
                        if upload_and_process_document(uploaded_file, doc_processor, vector_store, db_manager):
                            st.rerun()

            st.markdown("---")

            # 已有文档
            st.markdown("### 📚 知识库文档")
            if documents:
                st.markdown("---")

                # 批量操作
                doc_options_with_id = {f"{doc.filename} (ID:{doc.id})": doc.id for doc in documents}
                
                # 批量删除
                selected_for_delete = st.multiselect(
                    "选择要删除的文档",
                    options=list(doc_options_with_id.keys()),
                    key="batch_delete_select"
                )
                
                if selected_for_delete and st.button("️ 批量删除选中", type="secondary", use_container_width=True):
                    ids_to_delete = [doc_options_with_id[name] for name in selected_for_delete]
                    if db_manager.batch_delete_documents(ids_to_delete):
                        for doc_id in ids_to_delete:
                            vector_store.delete_documents(doc_id)
                        st.success(f"✅ 已删除 {len(ids_to_delete)} 个文档")
                        st.rerun()
                
                st.markdown("---")
                
                # 文档列表
                for doc in documents:
                    with st.container():
                        col1, col2, col3 = st.columns([5, 1, 1])
                        with col1:
                            st.markdown(
                                f"""
                                <div class="doc-card">
                                    <strong>{doc.filename}</strong><br/>
                                    <small>{doc.created_at.strftime('%Y-%m-%d %H:%M:%S')}</small><br/>
                                    <small>包含 {doc.chunk_count} 个知识片段</small>
                                </div>
                                """,
                                unsafe_allow_html=True
                            )
                        with col2:
                            if st.button("👁️", key=f"preview_{doc.id}", help="预览文档"):
                                st.session_state.preview_doc_id = doc.id
                                st.rerun()
                        with col3:
                            if st.button("删除", key=f"delete_{doc.id}", help="删除文档", use_container_width=True):
                                if db_manager.delete_document(doc.id):
                                    vector_store.delete_documents(doc.id)
                                    st.success(f"✅ 已删除 {doc.filename}")
                                    st.rerun()
                
                
            else:
                st.info("暂无文档，请上传文档以构建知识库。")
                st.session_state.selected_docs = []
            
            total_docs = len(documents) if documents else 0
            st.metric("📄 文档总数", total_docs)
        
        elif tabs == "📜 历史会话":
            st.session_state.current_tab = "history"
            st.markdown("### 📜 历史会话")
            
            sessions = db_manager.get_all_sessions()
            if sessions:
                for session in sessions:
                    with st.container():
                        col1, col2 = st.columns([4, 1])
                        with col1:
                            is_current = session.session_id == st.session_state.session_id
                            session_label = f"{'🔵 ' if is_current else ''}{session.title}"
                            preview = db_manager.get_latest_message(session.session_id)
                            label = session_label
                            if preview:
                                label = f"{session_label}\n{preview}"

                            if st.button(label, key=f"session_{session.id}", use_container_width=True):
                                st.session_state.session_id = session.session_id
                                # 加载会话历史
                                history = db_manager.get_chat_history(session.session_id)
                                st.session_state.messages = []
                                for chat in history:
                                    st.session_state.messages.append({"role": "user", "content": chat.user_message})
                                    st.session_state.messages.append({"role": "assistant", "content": chat.assistant_message})
                                st.session_state.current_tab = "chat"
                                st.session_state.sidebar_tabs = "💬 对话"
                                st.rerun()
                        with col2:
                            if st.button("删除", key=f"del_session_{session.id}", use_container_width=True):
                                db_manager.delete_session(session.session_id)
                                if session.session_id == st.session_state.session_id:
                                    st.session_state.session_id = rag_system.generate_session_id()
                                    db_manager.create_session(st.session_state.session_id, "新对话")
                                    init_chat_history()
                                st.rerun()
            else:
                st.info("暂无历史会话")
            
            st.markdown("---")
            if st.button("🗑️ 清空所有历史", type="secondary", use_container_width=True):
                for session in sessions:
                    db_manager.delete_session(session.session_id)
                st.session_state.session_id = rag_system.generate_session_id()
                db_manager.create_session(st.session_state.session_id, "新对话")
                init_chat_history()
                st.success("✅ 已清空所有历史会话")
                st.rerun()

        if tabs == "💬 对话" and documents:
            st.markdown("---")
            st.markdown("### 📌 对话知识源")
            doc_options = {f"{doc.filename}": doc.id for doc in documents}
            selected_docs = st.multiselect(
                "选择知识源",
                options=list(doc_options.keys()),
                help="选择一个或多个文档作为知识源进行问答",
                key="knowledge_select"
            )
            st.session_state.selected_docs = [doc_options[doc] for doc in selected_docs] if selected_docs else []
        elif tabs == "💬 对话":
            st.session_state.selected_docs = []

        

    # 主聊天界面
    st.markdown("""
    <div class="chat-container">
        <div class="chat-header">
            <div class="chat-title">🤖 智能文档检索助手</div>
            <div class="chat-subtitle">基于知识库的智能问答系统</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # 状态显示
    col1, col2 = st.columns([2, 1])
    with col1:
        selected_docs = st.session_state.get('selected_docs', [])
        if selected_docs:
            st.markdown(f"""
            <div class="status-indicator status-rag">
                 知识库模式（{len(selected_docs)}个文档已选）
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="status-indicator status-normal">
                    普通对话模式（未选择文档）
            </div>
            """, unsafe_allow_html=True)

    if 'preview_doc_id' in st.session_state:
        preview_doc = db_manager.get_document_by_id(st.session_state.preview_doc_id)
        if preview_doc:
            with st.expander(f"📖 文档预览：{preview_doc.filename}", expanded=True):
                chunks = db_manager.get_document_chunks(st.session_state.preview_doc_id, limit=5)
                if chunks:
                    for i, chunk in enumerate(chunks, 1):
                        st.markdown(f"**片段 {i}**")
                        st.markdown(f"<div class='preview-content'>{chunk.content}</div>", unsafe_allow_html=True)
                else:
                    st.info("暂无可预览片段")

                if st.button("关闭预览", key="close_preview_main"):
                    del st.session_state.preview_doc_id
                    st.rerun()

    chat_container = st.container()
    with chat_container:
        if not st.session_state.messages:
            render_welcome_message()
        else:
            for message in st.session_state.messages:
                role = message.get("role", "assistant")
                content = message.get("content", "")
                docs = message.get("docs")
                
                st.markdown(build_message_html(role, content), unsafe_allow_html=True)

                if role == "assistant" and docs:
                    with st.expander("📚 参考来源", expanded=False):
                        for i, doc in enumerate(docs, 1):
                            snippet = getattr(doc, "page_content", str(doc))
                            preview = f"{snippet[:200]}{'...' if len(snippet) > 200 else ''}"
                            st.markdown(
                                f"""
                                <div class="doc-card">
                                    <strong>📄 片段 {i}</strong><br/>
                                    {preview}
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

    user_input = st.chat_input("输入你的问题...")
    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})

        st.markdown(build_message_html("user", user_input), unsafe_allow_html=True)

        docs_placeholder = st.empty()
        message_placeholder = st.empty()
        message_placeholder.markdown(build_message_html("assistant", "⏳ 正在思考..."), unsafe_allow_html=True)

        try:
            selected_docs = st.session_state.get('selected_docs', [])
            if selected_docs:
                # RAG模式
                full_answer = ""
                retrieved_docs = None
                for content, docs in stream_response_generator(
                    rag_system, user_input, selected_docs, st.session_state.session_id, is_rag_mode=True
                ):
                    full_answer = content
                    if docs is not None:
                        retrieved_docs = docs
                    message_placeholder.markdown(build_message_html("assistant", full_answer, show_cursor=True), unsafe_allow_html=True)

                if not full_answer:
                    full_answer = "抱歉，未收到模型响应。"
                message_placeholder.markdown(build_message_html("assistant", full_answer), unsafe_allow_html=True)

                if retrieved_docs:
                    with st.expander("📚 参考来源", expanded=False):
                        for i, doc in enumerate(retrieved_docs, 1):
                            snippet = getattr(doc, "page_content", str(doc))
                            preview = f"{snippet[:200]}{'...' if len(snippet) > 200 else ''}"
                            st.markdown(f"""
                            <div class="doc-card">
                                <strong>📄 片段 {i}</strong><br/>
                                {preview}
                            </div>
                            """, unsafe_allow_html=True)

                st.session_state.messages.append({"role": "assistant", "content": full_answer, "docs": retrieved_docs})
            else:
                # 普通模式
                full_answer = ""
                for content, _ in stream_response_generator(
                    rag_system, user_input, [], st.session_state.session_id, is_rag_mode=False
                ):
                    full_answer = content
                    message_placeholder.markdown(build_message_html("assistant", full_answer, show_cursor=True), unsafe_allow_html=True)

                if not full_answer:
                    full_answer = "抱歉，未收到模型响应。"
                message_placeholder.markdown(build_message_html("assistant", full_answer), unsafe_allow_html=True)
                st.session_state.messages.append({"role": "assistant", "content": full_answer})

        except Exception as e:
            error_msg = f"""
            <div class="error-message">
                <strong>❌ 请求失败</strong><br/>
                错误类型: {type(e).__name__}<br/>
                详细信息: {str(e)}<br/>
                <small>请检查网络连接或API配置</small>
            </div>
            """
            st.markdown(error_msg, unsafe_allow_html=True)
            st.session_state.messages.append({"role": "assistant", "content": f"抱歉，处理您的请求时出现错误：{str(e)}"})

if __name__ == "__main__":
    main()

