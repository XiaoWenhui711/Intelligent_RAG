import os.path
import tempfile

from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


class DocumentProcessor:
    def __init__(self, config):
        self.config = config
        self.text_splitter= RecursiveCharacterTextSplitter(
            chunk_size=self.config.CHUNK_SIZE,
            chunk_overlap=self.config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", "。", "！", "？", " ", ""],
        )
        #父文档分割器
        self.parent_splitter=RecursiveCharacterTextSplitter(
            chunk_size=self.config.CHUNK_SIZE*2,
            chunk_overlap=self.config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", "。", "！", "？"],
        )
        #子文档分割器
        self.child_splitter=RecursiveCharacterTextSplitter(
            chunk_size=self.config.CHUNK_SIZE//2,
            chunk_overlap=self.config.CHUNK_OVERLAP//2,
            separators=["\n\n", "\n", "。", "！", "？", " ",],
        )

    def load_document(self, uploaded_file):
        """加载上传的文档"""
        # 保存临时文件
        with tempfile.NamedTemporaryFile(delete=False,suffix=f".{uploaded_file.name.split('.')[-1]}") as temp_file:
            temp_file.write(uploaded_file.getvalue())
            temp_path=temp_file.name
        print(temp_path)
        try:
            #根据文件类型选择加载器
            if uploaded_file.name.endswith('.pdf'):
                loader=PyPDFLoader(temp_path)
            elif uploaded_file.name.endswith('.docx'):
                loader=Docx2txtLoader(temp_path)
            elif uploaded_file.name.endswith('.txt'):
                loader=TextLoader(temp_path,encoding="utf-8")
            else:
                raise ValueError(f"不支持的文件类型:{uploaded_file.name}")
            documents=loader.load()
            return documents
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    def create_parent_child_chunks(self, documents, filename):
        """创建父子文档块"""
        parent_docs = self.parent_splitter.split_documents(documents)
        child_docs = []

        for i, parent_doc in enumerate(parent_docs):
            # 为每个父文档创建唯一ID
            parent_id = f"{filename}_parent_{i}"
            parent_doc.metadata['parent_id'] = parent_id
            parent_doc.metadata['doc_type'] = 'parent'

            # 从父文档创建子文档
            child_chunks = self.child_splitter.split_documents([parent_doc])
            for j, child_doc in enumerate(child_chunks):
                child_doc.metadata['parent_id'] = parent_id
                child_doc.metadata['child_id'] = f"child_{i}_{j}"
                child_doc.metadata['doc_type'] = 'child'
                child_docs.append(child_doc)

        return parent_docs, child_docs
