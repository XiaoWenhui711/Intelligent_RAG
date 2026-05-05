-- 初始化数据库架构脚本
-- 适用于 MySQL 数据库

-- 1. 创建 DOCUMENTS 表
CREATE TABLE IF NOT EXISTS DOCUMENTS (
    id INT AUTO_INCREMENT PRIMARY KEY COMMENT '主键，自增',
    filename VARCHAR(255) NOT NULL COMMENT '文件名',
    file_path VARCHAR(500) COMMENT '文件路径',
    content MEDIUMTEXT COMMENT '文档内容',
    chunk_count INT DEFAULT 0 COMMENT '文档块数量，默认0',
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    is_active BOOLEAN DEFAULT TRUE COMMENT '是否激活，默认true'
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='文档存储表';

-- 2. 创建 PARENT_CHUNKS 表
CREATE TABLE IF NOT EXISTS PARENT_CHUNKS (
    id INT AUTO_INCREMENT PRIMARY KEY COMMENT '主键，自增',
    document_id INT NOT NULL COMMENT '外键->documents.id',
    parent_id VARCHAR(100) UNIQUE NOT NULL COMMENT '父块唯一标识',
    content TEXT COMMENT '内容',
    json_metadata TEXT COMMENT 'JSON元数据',
    vector_id VARCHAR(100) COMMENT 'Chroma向量ID',
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    CONSTRAINT fk_parent_document FOREIGN KEY (document_id) REFERENCES DOCUMENTS(id) ON DELETE CASCADE,
    INDEX idx_parent_document_id (document_id),
    INDEX idx_parent_id (parent_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='父文档块表';

-- 3. 创建 CHILD_CHUNKS 表
CREATE TABLE IF NOT EXISTS CHILD_CHUNKS (
    id INT AUTO_INCREMENT PRIMARY KEY COMMENT '主键，自增',
    document_id INT NOT NULL COMMENT '外键->documents.id',
    parent_chunk_id INT NOT NULL COMMENT '外键->parent_chunks.id',
    child_id VARCHAR(100) NOT NULL COMMENT '子块标识',
    content TEXT COMMENT '内容',
    json_metadata TEXT COMMENT 'JSON元数据',
    vector_id VARCHAR(100) COMMENT 'Chroma向量ID',
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    CONSTRAINT fk_child_document FOREIGN KEY (document_id) REFERENCES DOCUMENTS(id) ON DELETE CASCADE,
    CONSTRAINT fk_child_parent_chunk FOREIGN KEY (parent_chunk_id) REFERENCES PARENT_CHUNKS(id) ON DELETE CASCADE,
    INDEX idx_child_document_id (document_id),
    INDEX idx_child_parent_id (parent_chunk_id),
    INDEX idx_child_id (child_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='子文档块表';

-- 4. 创建 CHAT_HISTORY 表
CREATE TABLE IF NOT EXISTS CHAT_HISTORY (
    id INT AUTO_INCREMENT PRIMARY KEY COMMENT '主键，自增',
    session_id VARCHAR(100) NOT NULL COMMENT '会话ID',
    user_message TEXT COMMENT '用户消息',
    assistant_message TEXT COMMENT '助手回复',
    document_ids VARCHAR(500) COMMENT '使用的文档ID(逗号分隔)',
    used_chunks TEXT COMMENT '使用的文档块(JSON)',
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    INDEX idx_chat_session_id (session_id),
    INDEX idx_chat_created_at (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='聊天历史表';

