import os
import uuid
import streamlit as st
from database import init_db, SessionLocal, Conversation, Message
from rag import ingest_file, ocr_office_images, search
from llm import CloudLLM

# ================== 基本配置 ==================

API_KEY = "sk-dflhrohzbcvnzxflxsinstoffxfphtvmqsaxawaczghhcedb"

TEXT_MODEL = "Qwen/Qwen2.5-7b-Instruct"
VISION_MODEL = "Qwen/Qwen2.5-VL-72B-Instruct"

# 上传文件保存目录（持久化）
UPLOAD_DIR = "uploaded_files"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# 初始化 DB / LLM
init_db()
llm = CloudLLM(API_KEY)


# ================== 工具函数 ==================

def load_conversations():
    session = SessionLocal()
    convs = session.query(Conversation).order_by(
        Conversation.created_at.desc()
    ).all()
    session.close()
    return convs


def create_conversation():
    session = SessionLocal()
    conv = Conversation()
    session.add(conv)
    session.commit()
    cid = conv.id
    session.close()
    st.session_state.current_conv_id = cid


def delete_conversation(conv_id: int):
    session = SessionLocal()
    conv = session.query(Conversation).filter_by(id=conv_id).first()
    if conv:
        session.delete(conv)
        session.commit()
    session.close()
    st.session_state.current_conv_id = None


def save_message(conv_id: int, role: str, content: str):
    session = SessionLocal()
    msg = Message(conversation_id=conv_id, role=role, content=content)
    session.add(msg)
    session.commit()
    session.close()


def answer_with_kb(current_llm: CloudLLM, question: str, top_k: int = 5) -> str:
    """使用知识库检索结果回答问题。"""
    chunks = search(question, top_k=top_k)
    if not chunks:
        return "知识库暂时没有相关内容，请先上传或记录知识。"

    context_parts = [
        f"[片段 {idx + 1}]\n{c.content}"
        for idx, c in enumerate(chunks)
    ]
    context = "\n\n".join(context_parts)

    prompt = (
        "你是一名一线支持工程师。回答必须短、小、硬："
        "1) 先给一句最关键的操作结论；"
        "2) 最多列出 3 个行动步骤，且每条不超过 30 字；"
        "3) 必要时最多列 3 个风险或注意点；"
        "4) 避免长篇解释，不要复述背景；"
        "5) 如信息不足，直说缺啥，不要猜。"
    )

    messages = [
        {"role": "system", "content": prompt},
        {
            "role": "user",
            "content": (
                f"用户问题：{question}\n\n"
                f"知识库内容：\n{context}\n\n"
                "请输出：核心结论 + 最多3步操作 + 最多3条注意事项。"
            ),
        },
    ]

    return current_llm.chat(TEXT_MODEL, messages)


# ================== Streamlit 主体 ==================


def main():
    st.set_page_config(
        page_title="云端 RAG + 多模态问答系统（SiliconFlow）",
        layout="wide",
    )

    # 轻量化配色与卡片样式
    st.markdown(
        """
        <style>
        .card { background: #ffffff; border-radius: 12px; padding: 16px 20px; box-shadow: 0 6px 24px rgba(15, 23, 42, 0.08); }
        .muted { color: #5f6b76; font-size: 13px; }
        .pill { display: inline-block; padding: 6px 10px; border-radius: 999px; background: #e7f0ff; color: #1d4ed8; font-weight: 600; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # 会话初始化
    if "current_conv_id" not in st.session_state:
        st.session_state.current_conv_id = None

    # ----------- 侧边栏：功能 + 对话管理 -----------
    with st.sidebar:
        st.title("功能导航")

        page = st.radio(
            "选择功能",
            ["上传文档", "知识库问答（支持图文）", "图片问答"],
            label_visibility="collapsed",  # 避免 label 为空的警告
        )

        st.markdown("---")
        st.subheader("对话管理")

        convs = load_conversations()

        if st.button("➕ 新建对话", use_container_width=True):
            create_conversation()
            st.rerun()

        if convs:
            options = {f"会话 {c.id}": c.id for c in convs}

            # 默认选中当前会话或最新会话
            if st.session_state.current_conv_id in options.values():
                default_label = [
                    k for k, v in options.items()
                    if v == st.session_state.current_conv_id
                ][0]
            else:
                default_label = list(options.keys())[0]
                st.session_state.current_conv_id = options[default_label]

            selected_label = st.selectbox(
                "对话列表",
                list(options.keys()),
                index=list(options.keys()).index(default_label),
            )
            st.session_state.current_conv_id = options[selected_label]

            if st.button("🗑 删除当前对话", use_container_width=True):
                delete_conversation(st.session_state.current_conv_id)
                st.rerun()
        else:
            st.info("暂无对话，请点击上方“新建对话”按钮。")

    # ----------- 页面：上传文档 -----------
    if page == "上传文档":
        st.header("📁 上传文档（含图片 OCR，构建知识库）")

        files = st.file_uploader(
            "选择文件（支持拖拽、粘贴），支持：PPTX / DOCX / XLSX / XLS / TXT",
            type=["pptx", "docx", "xlsx", "xls", "txt"],
            accept_multiple_files=True,
        )

        if st.button("开始导入", type="primary"):
            if not files:
                st.warning("⚠ 请先选择至少一个文件。")
            else:
                for f in files:
                    ext = "." + f.name.split(".")[-1].lower()

                    with st.spinner(f"正在上传文件：{f.name}..."):
                        file_bytes = f.read()
                        save_path = os.path.join(UPLOAD_DIR, f.name)
                        with open(save_path, "wb") as fp:
                            fp.write(file_bytes)

                    st.info(f"📄 {f.name} 上传成功，开始解析内容...")

                    ocr_text = ""
                    if VISION_MODEL:
                        with st.spinner("正在识别文档中的图片（OCR）..."):
                            ocr_text = ocr_office_images(
                                file_bytes, ext, llm, VISION_MODEL
                            )

                    with st.spinner("正在写入知识库（分块 + 向量化）..."):
                        try:
                            n = ingest_file(
                                filename=f.name,
                                ext=ext,
                                file_bytes=file_bytes,
                                extra_text=ocr_text,
                            )
                            st.success(f"✅ {f.name} 导入完成，共生成 {n} 个片段。")
                        except Exception as e:
                            st.error(f"❌ 导入 {f.name} 失败：{e}")

        st.markdown("---")
        st.caption(
            "提示：上传的原始文件保存在项目目录下的 `uploaded_files/` 文件夹中，重启程序不会丢失。"
        )

    # ----------- 页面：知识库问答（支持图文） -----------
    elif page == "知识库问答（支持图文）":
        st.header("💬 知识库问答（支持图文 RAG，按“培训讲师方式”读文档）")

        conv_id = st.session_state.current_conv_id
        if conv_id is None:
            st.warning("请先在左侧创建一个对话。")
            st.stop()

        # AI 记忆写入知识库（支持粘贴图片，记忆为全局，不限对话）
        with st.expander("🧠 添加 AI 记忆（写入知识库，作为文档的一部分）", expanded=False):
            mem_text = st.text_area(
                "输入你想让 AI 永久记住的知识，例如某类故障的原因和处理方法：",
                placeholder="例：回火炉报警302的原因是XXX，处理方法是YYY...",
                height=120,
            )

            # 通过文件上传器承载“粘贴”能力：多数浏览器支持把图片直接粘贴进此区域
            mem_images = st.file_uploader(
                "可选：直接 Ctrl+V 粘贴图片到此处（也可拖拽/选择），系统会识别后写入知识库",
                type=["png", "jpg", "jpeg"],
                accept_multiple_files=True,
                label_visibility="visible",
                key="memory_image_uploader",
            )

            if st.button("保存为记忆", key="save_memory"):
                if not mem_text.strip() and not mem_images:
                    st.warning("请输入文字或粘贴至少一张图片后再保存。")
                else:
                    combined_text = mem_text.strip()

                    # 识别记忆图片并追加描述，保证可被检索
                    for idx, img in enumerate(mem_images or []):
                        img_bytes = img.read()
                        if VISION_MODEL:
                            with st.spinner(f"正在识别记忆图片 {idx + 1}..."):
                                try:
                                    img_desc = llm.chat_with_image(
                                        model=VISION_MODEL,
                                        prompt="请提取图片中的文字，并简要描述关键内容，用于后续检索。",
                                        image_bytes=img_bytes,
                                    )
                                except Exception as exc:
                                    img_desc = f"[图片识别失败: {exc}]"
                        else:
                            img_desc = "[未配置视觉模型，未识别图片]"

                        combined_text = (combined_text + "\n\n" + img_desc).strip()

                    mem_filename = f"memory_{uuid.uuid4().hex}.txt"
                    ingest_file(
                        filename=mem_filename,
                        ext=".txt",
                        file_bytes=combined_text.encode("utf-8"),
                        extra_text="",
                    )
                    st.success("✅ 记忆已写入知识库（全局生效，包含图片描述，可被后续检索）。")

        st.markdown("---")

        session = SessionLocal()
        msgs = (
            session.query(Message)
            .filter_by(conversation_id=conv_id)
            .order_by(Message.created_at)
            .all()
        )
        session.close()

        for m in msgs:
            with st.chat_message(m.role):
                st.write(m.content)

        st.markdown(
            '<div class="card"><span class="pill">提问区</span>'
            '<div style="margin-top:8px;" class="muted">文字提问 + 粘贴/拖拽图片，AI 将结合知识库回答。</div></div>',
            unsafe_allow_html=True,
        )

        img_files = st.file_uploader(
            "在此粘贴 / 拖拽图片（可多张，PNG/JPG）",
            type=["png", "jpg", "jpeg"],
            accept_multiple_files=True,
            key="qa_image_uploader",
        )
        user_text = st.chat_input("请输入你的问题（可配合上方图片）")

        if user_text or img_files:
            img_bytes_list = []
            answer = ""

            if user_text:
                save_message(conv_id, "user", user_text)
                with st.chat_message("user"):
                    st.write(user_text)

            if img_files:
                for idx, img in enumerate(img_files):
                    img_bytes = img.read()
                    img_bytes_list.append(img_bytes)
                    save_message(conv_id, "user", f"[图片{idx + 1}]")
                    with st.chat_message("user"):
                        st.image(img_bytes, caption=f"用户上传图片 {idx + 1}")

            if img_bytes_list:
                primary_img = img_bytes_list[0]
                kb_answer = answer_with_kb(
                    llm,
                    user_text or "请根据知识库内容和图片说明如何处理该情况。",
                )

                prompt_for_vision = (
                    "下面是系统知识库中，关于该问题的文字说明：\n\n"
                    f"{kb_answer}\n\n"
                    "现在结合用户上传的图片，再给出一步一步的操作指引。"
                )

                with st.chat_message("assistant"):
                    with st.spinner("AI 正在结合知识库和图片进行分析..."):
                        answer = llm.chat_with_image(
                            model=VISION_MODEL,
                            prompt=prompt_for_vision,
                            image_bytes=primary_img,
                        )
                        st.write(answer)
            else:
                with st.chat_message("assistant"):
                    with st.spinner("AI 正在阅读知识库并整理答案..."):
                        answer = answer_with_kb(llm, user_text)
                        st.write(answer)

            save_message(conv_id, "assistant", answer)

    # ----------- 页面：图片问答（不依赖知识库） -----------
    elif page == "图片问答":
        st.header("🖼 图片问答（不依赖知识库，直接根据图片作答）")

        img = st.file_uploader(
            "上传或粘贴图片",
            type=["png", "jpg", "jpeg"],
            key="pure_image_uploader",
        )
        question = st.text_input(
            "你想问图片什么问题？（若留空则让 AI 自动描述图片）",
            key="pure_image_question",
        )

        if img and st.button("开始识别", type="primary"):
            img_bytes = img.read()
            prompt = question or "请详细描述这张图片的内容。"

            with st.spinner("AI 正在分析图片..."):
                answer = llm.chat_with_image(
                    model=VISION_MODEL,
                    prompt=prompt,
                    image_bytes=img_bytes,
                )

            st.image(img_bytes, caption="已上传图片")
            st.success(answer)


if __name__ == "__main__":
    main()
