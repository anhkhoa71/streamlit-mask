import streamlit as st
from utils import *
from PIL import Image
import gc
import torch

st.set_page_config(
    page_title="Phát hiện khẩu trang",
    layout="wide",
    initial_sidebar_state="collapsed"
)

@st.cache_resource
def load_css():
    with open("style.css") as f:
        return f"<style>{f.read()}</style>"

st.markdown(load_css(), unsafe_allow_html=True)

st.markdown('<div class="main-wow">Phát hiện tình trạng đeo khẩu trang</div>', unsafe_allow_html=True)
st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

# Hướng dẫn sử dụng
st.markdown("""
<div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
            padding: 20px; border-radius: 10px; margin: 20px 0;'>
    <h3 style='color: white; margin-top: 0;'>Hướng dẫn sử dụng</h3>
    <ol style='color: white; line-height: 1.8;'>
        <li>Tải lên ảnh chứa khuôn mặt một hoặc nhiều người người (định dạng JPG, PNG hoặc JPEG)</li>
        <li>Xem trước ảnh và kiểm tra</li>
        <li>Nhấn nút "Bắt đầu phát hiện" để phân tích</li>
        <li>Hệ thống sẽ tự động nhận diện và phân loại:
            <ul>
                <li><strong>Đeo khẩu trang đúng cách</strong> (màu xanh lá)</li>
                <li><strong>Không đeo khẩu trang</strong> (màu đỏ)</li>
                <li><strong>Đeo khẩu trang sai cách</strong> (màu vàng)</li>
            </ul>
        </li>
    </ol>
</div>
""", unsafe_allow_html=True)

class_names = [
    "BG",
    "Đeo đúng",
    "Không đeo",
    "Đeo sai"
]

# Load models riêng biệt để tránh tốn RAM
@st.cache_resource(show_spinner=False)
def get_fasterrcnn():
    with st.spinner("Đang tải Faster R-CNN..."):
        return load_fasterrcnn()

st.markdown("<br>", unsafe_allow_html=True)
uploaded_file = st.file_uploader(
    "Tải ảnh lên",
    type=["jpg", "png", "jpeg"],
    label_visibility="collapsed"
)

if uploaded_file:
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Chỉ dẫn bước 2
    st.markdown("""
    <div style='background: #f8f9fa; padding: 15px; border-radius: 8px; border-left: 4px solid #764ba2;'>
        <h4 style='margin-top: 0; color: #764ba2;'>Bước 2: Xác nhận và phát hiện</h4>
        <p style='margin-bottom: 0; color: #555;'>Kiểm tra ảnh bên dưới, sau đó nhấn nút để bắt đầu phân tích</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    detect = st.button("Bắt đầu phát hiện", key="detect_btn")
    
    # Đọc và xử lý ảnh
    image = Image.open(uploaded_file)
    image = correct_orientation(image).convert("RGB")
    
    # Resize ảnh lớn để tiết kiệm RAM
    max_size = 1024
    if max(image.size) > max_size:
        image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    
    if not detect:    
        st.markdown(
            """
            <div class='preview-container'>
                <div class='preview-label'>Xem trước ảnh</div>
            </div>
            """,
            unsafe_allow_html=True
        )
        col_center = st.columns([1, 3, 1])[1]
        with col_center:
            st.image(image, use_column_width=True)
    
    if detect:
        st.markdown("<br>", unsafe_allow_html=True)
        
        status_text = st.empty()
        
        # Load models chỉ khi cần
        status_text.markdown('<div class="status-text">Đang tải các mô hình...</div>', unsafe_allow_html=True)
        fasterrcnn_model = get_fasterrcnn()
        
        status_text.markdown('<div class="status-text">Đang chạy Faster R-CNN...</div>', unsafe_allow_html=True)
        fast = run_inference(image, fasterrcnn_model, 0.7)
        
        status_text.markdown('<div class="status-text">Hoàn thành phát hiện!</div>', unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        col1, col2 = st.columns(2)

        st.markdown(f"""
        <div class='model-card'>
            <div class='model-header'>
                <span class='model-name'>Faster R-CNN</span>
                <span class='model-time'>{fast['infer_time']:.3f}s</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        draw_boxes(fast["img_tensor"], fast["outputs"], "Faster R-CNN", class_names)
        status_text.empty()
        
        # Dọn dẹp memory ngay sau khi vẽ xong
        del fast
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()