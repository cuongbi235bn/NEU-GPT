import streamlit as st
import torch
import torch.nn as nn
import math
import re
import random
import time

# ==========================================
# 1. CẤU HÌNH GIAO DIỆN WEB
# ==========================================
st.set_page_config(page_title="GEMINEU", page_icon="🎓", layout="centered")

st.title("🎓Tư Vấn Tuyển Sinh")
st.caption("🚀 Kết nối tri thức - Vững bước tương lai")

# ==========================================
# 2. KHÔI PHỤC LẠI KIẾN TRÚC BỘ NÃO
# ==========================================
def tokenize(text):
    return re.findall(r'\w+|[^\w\s]', text.lower())

SPECIAL_TOKENS = ["<PAD>", "<UNK>", "<BOS>", "<EOS>"]

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))
    def forward(self, x): return self.dropout(x + self.pe[:, :x.size(1)])

class NEU_GPT_Pro(nn.Module):
    def __init__(self, vocab_size, pad_idx, d_model=512, nhead=8, num_layers=6, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        decoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=2048, dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(decoder_layer, num_layers=num_layers)
        self.fc_out = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        sz = x.size(1)
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0)).to(x.device)
        src = self.embedding(x) * math.sqrt(512)
        return self.fc_out(self.transformer(self.pos_encoder(src), mask=mask, is_causal=True))

# ==========================================
# 3. TẢI NÃO BỘ VÀO RAM (CHỈ 1 LẦN)
# ==========================================
device = torch.device('cpu') # App web chạy trên CPU là đủ nhẹ

@st.cache_resource 
def load_model():
    checkpoint = torch.load("neu_brain_ultimate.pth", map_location=device)
    vocab = checkpoint['vocab']
    word_to_idx = checkpoint['word_to_idx']
    idx_to_word = checkpoint['idx_to_word']
    pad_idx = word_to_idx["<PAD>"]
    
    model = NEU_GPT_Pro(len(vocab), pad_idx=pad_idx).to(device)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    return model, word_to_idx, idx_to_word

try:
    model, word_to_idx, idx_to_word = load_model()
    BOS_IDX, EOS_IDX = word_to_idx["<BOS>"], word_to_idx["<EOS>"]
    PAD_IDX, UNK_IDX = word_to_idx["<PAD>"], word_to_idx["<UNK>"]
except Exception as e:
    st.error(f"⚠️ Lỗi: Không tìm thấy file 'neu_brain_ultimate.pth'. Chi tiết: {e}")
    st.stop()

# ==========================================
# 4. LOGIC NHẢ CHỮ (ĐÃ VÁ LỖI + BỌC KẸO)
# ==========================================
def bot_reply(question, max_length=60):
    question_cleaned = f"[q] {question.lower()} [a]"
    tokens = tokenize(question_cleaned)
    prompt_ids = [BOS_IDX] + [word_to_idx.get(w, UNK_IDX) for w in tokens]
    prompt_length = len(prompt_ids) # Khóa chuẩn để cắt chuỗi
    
    input_tensor = torch.tensor([prompt_ids]).to(device)
    
    with torch.no_grad():
        for _ in range(max_length):
            output = model(input_tensor)
            next_id = torch.argmax(output[0, -1, :]).item()
            if next_id in [EOS_IDX, PAD_IDX]: break
            input_tensor = torch.cat([input_tensor, torch.tensor([[next_id]]).to(device)], dim=1)
            
    # Dịch ngược & Lấy đúng phần trả lời
    ans_ids = input_tensor[0].tolist()[prompt_length:]
    reply_words = [idx_to_word.get(i, "") for i in ans_ids]
    raw_reply = " ".join(reply_words).replace(" ,", ",").replace(" .", ".")
    
    if not raw_reply.strip():
        return "Xin lỗi, hiện tại hệ thống chưa cập nhật thông tin này. Bạn đổi cách hỏi thử xem nhé! 🤔"
        
    # BÍ KÍP 1: Bọc kẹo cho thân thiện
    greetings = [
        "Dạ, theo thông tin em nắm được thì: ",
        "Chào bạn, câu trả lời cho bạn đây nhé: ",
        "Theo đề án tuyển sinh mới nhất của trường: ",
        "Bạn tham khảo thông tin này nha: "
    ]
    friendly_reply = f"{random.choice(greetings)}**{raw_reply.capitalize()}** ✨"
    
    # Định dạng lại các từ viết tắt cho đẹp
    return friendly_reply.replace(" vnđ", " VNĐ").replace(" thpt", " THPT").replace(" neu", " NEU").replace(" fdi", " FDI")

# ==========================================
# 5. KHUNG CHAT TƯƠNG TÁC
# ==========================================
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Xin chào! Mình là Bot Tư vấn tuyển sinh NEU. Bạn muốn hỏi về **mã ngành, điểm chuẩn, hay cơ hội việc làm** nào?"}
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Hỏi tôi bất cứ điều gì về NEU..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.markdown("Đang tra cứu dữ liệu... ⏳")
        time.sleep(0.3) # Giả vờ độ trễ để trông giống AI đang suy nghĩ thật
        
        response = bot_reply(prompt)
        placeholder.markdown(response)
        
    st.session_state.messages.append({"role": "assistant", "content": response})