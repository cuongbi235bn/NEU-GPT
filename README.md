# NEU-GPT

Mô hình ngôn ngữ Transformer thu nhỏ, huấn luyện từ đầu bằng PyTorch để trả lời câu hỏi tuyển sinh NEU. Bài tập nhóm môn Deep Learning.

- `train.py`: dữ liệu hỏi đáp, kiến trúc và vòng huấn luyện. Chạy xong sẽ lưu `neu_brain_ultimate.pth`.
- `app.py`: web chat Streamlit, cần `neu_brain_ultimate.pth` ở cùng thư mục.

```
pip install torch streamlit
python train.py
streamlit run app.py
```

File trọng số không nằm trong repo vì dung lượng lớn.
