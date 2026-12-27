# Hướng dẫn cho agent

- Cần giọng đọc tiếng Việt: làm theo [`README.md`](README.md). Lệnh duy nhất cần gọi là `haidung_v3/speak.py`.
- **Luôn dùng giọng A.** Đây là mặc định, không cần truyền `--voice`.
- Không gọi thẳng `haidung_v2` để đọc: đó là engine bên dưới, tự nó sẽ đọc bằng giọng khác (Hải Đăng).
- Chưa chạy `setup_models.py` thì chạy một lần trước.
- Luôn xem mã thoát và `status` trong file `.json` trước khi giao file. `needs_review` nghĩa là có đoạn cần nghe lại.
- Không commit bản thu giọng gốc, khóa API, hay file trong `output/`.
