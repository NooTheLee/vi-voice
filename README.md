# vi-voice

Biến kịch bản tiếng Việt thành file giọng đọc hoàn chỉnh (WAV, MP3) kèm phụ đề (SRT, VTT) và báo cáo kiểm tra (JSON).
Chạy trên CPU, không cần GPU, không cần khóa API. Sau khi tải model lần đầu thì chạy offline.

**Giọng mặc định là voice A.** Không cần truyền tùy chọn nào để dùng giọng này.

## Cài đặt (một lần)

Viết cho Windows, Python 3.13. Cần khoảng 2 GB ổ đĩa. Quy trình cài từ đầu dưới đây chưa được chạy thử trọn vẹn; gặp lỗi thì sửa và cập nhật README.

```powershell
git clone https://github.com/NooTheLee/vi-voice.git
cd vi-voice
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe setup_models.py
```

`setup_models.py` tải VieNeu-TTS v3 Turbo, bộ mã hóa âm thanh MOSS và Whisper `small` từ Hugging Face, khóa đúng phiên bản.
Nếu máy chưa có ffmpeg, bản đi kèm gói `imageio-ffmpeg` được dùng.
Trên macOS hoặc Linux, thay `.\.venv\Scripts\python.exe` bằng `.venv/bin/python` (chưa được kiểm tra).

## Dùng

```powershell
.\.venv\Scripts\python.exe haidung_v3\speak.py --file kich-ban.txt
```

```powershell
.\.venv\Scripts\python.exe haidung_v3\speak.py --text "Xin chào các bạn." --out output\chao.wav
```

Chạy thử với kịch bản mẫu: `--file haidung_v3\kich-ban-mau.txt`.

## Quy trình cho agent

1. Ghi kịch bản ra file `.txt` UTF-8.
2. Chạy `speak.py --file ...`. Mỗi lúc chỉ chạy một bản, vì máy đọc dùng nhiều CPU.
3. Xem mã thoát và `status` trong file `.json`:

   | Mã thoát | `status` | Việc cần làm |
   |---|---|---|
   | `0` | `ok` | Xong |
   | `3` | `needs_review` | File vẫn được ghi. Đọc mục `needs_review` (đoạn chữ, thời điểm, lỗi), thử `--take 2` hoặc sửa câu đó. Vẫn bị thì báo người dùng nghe lại đúng mốc đó |
   | `1`, `2` | không có | Lỗi, đọc thông báo |

4. Giao file `.mp3` hoặc `.wav` kèm trạng thái kiểm tra. Kiểm tra tự động không thay được việc nghe.
5. Khi đăng nội dung, ghi rõ "Giọng đọc được tạo bằng AI".

## Viết kịch bản

- **Mỗi dòng là một đoạn** và được nghỉ dài hơn giữa các đoạn, nên đừng xuống dòng giữa câu.
- `[pause]` hoặc `[pause=500ms]` chèn khoảng nghỉ. Đặt ở đầu hoặc giữa dòng; đặt ở cuối dòng sẽ bị bỏ qua.
- Thẻ cảm xúc như `[curious]`, `[dramatic]`, `[serious]`, `[reflective]` được hiểu và không bị đọc thành tiếng.
- Số, ngày, tiền tệ được tự chuyển thành chữ. Từ đọc sai (tên riêng, tiếng Anh) thì thêm vào `haidung_v2/PRONUNCIATION_DICTIONARY.json` hoặc viết phiên âm trong kịch bản.

## Tùy chọn

| Tùy chọn | Mặc định | Ý nghĩa |
|---|---|---|
| `--file` / `--text` | bắt buộc chọn một | Kịch bản |
| `--voice` | `A` | Repo này chỉ có giọng A |
| `--out` | `output/haidung_v3/<tên kịch bản>_A.wav` | Đường dẫn WAV, các file khác nằm cạnh. Chạy lại sẽ ghi đè |
| `--quality` | `quality` | `quality` kỹ nhất. `adaptive` nhanh hơn, hợp bài dài. `fast` để nghe nháp |
| `--profile` | `storytelling` | `storytelling`, `conversational`, `genz`, `news`, `dramatic`, `documentary`, `mystery`, `viral_short` |
| `--lufs` | `-16` | Độ to. Dùng khoảng `-18` đến `-20` nếu còn mix nhạc |
| `--take` | `1` | `2`, `3`... để có cách đọc khác, tên file thêm `_take2` |
| `--temperature` | theo profile | Thấp hơn thì đều hơn, cao hơn thì biến hóa hơn |

## Đầu ra

| File | Nội dung |
|---|---|
| `.wav` | 48 kHz, 24-bit, đã master |
| `.mp3` | 192 kbps |
| `.srt`, `.vtt` | Phụ đề khớp thời gian, mỗi mục 1 đến 2 câu |
| `.json` | `status`, `duration_s`, `word_error_rate`, `speaker_cosine`, `needs_review`, `files`, `chunk_timings`, `ai_disclosure` |

## Gọi từ Python (khi cần mốc từng từ)

```python
import json, sys
sys.path[:0] = [r"<đường dẫn tới vi-voice>", r"<đường dẫn tới vi-voice>/haidung_v3"]
import speak

voice = json.loads((speak.HERE / "voices_v3.json").read_text(encoding="utf-8"))[speak.DEFAULT_VOICE]
res = speak.engine_for(voice, "adaptive", 1).synthesize(
    "Xin chào các bạn.", voice_profile="storytelling", target_lufs=-16.0,
    use_cache=False, extract_word_timestamps=True)
# res.audio, res.sample_rate, res.duration_s, res.chunk_timings, res.word_timestamps, res.qc_summary
```

Luôn để `use_cache=False`: khóa cache của engine không phân biệt giọng.

## Trong repo có gì

| Đường dẫn | Nội dung |
|---|---|
| `haidung_v3/speak.py` | Lệnh tạo giọng đọc |
| `haidung_v3/voices_v3.json` | Dữ liệu giọng A. Không sửa tay |
| `haidung_v2/` | Engine: chia câu, nhịp nghỉ, phát âm, kiểm tra, master. Gọi thẳng engine này sẽ ra giọng khác, không phải A |
| `vendor/vieneu-tts/` | Mã chạy VieNeu-TTS và giấy phép |
| `setup_models.py` | Tải model |

Giọng A được clone với sự cho phép mà chủ dự án đã xác nhận. Không dùng để mạo danh. Bản thu gốc không nằm trong repo.

## Giấy phép thành phần

VieNeu-TTS (Apache-2.0, https://github.com/pnnbao97/VieNeu-TTS), bản chỉnh sửa từ CIT Voice Studio (Apache-2.0). Chi tiết ở `vendor/vieneu-tts/licenses/`. MOSS Audio Tokenizer Nano: Apache-2.0. Whisper small (Systran): MIT.
