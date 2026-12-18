#ifndef PROGRESSLISTENER_H
#define PROGRESSLISTENER_H

// ============================================================
// ProgressListener.h - "Người nghe tiến trình" cho các tác vụ lâu
//
// Đây là lớp TRỪU TƯỢNG (interface): Trainer / AdaBoost / Evaluator chỉ biết
// gọi onProgress(...) mà không cần biết ai nhận. Nhờ đó:
//   - giao diện (GUI) kế thừa để vẽ thanh tiến trình;
//   - chương trình dòng lệnh kế thừa để in ra màn hình;
//   - bài test kế thừa để ghi lại các lần được gọi.
// ============================================================

#include <string>

// GIẢI THÍCH CHI TIẾT - lớp trừu tượng ProgressListener (ví dụ về ĐA HÌNH)
//   Lớp có hàm "thuần ảo" (= 0) là lớp TRỪU TƯỢNG: không tạo trực tiếp được, chỉ để các lớp con kế thừa
//   và viết lại hàm. Bên gọi (Trainer, AdaBoost, Evaluator) chỉ cầm con trỏ ProgressListener* và gọi
//   onProgress(...), KHÔNG cần biết bên kia là GUI, console hay bài test.
// CÁC LỚP CON TRONG PROJECT: GuiProgress (vẽ thanh tiến trình), ConsoleProgress (in ra màn hình),
//   ScaledProgress (đổi 0-100% của việc con thành một đoạn của việc cha), RecordingListener (bài test).
// VÌ SAO CÓ destructor "virtual": khi xóa một đối tượng con qua con trỏ lớp cha, destructor của lớp con
//   mới được gọi đúng. Đây là quy tắc bắt buộc với lớp dùng để kế thừa.
// shouldCancel() có cài đặt mặc định "không bao giờ hủy"; GUI viết lại để trả true khi người dùng bấm ESC.
class ProgressListener {
public:
    virtual ~ProgressListener() {}

    // message: mô tả việc đang làm; percent: 0..100
    virtual void onProgress(const std::string& message, int percent) = 0;

    // Tác vụ kiểm tra hàm này định kỳ; trả về true nghĩa là người dùng muốn HỦY.
    virtual bool shouldCancel() { return false; }
};

#endif
