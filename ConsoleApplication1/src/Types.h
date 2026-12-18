#ifndef TYPES_H
#define TYPES_H

// ============================================================
// Types.h - Các kiểu dữ liệu nhỏ dùng chung cho cả project
// ============================================================

// Hình chữ nhật: góc trên-trái (x, y), rộng w, cao h.
// Quy ước của project: x = cột, y = hàng (gốc tọa độ ở góc trên-trái ảnh).
// LƯU Ý: không viết "using namespace cv;" vì OpenCV cũng có cv::Rect.
// GIẢI THÍCH CHI TIẾT - struct Rect
//   Rect mô tả một hình chữ nhật bằng góc trên-trái (x, y) và kích thước (w, h).
//   Quy ước TOÀN project: x là CỘT (đi sang phải), y là HÀNG (đi xuống), gốc (0, 0) ở góc trên-trái ảnh.
//   Hình chữ nhật chiếm các pixel có x trong [x, x + w) và y trong [y, y + h).
// CÁCH DÙNG: crop vùng ảnh, ô của Haar feature, khung bao khuôn mặt, vùng vẽ trên giao diện...
// VÌ SAO TỰ ĐỊNH NGHĨA mà không dùng cv::Rect của OpenCV:
//   - Giữ phần thuật toán (IntegralImage, HaarFeature, ...) ĐỘC LẬP với OpenCV, đúng yêu cầu đề bài.
//   - Vì vậy trong project không bao giờ viết "using namespace cv;" (sẽ trùng tên Rect).
// VÌ SAO CÓ HAI CONSTRUCTOR: constructor mặc định cho giá trị rỗng (0,0,0,0), dùng khi cần "chưa có vùng";
//   constructor đầy đủ dùng khi biết cả bốn số. Cả hai viết bằng danh sách khởi tạo (phần sau dấu hai chấm).
struct Rect {
    int x;
    int y;
    int w;
    int h;

    Rect() : x(0), y(0), w(0), h(0) {}
    Rect(int x_, int y_, int w_, int h_) : x(x_), y(y_), w(w_), h(h_) {}
};

// Nhãn của một mẫu ảnh khi huấn luyện / kết quả dự đoán.
// GIẢI THÍCH CHI TIẾT - enum Label
//   Nhãn của một mẫu huấn luyện/kết quả dự đoán: FACE (là mặt) = 1, NON_FACE (không phải mặt) = -1.
// VÌ SAO dùng enum thay vì số 0/1 trần: đọc code là hiểu ngay (labels[i] == FACE), không nhầm thứ tự,
//   và trình biên dịch giúp phát hiện gán nhầm kiểu. Giá trị +1/-1 giống cách viết công thức AdaBoost.
enum Label {
    NON_FACE = -1,
    FACE = 1
};

#endif
